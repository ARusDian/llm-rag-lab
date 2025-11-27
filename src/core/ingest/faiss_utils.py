"""FAISS detection, index construction, and safe writing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Tuple
import os
import json

import numpy as np

from .config import (
    STORE_DIR,
    FAISS_PQ_MIN_CHUNKS_DEFAULT,
    FAISS_IVF_MIN_CHUNKS_DEFAULT,
)

# pylint: disable=invalid-name,no-value-for-parameter,too-many-statements

HAVE_FAISS = True
HAVE_FAISS_GPU = False

try:
    import faiss  # type: ignore

    try:
        from faiss import StandardGpuResources, index_cpu_to_gpu  # type: ignore

        HAVE_FAISS_GPU = True
    except (ImportError, AttributeError):
        HAVE_FAISS_GPU = False
except ImportError:
    HAVE_FAISS = False
    faiss = None  # type: ignore
    HAVE_FAISS_GPU = False


def ensure_dir_writable(path: Path) -> None:
    """Check that directory is writable, raise RuntimeError if not."""
    path.parent.mkdir(parents=True, exist_ok=True)
    testfile = path.parent / ".write_test.__tmp__"
    try:
        with testfile.open("wb") as handle:
            handle.write(b"ok")
        testfile.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(f"STORE_DIR not writable: {path.parent} ({exc})") from exc


def cpu_index(index):
    """Return CPU version of index if it is a GPU index."""
    if HAVE_FAISS and hasattr(faiss, "index_gpu_to_cpu"):
        try:
            return faiss.index_gpu_to_cpu(index)  # type: ignore
        except Exception:  # pylint: disable=broad-exception-caught
            return index
    return index


def atomic_write_index(index, out_path: Path) -> None:
    """Atomically write a FAISS index to disk."""
    ensure_dir_writable(out_path)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        idx_cpu = cpu_index(index)
        faiss.write_index(idx_cpu, str(tmp))  # type: ignore
        tmp.replace(out_path)
        print(f"[faiss] wrote index atomically -> {out_path}")
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:  # pylint: disable=broad-exception-caught
            pass


def _clamp_nlist(desired: int, n: int) -> int:
    if n <= 0:
        return max(1, int(desired))
    hard = min(int(desired), int(n))
    soft = max(1, int(n // 39))
    return hard if n >= 200_000 else max(1, min(hard, soft))


def _clamp_nprobe(desired: int, nlist_eff: int) -> int:
    return max(1, min(int(desired), max(1, int(nlist_eff))))


def build_faiss_index(
    embeddings: np.ndarray,
) -> Tuple[Dict[str, Any], Any]:
    """
    Build FAISS index (or skip if FAISS unavailable).

    Returns:
        (params_dict, index_or_None)
    """
    # pylint: disable=too-many-locals,too-many-branches

    n_total = len(embeddings)
    dim = int(embeddings.shape[1])

    pq_min_gate = int(
        os.getenv("FAISS_PQ_MIN_CHUNKS", str(FAISS_PQ_MIN_CHUNKS_DEFAULT))
    )
    ivf_min_gate = int(
        os.getenv("FAISS_IVF_MIN_CHUNKS", str(FAISS_IVF_MIN_CHUNKS_DEFAULT))
    )
    force_type = os.getenv("FAISS_FORCE_TYPE", "0") == "1"

    type_req = (os.getenv("FAISS_TYPE", "auto") or "auto").lower()
    params: Dict[str, Any] = {
        "type_requested": type_req,
        "n_total": int(n_total),
        "dim": dim,
    }

    if not HAVE_FAISS:
        params.update(
            {
                "type_final": "none",
                "reason": "faiss_not_available",
            }
        )
        return params, None

    print(
        f"[faiss] requested type={type_req} n_total={n_total} dim={dim} "
        f"HAVE_GPU={HAVE_FAISS_GPU} force_type={force_type}"
    )

    if type_req == "auto":
        if n_total < 8000:
            type_use = "flat"
        elif n_total < 50_000:
            type_use = "ivf"
        else:
            type_use = "ivf_pq"
        print(f"[faiss] auto-chosen type={type_use}")
    else:
        type_use = type_req

    index = None

    try:
        if type_use == "hnsw":
            M = int(os.getenv("HNSW_M", "32"))
            efC = int(os.getenv("HNSW_EFCONSTRUCT", "200"))
            index = faiss.IndexHNSWFlat(  # type: ignore
                dim,
                M,
                faiss.METRIC_INNER_PRODUCT,  # type: ignore
            )
            index.hnsw.efConstruction = efC
            index.add(embeddings)
            params.update({"type_final": "hnsw", "M": M, "efConstruction": efC})

        elif type_use in ("ivf", "ivf_flat"):
            if not force_type and n_total < ivf_min_gate:
                index = faiss.IndexFlatIP(dim)  # type: ignore
                index.add(embeddings)
                params.update(
                    {
                        "type_final": "flat",
                        "reason": (
                            "fallback(flat; "
                            f"n_chunks={n_total} < FAISS_IVF_MIN_CHUNKS={ivf_min_gate})"
                        ),
                    }
                )
            else:
                desired = int(os.getenv("IVF_NLIST", "4096"))
                nlist_eff = _clamp_nlist(desired, n_total)
                nprobe = _clamp_nprobe(
                    int(os.getenv("IVF_NPROBE", os.getenv("IVFPQ_NPROBE", "32"))),
                    nlist_eff,
                )
                quant = faiss.IndexFlatIP(dim)  # type: ignore
                index = faiss.IndexIVFFlat(  # type: ignore
                    quant,
                    dim,
                    nlist_eff,
                    faiss.METRIC_INNER_PRODUCT,  # type: ignore
                )
                if not index.is_trained:
                    print(f"[faiss] training IVF with n_total={n_total}")
                    index.train(embeddings)
                index.add(embeddings)
                params.update(
                    {"type_final": "ivf", "nlist": nlist_eff, "nprobe": nprobe}
                )

        elif type_use == "ivf_pq":
            if not force_type and n_total < pq_min_gate:
                index = faiss.IndexFlatIP(dim)  # type: ignore
                index.add(embeddings)
                params.update(
                    {
                        "type_final": "flat",
                        "reason": (
                            "fallback(flat; "
                            f"n_chunks={n_total} < FAISS_PQ_MIN_CHUNKS={pq_min_gate})"
                        ),
                    }
                )
            else:
                desired = int(os.getenv("IVFPQ_NLIST", os.getenv("IVF_NLIST", "4096")))
                nlist_eff = _clamp_nlist(desired, n_total)
                nprobe = _clamp_nprobe(
                    int(os.getenv("IVFPQ_NPROBE", os.getenv("IVF_NPROBE", "32"))),
                    nlist_eff,
                )
                m_val = int(os.getenv("IVFPQ_M", "64"))
                nbits = int(os.getenv("IVFPQ_BITS", "8"))
                quant = faiss.IndexFlatIP(dim)  # type: ignore
                index = faiss.IndexIVFPQ(  # type: ignore
                    quant,
                    dim,
                    nlist_eff,
                    m_val,
                    nbits,
                    faiss.METRIC_INNER_PRODUCT,  # type: ignore
                )
                if not index.is_trained:
                    print(f"[faiss] training IVFPQ with n_total={n_total}")
                    index.train(embeddings)
                index.add(embeddings)
                params.update(
                    {
                        "type_final": "ivf_pq",
                        "nlist": nlist_eff,
                        "nprobe": nprobe,
                        "pq_m": m_val,
                        "pq_bits": nbits,
                    }
                )

        else:
            index = faiss.IndexFlatIP(dim)  # type: ignore
            index.add(embeddings)
            params.update({"type_final": "flat"})

        use_gpu_build = os.getenv("FAISS_USE_GPU", "0") == "1"
        dev_id = int(os.getenv("FAISS_DEVICE", "0"))

        if use_gpu_build and HAVE_FAISS_GPU and index is not None:
            try:
                resources = StandardGpuResources()  # type: ignore
                print(f"[faiss] moving index to GPU device={dev_id} for build/add")
                index = index_cpu_to_gpu(resources, dev_id, index)  # type: ignore
                params["gpu_build"] = {"device": dev_id}
            except Exception as exc:  # pylint: disable=broad-exception-caught
                print(f"[faiss][gpu] build transfer failed → stay CPU: {exc}")

    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[faiss] build error, fallback to FLAT. reason={exc}")
        index = faiss.IndexFlatIP(dim)  # type: ignore
        index.add(embeddings)
        params.update(
            {"type_final": "flat", "reason": f"fallback(flat; build_error={exc})"}
        )

    return params, index


def write_faiss_bundle(
    params: Dict[str, Any],
    index,
    embeddings: np.ndarray,
    metas: list[dict],
    chunks: list[str],
) -> Dict[str, Any]:
    """Write faiss.index, faiss_params.json, meta.pkl and return summary stats dict."""
    index_path = STORE_DIR / "faiss.index"
    print(
        json.dumps(
            {
                "write_target": str(index_path),
                "store_exists": STORE_DIR.exists(),
                "store_is_dir": STORE_DIR.is_dir(),
                "cwd": os.getcwd(),
                **params,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if index is not None:
        try:
            atomic_write_index(index, index_path)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f"[faiss] write_index error → final FLAT fallback: {exc}")
            try:
                flat_idx = faiss.IndexFlatIP(embeddings.shape[1])  # type: ignore
                flat_idx.add(embeddings)
                params.update(
                    {
                        "type_final": "flat",
                        "reason": f"fallback(flat; write_error={exc})",
                    }
                )
                atomic_write_index(flat_idx, index_path)
            except Exception as exc2:  # pylint: disable=broad-exception-caught
                raise RuntimeError(
                    f"Failed to write FAISS index to {index_path} "
                    f"(first error: {exc}; second error: {exc2}). "
                    "Check STORE_DIR permissions or other processes using the file."
                ) from exc2

    (STORE_DIR / "faiss_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[store] wrote faiss_params.json → {STORE_DIR / 'faiss_params.json'}")

    return {
        "n_docs": len({meta["source"] for meta in metas}),
        "n_chunks": len(chunks),
        "dim": int(embeddings.shape[1]),
        "store_dir": str(STORE_DIR),
    }
