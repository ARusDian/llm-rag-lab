"""Helpers for inspecting index health and building FAISS override parameters."""

from __future__ import annotations

from pathlib import Path
import os
import json
import pickle
from typing import Dict, Any


def index_health(store_dir: Path) -> dict:
    """
    Inspect current index status.

    Returns a dict with:
      - chunks: number of chunks in meta.pkl
      - dim: embedding dimension (from faiss_params.json if present)
      - has_index: whether faiss.index exists
      - params: parsed contents of faiss_params.json (or None)
    """
    out = {"chunks": 0, "dim": 0, "has_index": False, "params": None}
    meta_path = store_dir / "meta.pkl"
    params_path = store_dir / "faiss_params.json"

    if meta_path.exists():
        try:
            with meta_path.open("rb") as handle:
                meta = pickle.load(handle)
            out["chunks"] = int(len(meta.get("chunks", []) or []))
        except (OSError, pickle.UnpicklingError, AttributeError, ValueError):
            # If meta is corrupted or unreadable, just leave defaults.
            pass

    if (store_dir / "faiss.index").exists():
        out["has_index"] = True

    if params_path.exists():
        try:
            text = params_path.read_text(encoding="utf-8")
            params = json.loads(text)
            out["params"] = params
            out["dim"] = int(params.get("dim", 0))
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            # Ignore broken params file and leave dim at 0.
            pass

    return out


def set_embed_env(emb_device, emb_dtype, emb_batch, torch_threads) -> None:
    """
    Set environment variables used by the embedding pipeline.

    Must be kept in sync with core/ingest_pipeline.py:
      - EMBED_DEVICE
      - EMBED_DTYPE
      - EMBED_BATCH_BASE
      - EMBED_BATCH (legacy)
      - TORCH_NUM_THREADS
    """
    os.environ["EMBED_DEVICE"] = str(emb_device)
    os.environ["EMBED_DTYPE"] = str(emb_dtype)
    os.environ["EMBED_BATCH_BASE"] = str(int(emb_batch))
    # legacy name still honored in the ingest pipeline
    os.environ["EMBED_BATCH"] = str(int(emb_batch))
    os.environ["TORCH_NUM_THREADS"] = str(int(torch_threads))


def build_faiss_overrides(
    faiss_type,
    use_gpu_build,
    gpu_id,
    hnsw_m,
    hnsw_efc,
    hnsw_efs,
    nlist_ui,
    nprobe_ui,
    pq_m,
    pq_bits,
    pq_min_chunks,
    force_type: bool,
    n_chunks: int,
) -> Dict[str, Any]:
    """
    Build a dictionary of FAISS override parameters for the ingest pipeline.

    It also auto-clamps IVF/IVFPQ parameters so they are safe for the dataset:
      - nlist_eff = clamp_nlist(nlist_ui, n_chunks)
      - nprobe in [1, nlist_eff]
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

    overrides: Dict[str, Any] = {
        "FAISS_TYPE": faiss_type,
        "FAISS_USE_GPU": 1 if use_gpu_build else 0,
        "FAISS_DEVICE": int(gpu_id),
        "HNSW_M": int(hnsw_m),
        "HNSW_EFCONSTRUCT": int(hnsw_efc),
        "HNSW_EFSEARCH": int(hnsw_efs),
        "FAISS_FORCE_TYPE": "1" if force_type else "0",
        "PQ_MIN_CHUNKS": str(int(pq_min_chunks)),
    }

    def clamp_nlist(desired: int, n: int) -> int:
        """
        Clamp IVF/IVFPQ nlist based on dataset size.

        For very small datasets we avoid an excessive number of clusters by
        using a softer cap (around n / 39), but for large datasets we allow
        the full requested value.
        """
        if n <= 0:
            return max(1, int(desired))

        hard_cap = min(int(desired), int(n))
        # For small datasets, a rough heuristic: ~1 cluster per 39 vectors.
        soft_cap = max(1, int(n // 39))

        if n < 200_000:
            return max(1, min(hard_cap, soft_cap))

        return hard_cap

    if faiss_type in ("ivf", "ivf_pq", "auto"):
        n_eff = clamp_nlist(int(nlist_ui), int(n_chunks))

        if faiss_type in ("ivf", "auto"):
            overrides["IVF_NLIST"] = int(n_eff)
            overrides["IVF_NPROBE"] = int(min(max(1, int(nprobe_ui)), n_eff))

        if faiss_type in ("ivf_pq", "auto"):
            overrides["IVFPQ_NLIST"] = int(n_eff)
            overrides["IVFPQ_NPROBE"] = int(min(max(1, int(nprobe_ui)), n_eff))
            overrides["IVFPQ_M"] = int(pq_m)
            overrides["IVFPQ_BITS"] = int(pq_bits)

    return overrides
