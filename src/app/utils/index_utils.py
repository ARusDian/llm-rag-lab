# src/app/utils/index_utils.py
from __future__ import annotations

from pathlib import Path
import os
import json
import math
from typing import Dict, Any


def index_health(store_dir: Path) -> dict:
    """
    Cek status index: jumlah chunks, dimensi embedding, ada/tidak FAISS index,
    dan isi faiss_params.json kalau ada.
    """
    out = {"chunks": 0, "dim": 0, "has_index": False, "params": None}
    meta_p = store_dir / "meta.pkl"
    params_p = store_dir / "faiss_params.json"

    if meta_p.exists():
        try:
            import pickle

            meta = pickle.load(open(meta_p, "rb"))
            out["chunks"] = int(len(meta.get("chunks", []) or []))
        except Exception:
            pass

    if (store_dir / "faiss.index").exists():
        out["has_index"] = True

    if params_p.exists():
        try:
            out["params"] = json.loads(params_p.read_text(encoding="utf-8"))
            out["dim"] = int(out["params"].get("dim", 0))
        except Exception:
            pass

    return out


def set_embed_env(emb_device, emb_dtype, emb_batch, torch_threads):
    """
    Set environment variables untuk embedding pipeline.
    KEEP IN SYNC dengan core/ingest_pipeline.py:
      - EMBED_BATCH_BASE
      - EMBED_BATCH (legacy)
    """
    os.environ["EMBED_DEVICE"] = str(emb_device)
    os.environ["EMBED_DTYPE"] = str(emb_dtype)
    os.environ["EMBED_BATCH_BASE"] = str(int(emb_batch))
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
    Bangun dict overrides env untuk build_index (FAISS).

    Auto-clamp IVF/IVFPQ params supaya aman:
      - nlist_eff = clamp_nlist(nlist_ui, n_chunks)
      - nprobe ∈ [1, nlist_eff]
    """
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

    def clamp_nlist(desired, n):
        if n <= 0:
            return max(1, int(desired))
        hard = min(int(desired), int(n))
        soft = max(1, int(n // 39))
        # small datasets: gunakan soft clamp biar nggak over-cluster
        return max(1, min(hard, soft)) if n < 200_000 else hard

    if faiss_type in ("ivf", "ivf_pq", "auto"):
        n_eff = clamp_nlist(nlist_ui, n_chunks)
        if faiss_type in ("ivf", "auto"):
            overrides["IVF_NLIST"] = int(n_eff)
            overrides["IVF_NPROBE"] = int(min(max(1, nprobe_ui), n_eff))
        if faiss_type in ("ivf_pq", "auto"):
            overrides["IVFPQ_NLIST"] = int(n_eff)
            overrides["IVFPQ_NPROBE"] = int(min(max(1, nprobe_ui), n_eff))
            overrides["IVFPQ_M"] = int(pq_m)
            overrides["IVFPQ_BITS"] = int(pq_bits)

    return overrides
