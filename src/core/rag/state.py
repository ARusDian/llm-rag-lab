"""Index/meta/BM25/FAISS state & helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Optional
import json
import os
import pickle

import faiss  # type: ignore
from rank_bm25 import BM25Okapi

from .config import STORE_DIR, FAISS_USE_GPU_QUERY, FAISS_DEVICE
from .text_utils import tokenize

_meta: Dict[str, Any] | None = None
_metas: List[dict] = []
_chunks: List[str] = []
_bm25: BM25Okapi | None = None

_index_cpu = None
_index_gpu = None
_gpu_res = None
_faiss_params: Dict[str, Any] | None = None

NO_INDEX = True  # updated in _load_all()


def _load_faiss_params() -> None:
    """Load faiss_params.json into memory if present."""
    global _faiss_params  # pylint: disable=global-statement
    params_path = STORE_DIR / "faiss_params.json"
    if params_path.exists():
        try:
            _faiss_params = json.loads(params_path.read_text(encoding="utf-8"))
        except Exception:  # pylint: disable=broad-exception-caught
            _faiss_params = None
    else:
        _faiss_params = None


def _attach_gpu_if_needed() -> None:
    """Move CPU index to GPU for search if enabled."""
    global _index_gpu, _gpu_res  # pylint: disable=global-statement

    if _index_cpu is None:
        _index_gpu = None
        return
    if not FAISS_USE_GPU_QUERY:
        _index_gpu = None
        return
    try:
        if _gpu_res is None and hasattr(faiss, "StandardGpuResources"):
            _gpu_res = faiss.StandardGpuResources()
        if _gpu_res is not None:
            _index_gpu = faiss.index_cpu_to_gpu(  # type: ignore[arg-type]
                _gpu_res,
                FAISS_DEVICE,
                _index_cpu,
            )
        else:
            _index_gpu = None
    except Exception:  # pylint: disable=broad-exception-caught
        _index_gpu = None


def _load_all() -> None:
    """Load meta, BM25, FAISS index into memory."""
    global _meta, _metas, _chunks, _bm25  # pylint: disable=global-statement
    global _index_cpu, _index_gpu, NO_INDEX  # pylint: disable=global-statement

    _meta = None
    _metas = []
    _chunks = []
    _bm25 = None
    _index_cpu = None
    _index_gpu = None
    NO_INDEX = True

    meta_path = STORE_DIR / "meta.pkl"
    faiss_path = STORE_DIR / "faiss.index"

    if meta_path.exists():
        try:
            with meta_path.open("rb") as f:
                _meta = pickle.load(f)
            _metas = _meta.get("metas", []) or []
            _chunks = _meta.get("chunks", []) or []
            if _chunks:
                _bm25 = BM25Okapi([tokenize(c) for c in _chunks])
        except Exception:  # pylint: disable=broad-exception-caught
            _meta = None
            _metas, _chunks, _bm25 = [], [], None

    _load_faiss_params()

    if faiss_path.exists():
        try:
            _index_cpu = faiss.read_index(str(faiss_path))
        except Exception:  # pylint: disable=broad-exception-caught
            _index_cpu = None

    _attach_gpu_if_needed()

    NO_INDEX = not (
        (_index_cpu is not None or _index_gpu is not None)
        and _chunks
        and len(_metas) == len(_chunks)
    )


# auto-load on import
_load_all()


def reload_index() -> None:
    """Reload index after Documents tab rebuild."""
    _load_all()


def get_chunks() -> List[str]:
    """Return current list of chunks (strings)."""
    return _chunks


def get_metas() -> List[dict]:
    """Return current list of metadata dicts (aligned with chunks)."""
    return _metas


def get_bm25() -> Optional[BM25Okapi]:
    """Return BM25 index if available."""
    return _bm25


def get_active_index() -> Tuple[Any, bool]:
    """Return (FAISS index, is_gpu)."""
    if _index_gpu is not None:
        return _index_gpu, True
    return _index_cpu, False


def get_faiss_params() -> Optional[Dict[str, Any]]:
    """Return parsed faiss_params.json, if any."""
    return _faiss_params


def get_index_info(no_index_override: Optional[bool] = None) -> Dict[str, Any]:
    """Build index info dict for logging / UI."""
    idx_type = None
    nlist = None
    nprobe = None
    if _faiss_params:
        idx_type = (
            _faiss_params.get("type_final")
            or _faiss_params.get("type")
            or _faiss_params.get("type_requested")
        )
        nlist = _faiss_params.get("nlist")
        nprobe = _faiss_params.get("nprobe")

    faiss_env = os.getenv("FAISS_USE_GPU_QUERY", "0")

    return {
        # faiss dianggap wajib install → True saja
        "have_faiss": True,
        "no_index": NO_INDEX if no_index_override is None else no_index_override,
        "type": idx_type,
        "nlist": nlist,
        "nprobe": nprobe,
        "using_gpu_query": bool(_index_gpu is not None),
        "faiss_use_gpu_query_env": faiss_env,
        "n_docs": len(_chunks),
    }
