"""Detailed retrieval inspection for the Inspect tab."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import time

import numpy as np

from .config import EMBED_BATCH_BASE, log_event
from .models import encode_texts, get_reranker
from .state import (
    NO_INDEX,
    get_chunks,
    get_metas,
    get_bm25,
    get_active_index,
    get_index_info,
)
from .text_utils import (
    heading_boost,
    tokenize,
    expand_queries,
    apply_mmr_indices,
)


def _normalize(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype="float32")
    if x.size == 0:
        return x
    return (x - x.min()) / (x.ptp() + 1e-9)


def _timed(fn, *args, **kwargs) -> Tuple[Any, float]:
    """Utility: run fn(*args, **kwargs) and return (result, elapsed_ms)."""
    t0 = time.time()
    result = fn(*args, **kwargs)
    t1 = time.time()
    return result, (t1 - t0) * 1000.0


def _dense_candidates(
    q_vecs: np.ndarray,
    k_cand: int,
    n_docs: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    FAISS-based dense search over all query variants.

    Returns:
        dense_idx: global doc indices (sorted only by dense score)
        dense_scores: corresponding raw dense scores
    """
    idx, _ = get_active_index()
    if idx is None:
        dense_idx = np.arange(n_docs, dtype="int32")
        dense_scores = np.zeros_like(dense_idx, dtype="float32")
        return dense_idx, dense_scores

    dense_cands: list[tuple[np.ndarray, np.ndarray]] = []
    for vec in q_vecs:
        scores, ids = idx.search(vec.reshape(1, -1), k_cand)
        dense_cands.append((scores[0], ids[0]))

    # combine multi-query candidates
    bucket: dict[int, float] = {}
    for scores, ids in dense_cands:
        for score, doc_id in zip(scores, ids):
            di = int(doc_id)
            if di < 0:
                continue
            if di not in bucket or score > bucket[di]:
                bucket[di] = float(score)

    if not bucket:
        dense_idx = np.arange(n_docs, dtype="int32")
        dense_scores = np.zeros_like(dense_idx, dtype="float32")
        return dense_idx, dense_scores

    items = sorted(bucket.items(), key=lambda x: x[1], reverse=True)
    dense_idx = np.array([i for i, _ in items], dtype="int32")
    dense_scores = np.array([s for _, s in items], dtype="float32")
    return dense_idx, dense_scores


def _bm25_scores(query: str, n_docs: int) -> np.ndarray:
    bm25 = get_bm25()
    if bm25 is None:
        return np.zeros(n_docs, dtype="float32")
    return bm25.get_scores(tokenize(query))


def _rank_candidates_for_mode(
    mode: str,
    dense_idx: np.ndarray,
    dense_scores: np.ndarray,
    bm_all: np.ndarray,
    chunks: list[str],
    top_k: int,
    k_cand: int,
) -> Dict[str, np.ndarray]:
    """
    Build candidate set + scoring detail per mode (dense / bm25 / hybrid).

    Returns:
        dict dengan keys:
          - cand_idx
          - dense_scores
          - bm25_scores
          - heading
          - dense_norm
          - bm25_norm
          - hybrid
    """
    if dense_idx.size == 0:
        cand_idx = np.arange(len(chunks), dtype="int32")
        dense_scores_sub = np.zeros_like(cand_idx, dtype="float32")
    else:
        cand_idx = dense_idx
        dense_scores_sub = dense_scores

    if mode == "bm25":
        order_bm = np.argsort(-bm_all)
        cand_idx = order_bm[: max(k_cand, top_k)]
        bm_sub = bm_all[cand_idx]
        dense_scores_sub = np.zeros_like(bm_sub, dtype="float32")
    else:
        bm_sub = bm_all[cand_idx]

    hboost = np.array(
        [heading_boost(chunks[i]) for i in cand_idx],
        dtype="float32",
    )

    if mode == "dense":
        de_norm = _normalize(dense_scores_sub)
        bm_norm = np.zeros_like(de_norm, dtype="float32")
        hybrid = de_norm
    elif mode == "bm25":
        de_norm = np.zeros_like(bm_sub, dtype="float32")
        bm_norm = _normalize(bm_sub)
        hybrid = bm_norm + hboost
    else:  # hybrid
        de_norm = _normalize(dense_scores_sub)
        bm_norm = _normalize(bm_sub)
        hybrid = 0.7 * de_norm + 0.3 * bm_norm + hboost

    order = np.argsort(-hybrid)
    cand_idx = cand_idx[order]
    dense_scores_sub = dense_scores_sub[order]
    bm_sub = bm_sub[order]
    hboost = hboost[order]
    de_norm = de_norm[order]
    bm_norm = bm_norm[order]
    hybrid = hybrid[order]

    return {
        "cand_idx": cand_idx,
        "dense_scores": dense_scores_sub,
        "bm25_scores": bm_sub,
        "heading": hboost,
        "dense_norm": de_norm,
        "bm25_norm": bm_norm,
        "hybrid": hybrid,
    }


def _build_rows_with_scores(
    final_idx: np.ndarray,
    metas: list[dict],
    chunks: list[str],
    scores: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """
    Build final rows list untuk UI dari indeks akhir + score arrays.
    """
    cand_idx = scores["cand_idx"]
    score_map: Dict[int, Dict[str, float]] = {}
    for pos, idx_val in enumerate(cand_idx):
        idx_int = int(idx_val)
        score_map[idx_int] = {
            "faiss_raw": float(scores["dense_scores"][pos]),
            "bm25_raw": float(scores["bm25_scores"][pos]),
            "heading": float(scores["heading"][pos]),
            "dense_norm": float(scores["dense_norm"][pos]),
            "bm25_norm": float(scores["bm25_norm"][pos]),
            "hybrid_score": float(scores["hybrid"][pos]),
        }

    rows: List[Dict[str, Any]] = []
    for rank, idx_val in enumerate(final_idx, start=1):
        idx_int = int(idx_val)
        meta = metas[idx_int]
        chunk = chunks[idx_int]
        s = score_map.get(idx_int, {})
        rows.append(
            {
                "rank": rank,
                "idx": idx_int,
                "chunk": chunk,
                "meta": meta,
                "faiss_raw": s.get("faiss_raw", 0.0),
                "bm25_raw": s.get("bm25_raw", 0.0),
                "heading": s.get("heading", 0.0),
                "dense_norm": s.get("dense_norm", 0.0),
                "bm25_norm": s.get("bm25_norm", 0.0),
                "hybrid_score": s.get("hybrid_score", 0.0),
            },
        )
    return rows


def _maybe_apply_reranker(
    query: str,
    rows: List[Dict[str, Any]],
    use_reranker: bool,
) -> List[Dict[str, Any]]:
    if not use_reranker or not rows:
        return rows
    reranker = get_reranker()
    if reranker is None:
        return rows
    pairs = [(query, r["chunk"]) for r in rows]
    scores = reranker.predict(pairs)
    for row, score in zip(rows, scores):
        row["rerank_score"] = float(score)
    return rows


def _apply_mmr_or_truncate(
    query_vec: np.ndarray,
    cand_idx: np.ndarray,
    chunks: list[str],
    top_k: int,
    k_cand: int,
    use_mmr: bool,
) -> np.ndarray:
    """
    Wrapper kecil untuk MMR seperti di retrieval.py:
    - Kalau use_mmr=False → ambil top_k pertama dari cand_idx.
    - Kalau True → jalankan apply_mmr_indices di pool[:k_cand].
    """
    if not use_mmr or cand_idx.size == 0:
        return cand_idx[:top_k]
    pool = cand_idx[:k_cand]
    return apply_mmr_indices(query_vec, pool, chunks, top_k=top_k)


def inspect_retrieval(
    query: str,
    top_k: int = 10,
    mode: str = "hybrid",
    use_mmr: bool = True,
    use_reranker: bool = True,
) -> Dict[str, Any]:
    """
    Detailed retrieval inspection untuk UI.

    Mengembalikan:
      {
        "rows": [...],
        "timing_ms": {...},
        "index": {...},
        "settings": {...},
        "error": Optional[str],
      }
    """
    t_start = time.time()
    mode = (mode or "hybrid").lower()
    if mode not in ("hybrid", "dense", "bm25"):
        mode = "hybrid"

    chunks = get_chunks()
    metas = get_metas()

    if NO_INDEX or not chunks or len(chunks) != len(metas):
        return {
            "rows": [],
            "timing_ms": {},
            "index": get_index_info(no_index_override=True),
            "settings": {
                "top_k": top_k,
                "mode": mode,
                "use_mmr": use_mmr,
                "use_reranker": use_reranker,
            },
            "error": "No index or chunks loaded. Rebuild index first.",
        }

    timings: Dict[str, float] = {}

    # ---- encode queries ----
    q_vecs, t_ms = _timed(
        lambda q: encode_texts(expand_queries(q), batch_base=EMBED_BATCH_BASE),
        query,
    )
    timings["encode_query"] = t_ms

    n_docs = len(chunks)
    k_cand = max(50, top_k)

    # ---- dense / FAISS ----
    (dense_idx, dense_scores), t_ms = _timed(
        _dense_candidates,
        q_vecs=q_vecs,
        k_cand=k_cand,
        n_docs=n_docs,
    )
    timings["dense_search"] = t_ms

    # ---- BM25 over all docs ----
    bm_all, t_ms = _timed(_bm25_scores, query, n_docs)
    timings["bm25"] = t_ms

    # ---- build candidate set + hybrid scores ----
    scores_struct, t_ms = _timed(
        _rank_candidates_for_mode,
        mode,
        dense_idx,
        dense_scores,
        bm_all,
        chunks,
        top_k,
        k_cand,
    )
    timings["combine"] = t_ms

    cand_idx = scores_struct["cand_idx"]

    # ---- MMR over candidate pool ----
    final_idx, t_ms = _timed(
        _apply_mmr_or_truncate,
        q_vecs[0],
        cand_idx,
        chunks,
        top_k,
        k_cand,
        use_mmr,
    )
    timings["mmr"] = t_ms

    # ---- build rows ----
    rows, t_ms = _timed(
        _build_rows_with_scores,
        final_idx,
        metas,
        chunks,
        scores_struct,
    )
    timings["prep_rows"] = t_ms

    # ---- optional reranker ----
    rows, t_ms = _timed(
        _maybe_apply_reranker,
        query,
        rows,
        use_reranker,
    )
    timings["rerank"] = t_ms

    index_info = get_index_info()
    timings["total"] = (time.time() - t_start) * 1000.0

    settings = {
        "top_k": top_k,
        "mode": mode,
        "use_mmr": use_mmr,
        "use_reranker": use_reranker,
    }

    log_event(
        {
            "event": "inspect_retrieval",
            "query": query,
            "settings": settings,
            "index": index_info,
            "timing_ms": timings,
            "result": {
                "n_rows": len(rows),
                "top_ids": [r["idx"] for r in rows],
            },
        },
    )

    return {
        "rows": rows,
        "timing_ms": timings,
        "index": index_info,
        "settings": settings,
    }
