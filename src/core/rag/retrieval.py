"""Hybrid retrieval (FAISS + BM25 + heading boost) and reranking."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import os

import numpy as np

from .config import (
    TOP_K,
    TOP_K_RERANKED,
    ALPHA_HYBRID,
    CAND_EXPAND,
    EMBED_BATCH_BASE,
    HNSW_EFSEARCH,
)
from .models import encode_texts, get_reranker
from .state import (
    NO_INDEX,
    get_active_index,
    get_bm25,
    get_chunks,
    get_metas,
    get_faiss_params,
)
from .text_utils import (
    tokenize,
    heading_boost,
    expand_queries,
    apply_mmr_indices,
)


def _normalize(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype="float32")
    if x.size == 0:
        return x
    return (x - x.min()) / (x.ptp() + 1e-9)


def _faiss_search(vec: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Wrapper FAISS search dengan pengaturan nprobe / efSearch yang aman."""
    idx, _ = get_active_index()
    if idx is None:
        # no index loaded → return "empty" result
        return (
            np.zeros(k, dtype="float32"),
            -np.ones(k, dtype="int32"),
        )

    params = get_faiss_params()
    if hasattr(idx, "nprobe"):
        nlist = None
        if params and "nlist" in params:
            nlist = int(params["nlist"])
        desired = int(os.getenv("IVFPQ_NPROBE", os.getenv("IVF_NPROBE", "32")))
        if nlist is not None:
            idx.nprobe = min(desired, max(1, nlist))
        else:
            idx.nprobe = max(1, int(desired))
    if hasattr(idx, "hnsw"):
        try:
            idx.hnsw.efSearch = int(os.getenv("HNSW_EFSEARCH", str(HNSW_EFSEARCH)))
        except Exception:  # pylint: disable=broad-exception-caught
            pass

    scores, ids = idx.search(vec, k)
    return scores[0], ids[0]


def _combine_candidates(
    cands: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Gabungkan candidate list dari multi-query ke satu skor tertinggi per dokumen."""
    bucket: Dict[int, float] = {}
    for scores, ids in cands:
        for score, idx in zip(scores, ids):
            idx_int = int(idx)
            if idx_int < 0:
                continue
            if idx_int not in bucket or score > bucket[idx_int]:
                bucket[idx_int] = float(score)
    if not bucket:
        return np.array([], dtype="float32"), np.array([], dtype="int32")
    items = sorted(bucket.items(), key=lambda x: x[1], reverse=True)
    idxs = np.array([i for i, _ in items], dtype="int32")
    scs = np.array([s for _, s in items], dtype="float32")
    return scs, idxs


def retrieve(
    query: str,
    top_k: int = TOP_K,
    use_hybrid: bool = True,
    use_mmr: bool = True,
) -> List[Dict[str, Any]]:
    """Main retrieval: FAISS (dense) + BM25 + heading boost + optional MMR."""
    if NO_INDEX:
        # state module sudah mencoba load; kalau tetap NO_INDEX → tidak ada index
        return []

    chunks = get_chunks()
    metas = get_metas()
    if not chunks or len(chunks) != len(metas):
        return []

    if not query.strip():
        return []

    # Multi-query expansion (shared util di text_utils)
    variants = expand_queries(query)
    q_vecs = encode_texts(variants, batch_base=EMBED_BATCH_BASE)

    k_cand = max(CAND_EXPAND, top_k)
    dense_cands: List[Tuple[np.ndarray, np.ndarray]] = []

    # FAISS search (kalau index ada)
    for vec in q_vecs:
        scores, idxs = _faiss_search(vec.reshape(1, -1), k_cand)
        dense_cands.append((scores, idxs))
    dense_scores, dense_idx = _combine_candidates(dense_cands)

    # Kalau FAISS tidak memberi kandidat (misal index tidak ada),
    # fallback ke "semua dokumen" dengan skor 0.
    if dense_idx.size == 0:
        dense_idx = np.arange(len(chunks), dtype="int32")
        dense_scores = np.zeros_like(dense_idx, dtype="float32")

    bm25 = get_bm25()

    # Hybrid combine: dense + BM25 + heading boost
    if use_hybrid and len(dense_idx) > 0 and bm25 is not None:
        bm_all = bm25.get_scores(tokenize(query))
        bm = _normalize(bm_all[dense_idx])
        de = _normalize(dense_scores)
        hboost = np.array(
            [heading_boost(chunks[i]) for i in dense_idx],
            dtype="float32",
        )
        combo = ALPHA_HYBRID * de + (1.0 - ALPHA_HYBRID) * bm + hboost
        order = np.argsort(-combo)
        dense_idx = dense_idx[order]
        dense_scores = combo[order]

    # MMR diversification (pakai helper umum di text_utils)
    if use_mmr and len(dense_idx) > 0:
        pool = dense_idx[:k_cand]
        final_idx = apply_mmr_indices(
            q_vecs[0],
            pool,
            chunks,
            top_k=top_k,
        )
    else:
        final_idx = dense_idx[:top_k]

    results: List[Dict[str, Any]] = []
    for idx in final_idx[:top_k]:
        results.append(
            {
                "score": 0.0,
                "chunk": chunks[idx],
                "meta": metas[idx],
                "idx": int(idx),
            },
        )
    return results


def rerank(
    query: str,
    cands: List[Dict[str, Any]],
    top_k_reranked: int = TOP_K_RERANKED,
    use_reranker: bool = True,
) -> List[Dict[str, Any]]:
    """Optional reranking with CrossEncoder; falls back to original order."""
    if not cands:
        return []
    reranker = get_reranker() if use_reranker else None
    if reranker is None:
        return cands[:top_k_reranked]
    pairs = [(query, c["chunk"]) for c in cands]
    scores = reranker.predict(pairs)
    for cand, score in zip(cands, scores):
        cand["rerank_score"] = float(score)
    cands.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    return cands[:top_k_reranked]
