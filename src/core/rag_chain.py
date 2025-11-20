# src/core/rag_chain.py
from __future__ import annotations
from pathlib import Path
import os, json, pickle, re, time
from datetime import datetime
import numpy as np
from typing import List, Tuple, Dict, Any

# -------- Optional FAISS --------
try:
    import faiss  # type: ignore

    HAVE_FAISS = True
except Exception:
    faiss = None
    HAVE_FAISS = False

# -------- Torch for GPU/AMP --------
try:
    import torch

    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

from .llm.ollama import chat

load_dotenv()

# ========= Paths =========
BASE_DIR = Path(__file__).resolve().parents[2]
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))

# ========= Logging config =========
LOG_DIR = Path(os.getenv("LOG_DIR") or (BASE_DIR / "logs"))
LOG_FILE = LOG_DIR / "rag_events.jsonl"


def _log_event(payload: Dict[str, Any]) -> None:
    """Append one JSON line for offline analysis. Never crash the app."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        payload = dict(payload)
        if "ts" not in payload:
            payload["ts"] = datetime.utcnow().isoformat() + "Z"
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        # best effort only
        pass


# ========= Retrieval / Embedding Config =========
TOP_K = int(os.getenv("TOP_K", 6))
TOP_K_RERANKED = int(os.getenv("TOP_K_RERANKED", 3))
EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

ALPHA_HYBRID = float(os.getenv("ALPHA_HYBRID", 0.7))
CAND_EXPAND = int(os.getenv("CAND_EXPAND", 50))

# Embedding Perf
EMBED_DEVICE_STR = os.getenv("EMBED_DEVICE", "auto").lower()  # auto|cuda|cpu
EMBED_DTYPE_STR = os.getenv("EMBED_DTYPE", "fp16").lower()  # fp16|fp32
EMBED_BATCH_BASE = int(os.getenv("EMBED_BATCH_BASE", os.getenv("EMBED_BATCH", "128")))
TORCH_NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", 8))

# FAISS Query Perf
FAISS_USE_GPU_QUERY = os.getenv("FAISS_USE_GPU_QUERY", "1") == "1"
FAISS_DEVICE = int(os.getenv("FAISS_DEVICE", 0))
HNSW_EFSEARCH = int(os.getenv("HNSW_EFSEARCH", 64))

# -------- BM25 tokenization (ID) + heading boost --------
ID_STOP = set(
    "yang dan di ke dari pada untuk dengan ini itu adalah bahwa atau dalam oleh jika maka telah akan juga bisa tidak tanpa serta sebagai kepada terhadap".split()
)

TA_HEADING_PAT = re.compile(
    r"\b(bab\s*v|bab\s*5|hasil\s+dan\s+pembahasan|hasil\s+penelitian|kesimpulan)\b",
    re.I,
)


def _tokenize_id(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    return [t for t in toks if t and t not in ID_STOP]


def _heading_boost(text: str) -> float:
    return 0.15 if TA_HEADING_PAT.search(text or "") else 0.0


# ========= State (loaded at import) =========
emb_model: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None

_meta: Dict[str, Any] | None = None
_metas: List[dict] = []
_chunks: List[str] = []
_bm25: BM25Okapi | None = None

_index_cpu = None
_index_gpu = None
_gpu_res = None
_faiss_params: Dict[str, Any] | None = None
NO_INDEX = True


# ========= Helpers: device/dtype =========
def _select_device():
    if EMBED_DEVICE_STR == "cuda":
        return "cuda" if (HAVE_TORCH and torch.cuda.is_available()) else "cpu"
    if EMBED_DEVICE_STR == "cpu":
        return "cpu"
    return "cuda" if (HAVE_TORCH and torch.cuda.is_available()) else "cpu"


def _select_dtype():
    if EMBED_DTYPE_STR == "fp16" and HAVE_TORCH and torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _encode_texts(
    model: SentenceTransformer, texts: List[str], batch_base=128
) -> np.ndarray:
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype="float32")

    device = _select_device()
    dtype = _select_dtype()
    if HAVE_TORCH:
        if device == "cpu":
            torch.set_num_threads(TORCH_NUM_THREADS)
        else:
            torch.set_grad_enabled(False)
            torch.backends.cuda.matmul.allow_tf32 = True

    bs = max(8, int(batch_base))
    out = []
    i = 0
    while i < len(texts):
        for attempt in (0, 1, 2, 3):
            try:
                j = min(len(texts), i + bs)
                chunk = texts[i:j]
                if HAVE_TORCH and device == "cuda" and dtype == torch.float16:
                    with torch.inference_mode(), torch.amp.autocast("cuda"):
                        vec = model.encode(
                            chunk,
                            batch_size=bs,
                            show_progress_bar=False,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            device=device,
                        )
                else:
                    vec = model.encode(
                        chunk,
                        batch_size=bs,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        device=device if HAVE_TORCH else None,
                    )
                out.append(vec.astype("float32"))
                i = j
                break
            except Exception as e:
                if "CUDA out of memory" in str(e) and bs > 8:
                    bs = max(8, bs // 2)
                else:
                    raise
    return np.vstack(out).astype("float32")


# ========= FAISS load & GPU attach =========
def _load_faiss_params():
    global _faiss_params
    p = STORE_DIR / "faiss_params.json"
    if p.exists():
        try:
            _faiss_params = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _faiss_params = None
    else:
        _faiss_params = None


def _attach_gpu_if_needed():
    """Move CPU index to GPU for search if enabled."""
    global _index_cpu, _index_gpu, _gpu_res
    if not HAVE_FAISS:
        return
    if _index_cpu is None:
        _index_gpu = None
        return
    if not FAISS_USE_GPU_QUERY or not (HAVE_TORCH and torch.cuda.is_available()):
        _index_gpu = None
        return
    try:
        if _gpu_res is None and hasattr(faiss, "StandardGpuResources"):
            _gpu_res = faiss.StandardGpuResources()
        if _gpu_res is not None:
            _index_gpu = faiss.index_cpu_to_gpu(_gpu_res, FAISS_DEVICE, _index_cpu)
        else:
            _index_gpu = None
    except Exception:
        _index_gpu = None


def _active_index():
    """Return (index, is_gpu)"""
    if _index_gpu is not None:
        return _index_gpu, True
    return _index_cpu, False


# ========= Reranker =========
def _get_reranker() -> CrossEncoder | None:
    global _reranker
    if _reranker is None and RERANKER_MODEL_NAME:
        try:
            _reranker = CrossEncoder(RERANKER_MODEL_NAME)
        except Exception:
            _reranker = None
    return _reranker


# ========= Load index & meta =========
def _try_load_index():
    global emb_model, _meta, _metas, _chunks, _bm25
    global _index_cpu, _index_gpu, _gpu_res, NO_INDEX

    # embed model (lazy)
    if emb_model is None:
        emb_model = SentenceTransformer(EMBED_MODEL_NAME)

    _meta = None
    _metas = []
    _chunks = []
    _bm25 = None
    _index_cpu = None
    _index_gpu = None

    meta_path = STORE_DIR / "meta.pkl"
    faiss_path = STORE_DIR / "faiss.index"

    # meta/chunks
    if meta_path.exists():
        try:
            _meta = pickle.load(open(meta_path, "rb"))
            _metas = _meta.get("metas", []) or []
            _chunks = _meta.get("chunks", []) or []
            if _chunks:
                _bm25 = BM25Okapi([_tokenize_id(c) for c in _chunks])
        except Exception:
            _meta = None
            _metas, _chunks, _bm25 = [], [], None

    # faiss params
    _load_faiss_params()

    # faiss index (CPU)
    if HAVE_FAISS and faiss_path.exists():
        try:
            _index_cpu = faiss.read_index(str(faiss_path))
        except Exception:
            _index_cpu = None

    # attach GPU if desired
    _attach_gpu_if_needed()

    # mark availability
    NO_INDEX = not (
        (_index_cpu is not None or _index_gpu is not None)
        and _chunks
        and len(_metas) == len(_chunks)
    )


# load on import
_try_load_index()


def reload_index():
    """Call from UI after rebuild."""
    _try_load_index()


# ========= Retrieval utilities =========
def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    if x.size == 0:
        return x
    return (x - x.min()) / (x.ptp() + 1e-9)


def _mmr(
    query_vec: np.ndarray, cand_vecs: np.ndarray, top_k=6, lambda_mult=0.5
) -> List[int]:
    if len(cand_vecs) == 0:
        return []
    sim_q = (cand_vecs @ query_vec.T).reshape(-1)
    selected = [int(np.argmax(sim_q))]
    remaining = set(range(len(cand_vecs))) - set(selected)
    while len(selected) < min(top_k, len(cand_vecs)) and remaining:
        sims_to_sel = np.max(cand_vecs[list(remaining)] @ cand_vecs[selected].T, axis=1)
        mmr_score = (
            lambda_mult * sim_q[list(remaining)] - (1 - lambda_mult) * sims_to_sel
        )
        choose = list(remaining)[int(np.argmax(mmr_score))]
        selected.append(choose)
        remaining.remove(choose)
    return selected


def _expand_queries(q: str) -> List[str]:
    # simple multi-query + light paraphrase
    base = [q.strip()]
    variants = [f"{q} summary", f"explain {q}", f"{q} definition"]
    seen, out = set(), []
    for t in base + variants:
        if t and t not in seen:
            out.append(t)
            seen.add(t)
    return out


def _faiss_search(vec: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    idx, is_gpu = _active_index()
    if idx is None:
        return np.array([], dtype="float32"), np.array([], dtype="int32")

    # set search params safely
    if HAVE_FAISS:
        # IVF / PQ nprobe clamp
        if hasattr(idx, "nprobe"):
            nlist = None
            if _faiss_params and "nlist" in _faiss_params:
                nlist = int(_faiss_params["nlist"])
            desired = int(os.getenv("IVFPQ_NPROBE", os.getenv("IVF_NPROBE", "32")))
            if nlist is not None:
                idx.nprobe = min(desired, max(1, nlist))
            else:
                idx.nprobe = max(1, int(desired))
        # HNSW efSearch
        if hasattr(idx, "hnsw"):
            try:
                idx.hnsw.efSearch = int(os.getenv("HNSW_EFSEARCH", HNSW_EFSEARCH))
            except Exception:
                pass

    scores, ids = idx.search(vec, k)
    return scores[0], ids[0]


def _combine_candidates(
    cands: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    bucket: Dict[int, float] = {}
    for scs, ids in cands:
        for s, i in zip(scs, ids):
            if int(i) < 0:
                continue
            if i not in bucket or s > bucket[i]:
                bucket[i] = float(s)
    if not bucket:
        return np.array([], dtype="float32"), np.array([], dtype="int32")
    items = sorted(bucket.items(), key=lambda x: x[1], reverse=True)
    idxs = np.array([i for i, _ in items], dtype="int32")
    scs = np.array([s for _, s in items], dtype="float32")
    return scs, idxs


# ========= Retrieval main =========
def retrieve(
    query: str,
    top_k: int = TOP_K,
    use_hybrid: bool = True,
    use_mmr: bool = True,
) -> List[Dict[str, Any]]:
    if NO_INDEX:
        _try_load_index()
    if not _chunks:
        return []

    # encode multi-query
    q_variants = _expand_queries(query)
    q_vecs = _encode_texts(emb_model, q_variants, batch_base=EMBED_BATCH_BASE)

    # dense → combine
    k_cand = max(CAND_EXPAND, top_k)
    dense_cands = []
    if HAVE_FAISS and (_index_cpu is not None or _index_gpu is not None):
        for v in q_vecs:
            sc, ix = _faiss_search(v.reshape(1, -1), k_cand)
            dense_cands.append((sc, ix))
        dense_scores, dense_idx = _combine_candidates(dense_cands)
    else:
        # FAISS missing → BM25-only candidate pool = all docs
        dense_idx = np.arange(len(_chunks), dtype="int32")
        dense_scores = np.zeros_like(dense_idx, dtype="float32")

    # Hybrid (dense + BM25) + heading boost
    if use_hybrid and len(dense_idx) > 0 and _bm25 is not None:
        bm_all = _bm25.get_scores(_tokenize_id(query))
        bm = _normalize(bm_all[dense_idx])
        de = _normalize(dense_scores)
        hboost = np.array(
            [_heading_boost(_chunks[i]) for i in dense_idx], dtype="float32"
        )
        combo = ALPHA_HYBRID * de + (1.0 - ALPHA_HYBRID) * bm + hboost
        order = np.argsort(-combo)
        dense_idx = dense_idx[order]
        dense_scores = combo[order]

    # MMR diversification
    if use_mmr and len(dense_idx) > 0:
        pool = dense_idx[:k_cand]
        docs = [_chunks[i] for i in pool]
        doc_vecs = _encode_texts(
            emb_model, docs, batch_base=max(32, EMBED_BATCH_BASE // 2)
        )
        mmr_pick = _mmr(
            q_vecs[0].reshape(1, -1), doc_vecs, top_k=top_k, lambda_mult=0.5
        )
        final_idx = pool[np.array(mmr_pick, dtype="int32")]
    else:
        final_idx = dense_idx[:top_k]

    results: List[Dict[str, Any]] = []
    for ix in final_idx[:top_k]:
        meta = _metas[ix]
        results.append(
            {
                "score": 0.0,
                "chunk": _chunks[ix],
                "meta": meta,
                "idx": int(ix),
            }
        )
    return results


def rerank(
    query: str,
    cands: List[Dict[str, Any]],
    top_k_reranked: int = TOP_K_RERANKED,
    use_reranker: bool = True,
) -> List[Dict[str, Any]]:
    if not cands:
        return []
    rr = _get_reranker() if use_reranker else None
    if rr is None:
        return cands[:top_k_reranked]
    pairs = [(query, c["chunk"]) for c in cands]
    scores = rr.predict(pairs)
    for c, s in zip(cands, scores):
        c["rerank_score"] = float(s)
    cands.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    return cands[:top_k_reranked]


# ========= Intent & Prompts =========
def _detect_intent(q: str) -> str:
    ql = (q or "").lower()
    if re.search(
        r"\b(abstrak|ringkasan|hasil|kesimpulan|pembahasan|analisis|metodologi|tujuan)\b",
        ql,
    ):
        return "detailed"
    if re.search(r"\b(contoh|ilustrasi|kasus|aplikasi|studi kasus)\b", ql):
        return "example"
    if re.search(r"\b(apa itu|siapa|kapan|dimana|di mana|sebutkan|berapa)\b", ql):
        return "short"
    return "balanced"


def _prompt_with_ctx(query: str, contexts: List[Dict[str, Any]]):
    intent = _detect_intent(query)
    ctx = "\n\n---\n\n".join([c["chunk"] for c in contexts])
    sys = (
        "You are a retrieval-augmented assistant. Answer ONLY using the provided context. "
        "If the information is not present, say you don't know."
    )
    styles = {
        "detailed": "Give a comprehensive and structured answer (3–6 paragraphs). "
        "Cover background, goals, methodology, findings, analysis, and limitations if present.",
        "example": "Explain the concept with 1–2 relevant examples from the context.",
        "short": "Answer briefly and directly to the point.",
        "balanced": "Answer clearly and informatively with good structure.",
    }
    user = (
        f"Document context:\n{ctx}\n\n"
        f"Question: {query}\n\n{styles[intent]}\n"
        "Include [n]-style references that point to the source when relevant."
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _prompt_no_ctx(query: str):
    intent = _detect_intent(query)
    styles = {
        "detailed": "Give a comprehensive and structured explanation.",
        "example": "Explain with one or two concrete examples.",
        "short": "Answer briefly and clearly.",
        "balanced": "Answer clearly and informatively.",
    }
    sys = "You are a general AI assistant. If you are not sure, say that you are not sure."
    user = f"Question: {query}\n{styles[intent]}"
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


# ========= Public: Inspect Retrieval =========
def inspect_retrieval(
    query: str,
    top_k: int = 10,
    mode: str = "hybrid",  # "hybrid" | "dense" | "bm25"
    use_mmr: bool = True,
    use_reranker: bool = True,
) -> Dict[str, Any]:
    """
    Debug/inspection helper for the UI.

    Returns:
      {
        "rows": [
          {
            "rank": int,
            "idx": int,
            "chunk": str,
            "meta": {...},
            "faiss_raw": float,
            "bm25_raw": float,
            "heading": float,
            "dense_norm": float,
            "bm25_norm": float,
            "hybrid_score": float,
            "rerank_score": float | None
          }, ...
        ],
        "timing_ms": {...},
        "index": {...},
        "settings": {...},
      }
    """
    t0 = time.time()
    # normalize mode
    mode = (mode or "hybrid").lower()
    if mode not in ("hybrid", "dense", "bm25"):
        mode = "hybrid"

    if NO_INDEX:
        _try_load_index()
    if not _chunks:
        return {
            "rows": [],
            "timing_ms": {},
            "index": {
                "have_faiss": HAVE_FAISS,
                "no_index": True,
            },
            "settings": {
                "top_k": top_k,
                "mode": mode,
                "use_mmr": use_mmr,
                "use_reranker": use_reranker,
            },
            "error": "No index or chunks loaded. Rebuild index first.",
        }

    # ---- encode queries ----
    t1 = time.time()
    q_variants = _expand_queries(query)
    q_vecs = _encode_texts(emb_model, q_variants, batch_base=EMBED_BATCH_BASE)
    t2 = time.time()

    n_docs = len(_chunks)
    k_cand = max(CAND_EXPAND, top_k)

    # ---- dense / FAISS ----
    dense_scores = None
    dense_idx = None
    dense_raw_all = np.zeros(n_docs, dtype="float32")

    if HAVE_FAISS and (_index_cpu is not None or _index_gpu is not None):
        dense_cands = []
        for v in q_vecs:
            sc, ix = _faiss_search(v.reshape(1, -1), k_cand)
            dense_cands.append((sc, ix))
        dense_scores, dense_idx = _combine_candidates(dense_cands)

        # scatter raw scores into full-length array for inspection
        for scs, ids in dense_cands:
            for s, i in zip(scs, ids):
                if int(i) < 0:
                    continue
                if s > dense_raw_all[int(i)]:
                    dense_raw_all[int(i)] = float(s)
    else:
        # no FAISS: treat as 0 dense_score
        dense_idx = np.arange(n_docs, dtype="int32")
        dense_scores = np.zeros_like(dense_idx, dtype="float32")

    t3 = time.time()

    # ---- BM25 over all docs ----
    if _bm25 is not None:
        bm_all = _bm25.get_scores(_tokenize_id(query))
    else:
        bm_all = np.zeros(n_docs, dtype="float32")
    t4 = time.time()

    # ---- build candidate set depending on mode ----
    if mode == "bm25":
        # BM25-only: rank by BM25 globally
        order_bm = np.argsort(-bm_all)
        cand_idx = order_bm[: max(k_cand, top_k)]
        dense_scores_sub = np.zeros_like(cand_idx, dtype="float32")
    else:
        # dense or hybrid: use FAISS candidate set
        cand_idx = dense_idx
        dense_scores_sub = dense_scores

    bm_sub = bm_all[cand_idx]
    hboost = np.array([_heading_boost(_chunks[i]) for i in cand_idx], dtype="float32")

    # normalized
    if mode == "dense":
        de_norm = _normalize(dense_scores_sub)
        bm_norm = np.zeros_like(de_norm, dtype="float32")
        hybrid = de_norm  # for display: "hybrid" = dense-only score
    elif mode == "bm25":
        de_norm = np.zeros_like(bm_sub, dtype="float32")
        bm_norm = _normalize(bm_sub)
        hybrid = bm_norm + hboost
    else:
        # hybrid
        de_norm = _normalize(dense_scores_sub)
        bm_norm = _normalize(bm_sub)
        hybrid = ALPHA_HYBRID * de_norm + (1.0 - ALPHA_HYBRID) * bm_norm + hboost

    order = np.argsort(-hybrid)
    cand_idx = cand_idx[order]
    dense_scores_sub = dense_scores_sub[order]
    bm_sub = bm_sub[order]
    hboost = hboost[order]
    de_norm = de_norm[order]
    bm_norm = bm_norm[order]
    hybrid = hybrid[order]

    t5 = time.time()

    # ---- MMR over candidate pool ----
    if use_mmr and len(cand_idx) > 0:
        pool = cand_idx[:k_cand]
        docs = [_chunks[i] for i in pool]
        doc_vecs = _encode_texts(
            emb_model, docs, batch_base=max(32, EMBED_BATCH_BASE // 2)
        )
        mmr_pick = _mmr(
            q_vecs[0].reshape(1, -1),
            doc_vecs,
            top_k=top_k,
            lambda_mult=0.5,
        )
        final_idx = pool[np.array(mmr_pick, dtype="int32")]
    else:
        final_idx = cand_idx[:top_k]

    t6 = time.time()

    # ---- build score map (per idx) ----
    score_map: Dict[int, Dict[str, float]] = {}
    for pos, ix in enumerate(cand_idx):
        ix_int = int(ix)
        score_map[ix_int] = {
            "faiss_raw": float(dense_scores_sub[pos]),
            "bm25_raw": float(bm_sub[pos]),
            "heading": float(hboost[pos]),
            "dense_norm": float(de_norm[pos]),
            "bm25_norm": float(bm_norm[pos]),
            "hybrid_score": float(hybrid[pos]),
        }

    # ---- build rows for final top_k ----
    rows: List[Dict[str, Any]] = []
    for rank, ix in enumerate(final_idx, start=1):
        ix_int = int(ix)
        meta = _metas[ix_int]
        chunk = _chunks[ix_int]
        s = score_map.get(ix_int, {})
        row = {
            "rank": rank,
            "idx": ix_int,
            "chunk": chunk,
            "meta": meta,
            "faiss_raw": s.get("faiss_raw", 0.0),
            "bm25_raw": s.get("bm25_raw", 0.0),
            "heading": s.get("heading", 0.0),
            "dense_norm": s.get("dense_norm", 0.0),
            "bm25_norm": s.get("bm25_norm", 0.0),
            "hybrid_score": s.get("hybrid_score", 0.0),
        }
        rows.append(row)

    t7 = time.time()

    # ---- optional reranker scores (do NOT re-sort) ----
    if use_reranker and rows:
        rr = _get_reranker()
        if rr is not None:
            pairs = [(query, r["chunk"]) for r in rows]
            scores = rr.predict(pairs)
            for r, s in zip(rows, scores):
                r["rerank_score"] = float(s)

    t8 = time.time()

    # ---- index info for logging/UI ----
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

    index_info = {
        "have_faiss": HAVE_FAISS,
        "no_index": False,
        "type": idx_type,
        "nlist": nlist,
        "nprobe": nprobe,
        "using_gpu_query": bool(_index_gpu is not None),
        "faiss_use_gpu_query_env": os.getenv("FAISS_USE_GPU_QUERY", "0"),
        "n_docs": len(_chunks),
    }

    timing_ms = {
        "total": (t8 - t0) * 1000.0,
        "encode_query": (t2 - t1) * 1000.0,
        "dense_search": (t3 - t2) * 1000.0,
        "bm25": (t4 - t3) * 1000.0,
        "combine": (t5 - t4) * 1000.0,
        "mmr": (t6 - t5) * 1000.0,
        "prep_rows": (t7 - t6) * 1000.0,
        "rerank": (t8 - t7) * 1000.0,
    }

    settings = {
        "top_k": top_k,
        "mode": mode,
        "use_mmr": use_mmr,
        "use_reranker": use_reranker,
    }

    # ---- JSONL logging (light) ----
    _log_event(
        {
            "event": "inspect_retrieval",
            "query": query,
            "settings": settings,
            "index": index_info,
            "timing_ms": timing_ms,
            "result": {
                "n_rows": len(rows),
                "top_ids": [r["idx"] for r in rows],
            },
        }
    )

    return {
        "rows": rows,
        "timing_ms": timing_ms,
        "index": index_info,
        "settings": settings,
    }


# ========= Public: QA =========
def answer(
    query: str,
    top_k: int = TOP_K,
    use_reranker: bool = True,
    use_hybrid: bool = True,
    use_mmr: bool = True,
):
    t0 = time.time()
    intent = _detect_intent(query)
    topk_use = max(top_k, 12) if intent in ("detailed", "example") else top_k

    # retrieval
    t1 = time.time()
    cands = retrieve(query, top_k=topk_use, use_hybrid=use_hybrid, use_mmr=use_mmr)
    t2 = time.time()

    # if we have candidates, do RAG; else LLM-only
    if cands:
        # rerank
        finals = rerank(
            query,
            cands,
            (
                TOP_K_RERANKED
                if intent not in ("detailed", "example")
                else max(TOP_K_RERANKED, 5)
            ),
            use_reranker=use_reranker,
        )
        t3 = time.time()

        # generation
        output = chat(_prompt_with_ctx(query, finals))
        t4 = time.time()

        # optional expansion for detailed/example if too short
        if intent in ("detailed", "example") and len(output) < 600:
            expand_msgs = [
                {
                    "role": "system",
                    "content": "Make the previous answer more complete and structured.",
                },
                {
                    "role": "user",
                    "content": (
                        "Using the same document context, expand the answer with background, methods, "
                        "results/findings, analysis, and limitations if any. Produce 3–6 coherent paragraphs."
                    ),
                },
                {"role": "assistant", "content": output},
            ]
            output = chat(expand_msgs)
            t5 = time.time()
        else:
            t5 = t4

        # collect sources
        sources = []
        for i, c in enumerate(finals, start=1):
            meta = c["meta"]
            src = meta.get("source", "")
            page = meta.get("page")
            s_ch = meta.get("char_start")
            e_ch = meta.get("char_end")
            label = f"{src}" + (f":{page}" if page else "")
            sources.append(
                {
                    "ref": i,
                    "source": label,
                    "char_start": s_ch,
                    "char_end": e_ch,
                    "score": c.get("rerank_score", c.get("score", 0.0)),
                }
            )

        # --- logging JSONL ---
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

        _log_event(
            {
                "event": "answer",
                "query": query,
                "intent": intent,
                "settings": {
                    "top_k": top_k,
                    "top_k_used": topk_use,
                    "use_reranker": use_reranker,
                    "use_hybrid": use_hybrid,
                    "use_mmr": use_mmr,
                },
                "index": {
                    "have_faiss": HAVE_FAISS,
                    "no_index": NO_INDEX,
                    "type": idx_type,
                    "nlist": nlist,
                    "nprobe": nprobe,
                    "using_gpu_query": bool(_index_gpu is not None),
                    "faiss_use_gpu_query_env": os.getenv("FAISS_USE_GPU_QUERY", "0"),
                },
                "timing_ms": {
                    "total": (t5 - t0) * 1000.0,
                    "retrieve": (t2 - t1) * 1000.0,
                    "rerank": (t3 - t2) * 1000.0,
                    "llm": (t4 - t3) * 1000.0,
                    "llm_expand": (t5 - t4) * 1000.0,
                },
                "result": {
                    "answer_len_chars": len(output or ""),
                    "n_candidates": len(cands),
                    "n_finals": len(finals),
                    "n_sources": len(sources),
                },
            }
        )

        return output, sources, finals

    # --- Fallback LLM-only ---
    t3 = time.time()
    output = chat(_prompt_no_ctx(query))
    t4 = time.time()
    if intent in ("detailed", "example") and len(output) < 600:
        output = chat(
            [
                {
                    "role": "system",
                    "content": "Make the answer more detailed and informative.",
                },
                {
                    "role": "user",
                    "content": "Add structure, context, and relevant examples if appropriate.",
                },
                {"role": "assistant", "content": output},
            ]
        )
        t5 = time.time()
    else:
        t5 = t4

    _log_event(
        {
            "event": "answer_llm_only",
            "query": query,
            "intent": intent,
            "settings": {
                "top_k": top_k,
                "use_reranker": use_reranker,
                "use_hybrid": use_hybrid,
                "use_mmr": use_mmr,
            },
            "index": {
                "have_faiss": HAVE_FAISS,
                "no_index": True,
            },
            "timing_ms": {
                "total": (t5 - t0) * 1000.0,
                "llm": (t4 - t3) * 1000.0,
                "llm_expand": (t5 - t4) * 1000.0,
            },
            "result": {
                "answer_len_chars": len(output or ""),
                "n_candidates": 0,
                "n_finals": 0,
                "n_sources": 0,
            },
        }
    )

    return output, [], []
