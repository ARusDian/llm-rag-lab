"""High-level QA entrypoint: answer() with RAG + logging."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import time

from ..llm.ollama import chat
from .config import TOP_K, TOP_K_RERANKED, log_event
from .prompts import detect_intent, prompt_with_ctx, prompt_no_ctx
from .retrieval import retrieve, rerank
from .state import get_index_info


def answer(
    query: str,
    top_k: int = TOP_K,
    use_reranker: bool = True,
    use_hybrid: bool = True,
    use_mmr: bool = True,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Main QA entrypoint: RAG if retrieval returns candidates, else LLM-only.

    Returns:
        answer_text, sources, final_chunks
    """
    t0 = time.time()
    intent = detect_intent(query)
    topk_use = max(top_k, 12) if intent in ("detailed", "example") else top_k

    # --- retrieval ---
    t1 = time.time()
    cands = retrieve(
        query,
        top_k=topk_use,
        use_hybrid=use_hybrid,
        use_mmr=use_mmr,
    )
    t2 = time.time()

    if cands:
        # --- rerank ---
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

        # --- generation with context ---
        output = chat(prompt_with_ctx(query, finals))
        t4 = time.time()

        # optional expansion
        if intent in ("detailed", "example") and len(output) < 600:
            expand_msgs = [
                {
                    "role": "system",
                    "content": "Make the previous answer more complete and structured.",
                },
                {
                    "role": "user",
                    "content": (
                        "Using the same document context, expand the answer with "
                        "background, methods, results/findings, analysis, and "
                        "limitations if any. Produce 3–6 coherent paragraphs."
                    ),
                },
                {"role": "assistant", "content": output},
            ]
            output = chat(expand_msgs)
            t5 = time.time()
        else:
            t5 = t4

        # collect sources
        sources: List[Dict[str, Any]] = []
        for i, cand in enumerate(finals, start=1):
            meta = cand["meta"]
            src = meta.get("source", "")
            page = meta.get("page")
            char_start = meta.get("char_start")
            char_end = meta.get("char_end")
            label = f"{src}" + (f":{page}" if page else "")
            sources.append(
                {
                    "ref": i,
                    "source": label,
                    "char_start": char_start,
                    "char_end": char_end,
                    "score": cand.get(
                        "rerank_score",
                        cand.get("score", 0.0),
                    ),
                },
            )

        index_info = get_index_info()

        log_event(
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
                "index": index_info,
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
            },
        )

        return output, sources, finals

    # --- LLM-only fallback ---
    t3 = time.time()
    output = chat(prompt_no_ctx(query))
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
                    "content": (
                        "Add structure, context, and relevant examples if appropriate."
                    ),
                },
                {"role": "assistant", "content": output},
            ],
        )
        t5 = time.time()
    else:
        t5 = t4

    index_info = get_index_info(no_index_override=True)

    log_event(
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
            "index": index_info,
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
        },
    )

    return output, [], []
