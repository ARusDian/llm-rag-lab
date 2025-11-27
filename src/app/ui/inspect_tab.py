"""Inspect tab for analyzing RAG retrieval behavior and scores."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import json

import streamlit as st

from src.core.rag import inspect_retrieval
from src.app.utils.index_utils import index_health


def render_inspect_tab(store_dir: Path) -> None:
    """
    Render the Inspect Retrieval tab.

    Allows you to:
      - inspect candidate chunks
      - see FAISS / BM25 / hybrid scores
      - view timing and index info
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements

    st.subheader("Inspect Retrieval")

    # ===== Current index info =====
    health = index_health(store_dir)
    col_i1, col_i2 = st.columns([2, 3])
    with col_i1:
        st.markdown("**Index status**")
        st.write(
            f"- Chunks: `{health['chunks']}`  \n"
            f"- Dim: `{health['dim']}`  \n"
            f"- Has index: `{health['has_index']}`"
        )
    with col_i2:
        if health.get("params"):
            with st.expander("Show faiss_params.json"):
                st.code(__safe_json(health["params"]), language="json")

    st.markdown("---")

    # ===== Query & mode =====
    st.markdown("### Query & Mode")

    query = st.text_input(
        "Query to inspect",
        value="What is the main conclusion of the study?",
        help="Enter the query whose retrieval behavior you want to inspect.",
    )

    col_q1, col_q2, col_q3 = st.columns([2, 1, 1])
    with col_q1:
        mode: Literal["hybrid", "dense", "bm25"] = st.selectbox(
            "Retrieval mode",
            ["hybrid", "dense", "bm25"],
            index=0,
            help=(
                "- **hybrid**: FAISS + BM25 + heading boost\n"
                "- **dense**: FAISS only\n"
                "- **bm25**: BM25 only (no FAISS)"
            ),
        )
    with col_q2:
        top_k = st.slider(
            "Top-K to inspect",
            min_value=1,
            max_value=30,
            value=10,
            help="How many final results to display.",
        )
    with col_q3:
        use_mmr = st.checkbox(
            "Use MMR",
            value=True,
            help="Apply MMR diversification on the candidate pool.",
        )

    col_flags1, col_flags2 = st.columns([1, 1])
    with col_flags1:
        use_reranker = st.checkbox(
            "Use reranker (Cross-Encoder)",
            value=True,
            help="If enabled, compute reranker scores (without changing final order).",
        )
    with col_flags2:
        show_raw_dense = st.checkbox(
            "Show raw dense scores (debug)",
            value=False,
            help="If enabled, show notes about FAISS raw scores for debugging.",
        )

    run_btn = st.button("🔍 Run inspection", type="primary")

    st.markdown("---")

    if not run_btn:
        st.info("Enter a query and click **Run inspection** to see retrieval details.")
        return

    if not query.strip():
        st.warning("Query is empty. Please enter a query first.")
        return

    # ===== Call inspect_retrieval from core.rag =====
    with st.spinner("Running retrieval and analysis..."):
        result = inspect_retrieval(
            query,
            top_k=top_k,
            mode=mode,
            use_mmr=use_mmr,
            use_reranker=use_reranker,
        )

    rows = result.get("rows", []) or []
    timing = result.get("timing_ms", {}) or {}
    idx_info = result.get("index", {}) or {}
    settings = result.get("settings", {}) or {}
    err = result.get("error")

    if err:
        st.error(err)
        return

    # ===== Timing & index info =====
    col_t1, col_t2 = st.columns([2, 3])
    with col_t1:
        st.markdown("#### Timing")
        if timing:
            st.write(
                "\n".join(
                    f"- **{key}**: `{val:.2f} ms`"
                    for key, val in timing.items()
                    if val is not None
                )
            )
        else:
            st.write("(no timing data)")

    with col_t2:
        st.markdown("#### Index info (from inspect)")
        lines = []
        for key in [
            "have_faiss",
            "no_index",
            "type",
            "nlist",
            "nprobe",
            "using_gpu_query",
            "faiss_use_gpu_query_env",
            "n_docs",
        ]:
            if key in idx_info:
                lines.append(f"- **{key}**: `{idx_info[key]}`")
        st.write("\n".join(lines) or "(no index info)")

    st.markdown("#### Retrieval settings (effective)")
    st.write(
        f"- mode: `{settings.get('mode')}`  \n"
        f"- top_k: `{settings.get('top_k')}`  \n"
        f"- use_mmr: `{settings.get('use_mmr')}`  \n"
        f"- use_reranker: `{settings.get('use_reranker')}`"
    )

    st.markdown("---")

    # ===== Top-K results table =====
    if not rows:
        st.warning(
            "No retrieval results (rows is empty). Try another query or check the index."
        )
        return

    st.markdown("### Top results")

    table_data = []
    for row in rows:
        meta = row.get("meta") or {}
        table_data.append(
            {
                "rank": row.get("rank"),
                "idx": row.get("idx"),
                "source": meta.get("source"),
                "page": meta.get("page"),
                "section": meta.get("section_title") or meta.get("section"),
                "faiss_raw": round(row.get("faiss_raw", 0.0), 4),
                "bm25_raw": round(row.get("bm25_raw", 0.0), 4),
                "heading_boost": round(row.get("heading", 0.0), 4),
                "dense_norm": round(row.get("dense_norm", 0.0), 4),
                "bm25_norm": round(row.get("bm25_norm", 0.0), 4),
                "hybrid_score": round(row.get("hybrid_score", 0.0), 4),
                "rerank_score": (
                    round(row.get("rerank_score", 0.0), 4)
                    if "rerank_score" in row
                    else None
                ),
            }
        )

    st.dataframe(table_data, use_container_width=True)

    # ===== Detailed view per row =====
    st.markdown("---")
    st.markdown("### Result details")

    for row in rows:
        meta = row.get("meta") or {}
        rank = row.get("rank")
        idx = row.get("idx")
        header = f"#{rank} — idx={idx} — {meta.get('source','(no source)')}"
        with st.expander(header):
            col_s1, col_s2 = st.columns([2, 1])
            with col_s1:
                st.markdown("**Chunk text**")
                st.write(row.get("chunk") or "(empty)")

            with col_s2:
                st.markdown("**Scores**")
                st.write(
                    f"- faiss_raw: `{row.get('faiss_raw', 0.0):.4f}`  \n"
                    f"- bm25_raw: `{row.get('bm25_raw', 0.0):.4f}`  \n"
                    f"- heading_boost: `{row.get('heading', 0.0):.4f}`  \n"
                    f"- dense_norm: `{row.get('dense_norm', 0.0):.4f}`  \n"
                    f"- bm25_norm: `{row.get('bm25_norm', 0.0):.4f}`  \n"
                    f"- hybrid_score: `{row.get('hybrid_score', 0.0):.4f}`"
                )
                if "rerank_score" in row:
                    st.write(f"- rerank_score: `{row.get('rerank_score', 0.0):.4f}`")

                st.markdown("**Meta**")
                st.code(__safe_json(meta), language="json")

                # 🔍 Open in Explorer
                if st.button(
                    "🔍 Open in Explorer",
                    key=f"inspect_expl_{rank}_{idx}",
                    help="Open this chunk in the Explorer tab (source + char range).",
                ):
                    raw_file = (
                        meta.get("file")
                        or meta.get("source")
                        or (meta.get("source", "").split(":")[0])
                    )
                    st.session_state["explorer_source"] = raw_file
                    st.session_state["explorer_char_start"] = meta.get("char_start")
                    st.session_state["explorer_char_end"] = meta.get("char_end")
                    st.toast(
                        "Explorer focus updated for this chunk. "
                        "Switch to the Explorer tab."
                    )

    # ===== (Optional) debug raw FAISS across all docs =====
    if show_raw_dense:
        with st.expander("Debug: raw dense scores (all docs)"):
            st.write(
                "Currently, raw dense scores for *all* documents are not exposed "
                "directly from `inspect_retrieval`. You can extend that function "
                "in `rag.inspect_retrieval` and surface the data here if needed."
            )


def __safe_json(obj) -> str:
    """Pretty-print JSON safely; fall back to `str(obj)` if serialization fails."""
    try:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(obj)
