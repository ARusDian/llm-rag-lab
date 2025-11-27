"""Performance dashboard tab for analyzing RAG latency and event logs."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.app.utils.health_utils import load_perf_df


def render_performance_tab(log_file: Path) -> None:
    """
    Render the RAG Performance Dashboard.

    Features:
        - Load and filter events from rag_events.jsonl
        - Display timing metrics (retrieval, reranking, LLM)
        - Plot time series
        - Export filtered rows
    """
    # pylint: disable=too-many-locals

    st.subheader("⚡ RAG Performance Dashboard")

    # ==== Load Data ====
    df, message = load_perf_df(log_file)
    if df is None:
        st.info(message or "No performance data yet.")
        return

    st.caption(f"Total logged answers: {len(df)}")

    # ==== Filters ====
    st.markdown("### Filters")

    col_f1, col_f2, col_f3 = st.columns(3)

    with col_f1:
        event_sel = st.multiselect(
            "Event type",
            options=sorted(df["event"].dropna().unique().tolist()),
            default=sorted(df["event"].dropna().unique().tolist()),
        )

    with col_f2:
        intent_sel = st.multiselect(
            "Intent",
            options=sorted(df["intent"].dropna().unique().tolist()),
            default=sorted(df["intent"].dropna().unique().tolist()),
        )

    with col_f3:
        index_type_sel = st.multiselect(
            "Index type",
            options=sorted(df["index_type"].dropna().unique().tolist()),
            default=sorted(df["index_type"].dropna().unique().tolist()),
        )

    # ==== Apply Filter ====
    mask = (
        df["event"].isin(event_sel)
        & df["intent"].isin(intent_sel)
        & df["index_type"].isin(index_type_sel)
    )
    dfv = df[mask].copy()

    st.caption(f"Filtered rows: {len(dfv)}")

    if dfv.empty:
        st.warning("No rows after filtering. Relax your filters.")
        return

    # ==== Metrics Summary ====
    st.markdown("---")
    st.markdown("### Key Performance Metrics")

    col_m1, col_m2, col_m3 = st.columns(3)

    with col_m1:
        st.metric(
            "Median total latency (ms)",
            f"{dfv['total_ms'].median():.1f}" if dfv["total_ms"].notna().any() else "–",
        )

    with col_m2:
        st.metric(
            "Median retrieve time (ms)",
            (
                f"{dfv['retrieve_ms'].median():.1f}"
                if dfv["retrieve_ms"].notna().any()
                else "–"
            ),
        )

    with col_m3:
        st.metric(
            "Median LLM time (ms)",
            f"{dfv['llm_ms'].median():.1f}" if dfv["llm_ms"].notna().any() else "–",
        )

    # ==== Time Series Chart ====
    st.markdown("---")
    st.markdown("### Timing Over Time")

    if dfv["ts"].notna().any():
        ts_df = dfv.set_index("ts")[
            ["total_ms", "retrieve_ms", "rerank_ms", "llm_ms", "llm_expand_ms"]
        ]
        st.line_chart(ts_df)
    else:
        st.info("No valid timestamps in the log file.")

    # ==== Raw Table ====
    st.markdown("---")
    st.markdown("### Raw Events")

    cols_to_show = [
        "ts",
        "event",
        "intent",
        "total_ms",
        "retrieve_ms",
        "rerank_ms",
        "llm_ms",
        "llm_expand_ms",
        "top_k_used",
        "index_type",
        "using_gpu_query",
        "n_candidates",
        "n_finals",
        "n_sources",
        "answer_len_chars",
        "query",
    ]

    st.dataframe(dfv[cols_to_show], use_container_width=True)

    # ==== Export ====
    st.markdown("---")
    if st.button("⬇ Export filtered data to CSV"):
        st.download_button(
            "Download CSV",
            data=dfv.to_csv(index=False),
            file_name="rag_performance_filtered.csv",
            mime="text/csv",
        )
