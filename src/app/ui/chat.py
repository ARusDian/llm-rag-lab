"""Chat tab UI for the RAG Lab application."""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

import streamlit as st

from src.core.rag import answer as rag_answer
from src.core.rag import _prompt_with_ctx, _prompt_no_ctx
from src.core.llm.ollama import chat_stream


def render_chat_tab(
    store_dir: Path,
    *,
    top_k: int,
    use_reranker: bool,
    use_hybrid: bool,
    use_mmr: bool,
) -> None:
    """
    Render the Chat tab contents.

    Called from app.py inside: `with tab_chat: ...`.
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements

    st.subheader("Chat")

    # --- state for streaming ---
    if "stop_stream" not in st.session_state:
        st.session_state["stop_stream"] = False
    if "streaming" not in st.session_state:
        st.session_state["streaming"] = False
    if "stream_text" not in st.session_state:
        st.session_state["stream_text"] = ""

    def _set_stop() -> None:
        st.session_state["stop_stream"] = True

    # --- input & buttons ---
    q = st.text_input(
        "Ask something about your documents:",
        "What is the main summary of the documents?",
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        ask_click = st.button("Ask", type="primary")
    with c2:
        ask_stream = st.button("Ask (streaming)")

    # --- warn if index is missing ---
    meta_file = store_dir / "meta.pkl"
    if (ask_click or ask_stream) and (not meta_file.exists()):
        st.info(
            "No `meta.pkl` found. Go to **Documents** → **Rebuild Index** after "
            "uploading documents. Without an index, LLM-only mode can still answer "
            "but without grounded sources."
        )

    # ===================== NON-STREAM MODE =====================
    if ask_click:
        with st.spinner("Generating answer..."):
            res = rag_answer(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                use_hybrid=use_hybrid,
                use_mmr=use_mmr,
            )
            # normalize result (answer may return different tuple variants)
            if isinstance(res, tuple) and len(res) >= 3:
                output, sources, _ = res
            elif isinstance(res, tuple) and len(res) == 2:
                output, sources = res
            else:
                output, sources = str(res), []

        st.markdown("### Answer")
        st.write(output)

        st.markdown("### Sources")
        _render_sources(sources, key_prefix="chat_")

    # ===================== STREAM MODE =====================
    if ask_stream:
        # trigger streaming on the next rerun
        st.session_state["stop_stream"] = False
        st.session_state["streaming"] = True
        st.session_state["stream_text"] = ""

    if st.session_state.get("streaming"):
        out_box = st.empty()
        stop_col1, _ = st.columns([1, 4])
        with stop_col1:
            st.button("⏹ Stop", on_click=_set_stop)

        with st.spinner("Streaming answer..."):
            # first, get context & sources via normal RAG
            res = rag_answer(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                use_hybrid=use_hybrid,
                use_mmr=use_mmr,
            )
            if isinstance(res, tuple) and len(res) >= 3:
                _, sources, finals = res
            else:
                sources, finals = [], []

            # build prompt for Ollama chat_stream
            msgs = _prompt_with_ctx(q, finals) if finals else _prompt_no_ctx(q)

            try:
                for delta in chat_stream(msgs):
                    if st.session_state.get("stop_stream"):
                        break
                    st.session_state["stream_text"] += delta
                    out_box.markdown(st.session_state["stream_text"])
            finally:
                st.session_state["streaming"] = False

        st.markdown("### Sources")
        _render_sources(sources, key_prefix="chat_stream_")


def _render_sources(
    sources: List[Dict[str, Any]],
    key_prefix: str = "chat_",
) -> None:
    """
    Render the list of sources plus an 'Open in Explorer' button.

    key_prefix is separated so widget keys do not collide
    between normal and streaming modes.
    """
    if not sources:
        st.info("No relevant sources (likely an LLM-only answer).")
        return

    for i, src in enumerate(sources):
        badge_parts = []
        doc_type = src.get("doc_type")
        if doc_type:
            badge_parts.append(str(doc_type))
        section_title = src.get("section_title")
        if section_title:
            badge_parts.append(str(section_title))
        badge = f"  [{' | '.join(badge_parts)}]" if badge_parts else ""

        st.markdown(
            f"- **{src.get('source', '')}**{badge}  \n"
            f"  *score={src.get('score', 0.0):.3f}*"
        )

        if st.button(
            "🔍 Open in Explorer",
            key=f"{key_prefix}open_explorer_{i}",
            help="Open this source in the Explorer tab with filters pre-set.",
        ):
            raw_file = (
                src.get("file")
                or src.get("source")
                or (src.get("source", "").split(":")[0])
            )
            st.session_state["explorer_source"] = raw_file
            st.session_state["explorer_char_start"] = src.get("char_start")
            st.session_state["explorer_char_end"] = src.get("char_end")
            st.toast(
                "Explorer filters updated for this source. "
                "Switch to the Explorer tab."
            )
