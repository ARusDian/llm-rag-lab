# src/app/ui/chat.py
from __future__ import annotations

from pathlib import Path
import streamlit as st

from core.rag_chain import answer as rag_answer
from core.rag_chain import _prompt_with_ctx, _prompt_no_ctx
from core.llm.ollama import chat_stream


def render_chat_tab(
    store_dir: Path,
    *,
    top_k: int,
    use_reranker: bool,
    use_hybrid: bool,
    use_mmr: bool,
) -> None:
    """
    Render isi tab Chat.
    Dipanggil dari app.py di dalam `with tab_chat: ...`.
    """
    st.subheader("Chat")

    # --- state untuk streaming ---
    if "stop_stream" not in st.session_state:
        st.session_state["stop_stream"] = False
    if "streaming" not in st.session_state:
        st.session_state["streaming"] = False
    if "stream_text" not in st.session_state:
        st.session_state["stream_text"] = ""

    def _set_stop():
        st.session_state["stop_stream"] = True

    # --- input & tombol ---
    q = st.text_input(
        "Ask something about your documents:",
        "What is the main summary of the documents?",
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        ask_click = st.button("Ask", type="primary")
    with c2:
        ask_stream = st.button("Ask (streaming)")

    # --- warning kalau index belum ada ---
    meta_file = store_dir / "meta.pkl"
    if (ask_click or ask_stream) and (not meta_file.exists()):
        st.info(
            "No `meta.pkl` found. Go to **Documents** → **Rebuild Index** after uploading documents. "
            "Without an index, LLM-only mode can still answer but without grounded sources."
        )

    # ===================== MODE NON-STREAM =====================
    if ask_click:
        with st.spinner("Generating answer..."):
            res = rag_answer(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                use_hybrid=use_hybrid,
                use_mmr=use_mmr,
            )
            # normalisasi hasil (answer mengembalikan beberapa varian tuple)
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

    # ===================== MODE STREAM =====================
    if ask_stream:
        # trigger streaming di rerender berikutnya
        st.session_state["stop_stream"] = False
        st.session_state["streaming"] = True
        st.session_state["stream_text"] = ""

    if st.session_state.get("streaming"):
        out_box = st.empty()
        stop_col1, _ = st.columns([1, 4])
        with stop_col1:
            st.button("⏹ Stop", on_click=_set_stop)

        with st.spinner("Streaming answer..."):
            # ambil dulu context & sources via RAG biasa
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

            # build prompt untuk Ollama chat_stream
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


def _render_sources(sources, key_prefix: str = "chat_") -> None:
    """
    Render daftar sumber + tombol 'Open in Explorer'.
    key_prefix dibedakan supaya widget key tidak tabrakan
    antara mode normal vs streaming.
    """
    if not sources:
        st.info("No relevant sources (likely LLM-only answer).")
        return

    for i, s in enumerate(sources):
        badge_parts = []
        dt = s.get("doc_type")
        if dt:
            badge_parts.append(str(dt))
        stitle = s.get("section_title")
        if stitle:
            badge_parts.append(str(stitle))
        badge = f"  [{' | '.join(badge_parts)}]" if badge_parts else ""

        st.markdown(
            f"- **{s.get('source','')}**{badge}  \n"
            f"  *score={s.get('score',0.0):.3f}*"
        )

        if st.button(
            "🔍 Open in Explorer",
            key=f"{key_prefix}open_explorer_{i}",
            help="Open this source in the Explorer tab with filters pre-set.",
        ):
            raw_file = (
                s.get("file")
                or s.get("source")
                or (s.get("source", "").split(":")[0])
            )
            st.session_state["explorer_source"] = raw_file
            st.session_state["explorer_char_start"] = s.get("char_start")
            st.session_state["explorer_char_end"] = s.get("char_end")
            st.toast(
                "Explorer filters updated for this source. Switch to the Explorer tab."
            )
