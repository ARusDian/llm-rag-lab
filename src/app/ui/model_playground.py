# src/app/ui/model_playground.py
from __future__ import annotations

import streamlit as st
from core.llm.ollama import chat, chat_stream


def render_model_tab() -> None:
    """
    Tab '🧠 Model Playground (LLM-only)'
    Untuk main-main langsung dengan LLM tanpa RAG context.
    """
    st.subheader("🧠 Model Playground (LLM-only)")

    sys_prompt = st.text_area(
        "System prompt",
        value="You are a helpful AI assistant.",
        height=120,
    )
    user_prompt = st.text_area(
        "User message",
        value="Explain large language models in simple words.",
        height=180,
    )

    colM1, colM2, colM3 = st.columns(3)
    with colM1:
        temp = st.slider("temperature", 0.0, 2.0, 0.7, step=0.05)
    with colM2:
        max_tokens = st.slider("max_tokens", 64, 4096, 768, step=16)
    with colM3:
        streaming = st.checkbox("Streaming mode", True)

    run_btn = st.button("Run model", type="primary")

    if run_btn and user_prompt.strip():
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # non-stream
        if not streaming:
            with st.spinner("Running..."):
                out = chat(msgs, temperature=temp, max_tokens=max_tokens)
            st.markdown("### Output")
            st.write(out)
        else:
            # stream
            if "play_text" not in st.session_state:
                st.session_state["play_text"] = ""

            st.session_state["play_text"] = ""
            box = st.empty()
            stop = st.button("Stop")

            with st.spinner("Streaming..."):
                for delta in chat_stream(
                    msgs,
                    temperature=temp,
                    max_tokens=max_tokens,
                ):
                    if stop:
                        break
                    st.session_state["play_text"] += delta
                    box.markdown(st.session_state["play_text"])
