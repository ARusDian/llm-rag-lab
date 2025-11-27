"""Model Playground tab for direct LLM interaction without RAG context."""

from __future__ import annotations

import streamlit as st
from src.core.llm.ollama import chat, chat_stream


def render_model_tab() -> None:
    """
    Render the '🧠 Model Playground (LLM-only)' tab.

    This tab allows users to interact with the underlying LLM directly,
    without using any RAG context or document retrieval.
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

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        temperature = st.slider(
            "temperature",
            0.0,
            2.0,
            0.7,
            step=0.05,
        )
    with col_m2:
        max_tokens = st.slider(
            "max_tokens",
            64,
            4096,
            768,
            step=16,
        )
    with col_m3:
        streaming = st.checkbox("Streaming mode", True)

    run_btn = st.button("Run model", type="primary")

    if run_btn and user_prompt.strip():
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # --- Non-streaming mode ---
        if not streaming:
            with st.spinner("Running..."):
                output = chat(
                    msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            st.markdown("### Output")
            st.write(output)

        # --- Streaming mode ---
        else:
            if "play_text" not in st.session_state:
                st.session_state["play_text"] = ""

            st.session_state["play_text"] = ""
            box = st.empty()
            stop_btn = st.button("Stop")

            with st.spinner("Streaming..."):
                for delta in chat_stream(
                    msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    if stop_btn:
                        break
                    st.session_state["play_text"] += delta
                    box.markdown(st.session_state["play_text"])
