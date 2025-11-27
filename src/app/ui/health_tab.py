"""System health tab: index, Ollama, GPU, and log diagnostics."""

from __future__ import annotations

from pathlib import Path
import json

import streamlit as st

from src.core.health import ollama_health as ollama_core_health
from src.app.utils.index_utils import index_health
from src.app.utils.health_utils import gpu_health, logs_health


def render_health_tab(store_dir: Path, log_file: Path) -> None:
    """
    Render the Health tab.

    Shows:
      - Index health
      - Ollama API health
      - GPU / CUDA status
      - RAG event log summary
    """
    st.subheader("🩺 System Health")

    col_top1, col_top2 = st.columns(2)
    with col_top1:
        _render_index_health(store_dir)
    with col_top2:
        _render_ollama_health()

    st.markdown("---")

    col_mid1, col_mid2 = st.columns(2)
    with col_mid1:
        _render_gpu_health()
    with col_mid2:
        _render_logs_health(log_file)


def _render_index_health(store_dir: Path) -> None:
    """Render summary of current FAISS index and parameters."""
    st.markdown("### Index health")

    hc = index_health(store_dir)
    st.write(
        f"- chunks: `{hc['chunks']}`  \n"
        f"- dim: `{hc['dim']}`  \n"
        f"- has_index: `{hc['has_index']}`"
    )
    if hc.get("params"):
        with st.expander("faiss_params.json"):
            st.code(
                json.dumps(hc["params"], indent=2, ensure_ascii=False),
                language="json",
            )


def _render_ollama_health() -> None:
    """Render Ollama API and model availability status."""
    st.markdown("### Ollama health")

    info = ollama_core_health()
    if not info.get("ok"):
        st.error(
            f"Ollama not healthy or unreachable at {info.get('base')}  \n"
            f"error: `{info.get('error')}`"
        )
        return

    st.success(f"Ollama OK at {info.get('base')}")
    models = info.get("available") or info.get("models") or []
    if models:
        st.markdown("**Available models:**")
        st.code("\n".join(models))
    else:
        st.info("No models reported by /api/tags.")


def _render_gpu_health() -> None:
    """Render GPU / CUDA status including torch and nvidia-smi info."""
    st.markdown("### GPU / CUDA")

    g_info = gpu_health()
    if not g_info.get("torch_available"):
        st.info("Torch not available (or failed to import).")
    else:
        st.write(
            f"- torch_available: `{g_info['torch_available']}`  \n"
            f"- cuda_available: `{g_info['cuda_available']}`  \n"
            f"- device_count: `{g_info['device_count']}`"
        )
        devices = g_info.get("devices") or []
        for dev in devices:
            st.markdown(
                f"- **cuda:{dev.get('id')} — {dev.get('name')}**  \n"
                f"  total: `{dev.get('memory_total_mb','?')}` MB, "
                f"used: `{dev.get('memory_used_mb','?')}` MB, "
                f"free: `{dev.get('memory_free_mb','?')}` MB"
            )

    nvidia_entries = g_info.get("nvidia_smi") or []
    if nvidia_entries:
        with st.expander("nvidia-smi summary"):
            for dev in nvidia_entries:
                if "raw" in dev:
                    st.text(dev["raw"])
                else:
                    st.markdown(
                        f"- **{dev['name']}** — total: {dev['memory_total_mb']} MB, "
                        f"used: {dev['memory_used_mb']} MB, "
                        f"free: {dev['memory_free_mb']} MB"
                    )
    elif g_info.get("nvidia_smi_error"):
        st.caption(f"nvidia-smi error: {g_info['nvidia_smi_error']}")


def _render_logs_health(log_file: Path) -> None:
    """Render summary of the rag_events.jsonl log file (without exposing full path)."""
    st.markdown("### Logs (rag_events.jsonl)")

    info = logs_health(log_file)

    try:
        display_path = Path(info.get("path") or log_file).name
    except TypeError:
        display_path = log_file.name

    st.write(f"- file: `{display_path}`")
    st.write(f"- exists: `{info['exists']}`")
    if not info["exists"]:
        return

    st.write(f"- size: `{info['size_kb']} KB`")
    st.write(f"- num_lines: `{info['num_lines']}`")

    if info.get("error"):
        st.error(f"Error reading log: {info['error']}")
        return

    if info.get("tail"):
        with st.expander("Tail (last ~20 lines)"):
            st.code("\n".join(info["tail"]))
