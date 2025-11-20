# src/app/ui/health_tab.py
from __future__ import annotations

from pathlib import Path
import json

import streamlit as st

from core.health import ollama_health as ollama_core_health
from utils.index_utils import index_health
from utils.health_utils import gpu_health, logs_health


def render_health_tab(store_dir: Path, log_file: Path) -> None:
    """
    Tab Health: cek status index, Ollama, GPU, dan log.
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
    st.markdown("### GPU / CUDA")

    g = gpu_health()
    if not g.get("torch_available"):
        st.info("Torch not available (or failed to import).")
    else:
        st.write(
            f"- torch_available: `{g['torch_available']}`  \n"
            f"- cuda_available: `{g['cuda_available']}`  \n"
            f"- device_count: `{g['device_count']}`"
        )
        devs = g.get("devices") or []
        for d in devs:
            st.markdown(
                f"- **cuda:{d.get('id')} — {d.get('name')}**  \n"
                f"  total: `{d.get('memory_total_mb','?')}` MB, "
                f"used: `{d.get('memory_used_mb','?')}` MB, "
                f"free: `{d.get('memory_free_mb','?')}` MB"
            )

    if g.get("nvidia_smi"):
        with st.expander("nvidia-smi summary"):
            for dev in g["nvidia_smi"]:
                if "raw" in dev:
                    st.text(dev["raw"])
                else:
                    st.markdown(
                        f"- **{dev['name']}** — total: {dev['memory_total_mb']} MB, "
                        f"used: {dev['memory_used_mb']} MB, free: {dev['memory_free_mb']} MB"
                    )
    elif g.get("nvidia_smi_error"):
        st.caption(f"nvidia-smi error: {g['nvidia_smi_error']}")


def _render_logs_health(log_file: Path) -> None:
    st.markdown("### Logs (rag_events.jsonl)")

    h = logs_health(log_file)
    st.write(f"- path: `{h['path']}`")
    st.write(f"- exists: `{h['exists']}`")
    if not h["exists"]:
        return
    st.write(f"- size: `{h['size_kb']} KB`")
    st.write(f"- num_lines: `{h['num_lines']}`")

    if h.get("error"):
        st.error(f"Error reading log: {h['error']}")
        return

    if h.get("tail"):
        with st.expander("Tail (last ~20 lines)"):
            st.code("\n".join(h["tail"]))
