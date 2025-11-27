"""Streamlit entrypoint for the RAG Lab application."""

from __future__ import annotations

import sys
import os
from pathlib import Path

# --------------------------------------------------------------------
# Make sure the project root (parent of "src") is on sys.path
# This makes imports like `from src.app.utils...` work even when
# running `streamlit run src/app/app.py` from the project root
# or from inside `src/app`.
# --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.app.utils.index_utils import index_health  # noqa: E402
from src.app.ui.docs import render_docs_tab  # noqa: E402
from src.app.ui.chat import render_chat_tab  # noqa: E402
from src.app.ui.inspect_tab import render_inspect_tab  # noqa: E402
from src.app.ui.performance import render_performance_tab  # noqa: E402
from src.app.ui.health_tab import render_health_tab  # noqa: E402
from src.app.ui.explorer import render_explorer_tab  # noqa: E402
from src.app.ui.model_playground import render_model_tab  # noqa: E402

BASE_DIR = PROJECT_ROOT
DATA_DIR = Path(os.getenv("DATA_DIR") or (BASE_DIR / "data" / "raw"))
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))
LOG_DIR = Path(os.getenv("LOG_DIR") or (BASE_DIR / "logs"))
LOG_FILE = LOG_DIR / "rag_events.jsonl"

DATA_DIR.mkdir(parents=True, exist_ok=True)
STORE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="RAG Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🤖 Local Knowledge Chat (RAG)")

# --------------------------------------------------------------------
# Sidebar: retrieval settings
# --------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Retrieval Settings")
    top_k = st.slider("Top-K contexts", 1, 30, 8)
    use_reranker = st.checkbox("Reranker (Cross-Encoder)", True)
    use_hybrid = st.checkbox("Hybrid (Dense + BM25)", True)
    use_mmr = st.checkbox("MMR diversification", True)
    st.markdown("---")

    hc_sidebar = index_health(STORE_DIR)
    st.caption(
        f"{'🟢' if hc_sidebar['has_index'] else '🟡'} "
        f"Index: chunks={hc_sidebar['chunks']} • "
        f"dim={hc_sidebar['dim']} • ready={hc_sidebar['has_index']}"
    )

# --------------------------------------------------------------------
# Header styling
# --------------------------------------------------------------------
st.markdown(
    """
    <style>
    .rag-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0rem;
    }
    .rag-subtitle {
        font-size: 0.9rem;
        color: #808080;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="rag-title">RAG Lab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="rag-subtitle">Interactive RAG playground for documents, '
    "retrieval, and LLM debugging.</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------
tab_chat, tab_docs, tab_inspect, tab_perf, tab_health, tab_explore, tab_model = st.tabs(
    [
        "💬 Chat",
        "📄 Documents",
        "🔍 Inspect",
        "⚡ Performance",
        "🩺 Health",
        "📑 Explorer",
        "🧠 Model Playground",
    ]
)

with tab_docs:
    render_docs_tab(DATA_DIR, STORE_DIR)

with tab_chat:
    render_chat_tab(
        STORE_DIR,
        top_k=top_k,
        use_reranker=use_reranker,
        use_hybrid=use_hybrid,
        use_mmr=use_mmr,
    )

with tab_inspect:
    render_inspect_tab(STORE_DIR)

with tab_perf:
    render_performance_tab(LOG_FILE)

with tab_health:
    render_health_tab(STORE_DIR, LOG_FILE)

with tab_explore:
    render_explorer_tab(STORE_DIR, DATA_DIR)

with tab_model:
    render_model_tab()
