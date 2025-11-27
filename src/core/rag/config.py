"""Shared configuration and logging utilities for the RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
from typing import Any, Dict
import json
import os

from dotenv import load_dotenv

load_dotenv()

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))
DATA_DIR = Path(os.getenv("DATA_DIR") or (BASE_DIR / "data"))

LOG_DIR = Path(os.getenv("LOG_DIR") or (BASE_DIR / "logs"))
LOG_FILE = LOG_DIR / "rag_events.jsonl"

# Retrieval / embedding config
TOP_K = int(os.getenv("TOP_K", "6"))
TOP_K_RERANKED = int(os.getenv("TOP_K_RERANKED", "3"))

EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

ALPHA_HYBRID = float(os.getenv("ALPHA_HYBRID", "0.7"))
CAND_EXPAND = int(os.getenv("CAND_EXPAND", "50"))

# Embedding performance
EMBED_DEVICE_STR = os.getenv("EMBED_DEVICE", "auto").lower()  # auto|cuda|cpu
EMBED_DTYPE_STR = os.getenv("EMBED_DTYPE", "fp16").lower()  # fp16|fp32
EMBED_BATCH_BASE = int(os.getenv("EMBED_BATCH_BASE", os.getenv("EMBED_BATCH", "128")))
TORCH_NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", "8"))

# FAISS query perf
FAISS_USE_GPU_QUERY = os.getenv("FAISS_USE_GPU_QUERY", "1") == "1"
FAISS_DEVICE = int(os.getenv("FAISS_DEVICE", "0"))
HNSW_EFSEARCH = int(os.getenv("HNSW_EFSEARCH", "64"))


def log_event(payload: Dict[str, Any]) -> None:
    """Append one JSON line for offline analysis. Never crash the app."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        data = dict(payload)
        if "ts" not in data:
            data["ts"] = datetime.utcnow().isoformat() + "Z"
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    except Exception:  # pylint: disable=broad-exception-caught
        # best effort only
        pass


def rel_path(path: Path) -> str:
    """Return path relative to DATA_DIR when possible, otherwise str(path)."""
    try:
        return str(path.relative_to(DATA_DIR))
    except ValueError:
        return str(path)
