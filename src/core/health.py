"""Health checks for Ollama and the local vectorstore (FAISS + meta.pkl)."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()


def ollama_health() -> dict:
    """
    Check whether the Ollama server is reachable and list available models.

    Returns:
        A dictionary with:
          - ok: bool
          - base: Ollama base URL
          - model: default model name
          - available: list of model names
          - error: error message when unreachable
    """
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    info = {"ok": False, "base": base, "model": model, "available": []}

    try:
        response = requests.get(f"{base}/api/tags", timeout=5)
        response.raise_for_status()
        tags = (response.json() or {}).get("models", []) or []
        info["available"] = [t.get("name") for t in tags if t.get("name")]
        info["ok"] = True
    except (requests.RequestException, ValueError) as exc:
        # requests errors OR JSON decode errors
        info["error"] = str(exc)

    return info


def index_health(store_dir: Path) -> dict:
    """
    Check the existence and basic metadata of FAISS and meta.pkl.

    Returns:
        dict with:
          - meta_exists: whether meta.pkl exists
          - index_exists: whether faiss.index exists
          - chunks: number of chunks in meta.pkl (0 if missing)
          - dim: embedding dimension (0 unless read or implemented)
          - error: optional error string
    """
    meta_path = store_dir / "meta.pkl"
    faiss_path = store_dir / "faiss.index"

    out = {
        "meta_exists": meta_path.exists(),
        "index_exists": faiss_path.exists(),
        "chunks": 0,
        "dim": 0,
    }

    try:
        if meta_path.exists():
            with meta_path.open("rb") as handle:
                meta = pickle.load(handle)
            chunks = meta.get("chunks", []) or []
            out["chunks"] = len(chunks)

        if faiss_path.exists():
            # dim could be extracted from FAISS, but left as 0 for now
            out["dim"] = 0
    except (OSError, pickle.UnpicklingError, AttributeError, ValueError) as exc:
        out["error"] = str(exc)

    return out
