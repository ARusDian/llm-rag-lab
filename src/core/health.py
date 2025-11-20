# src/core/health.py
import os, requests, pickle
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def ollama_health():
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    info = {"ok": False, "base": base, "model": model, "available": []}
    try:
        r = requests.get(f"{base}/api/tags", timeout=5)
        r.raise_for_status()
        tags = (r.json() or {}).get("models", []) or []
        info["available"] = [t.get("name") for t in tags if t.get("name")]
        info["ok"] = True
    except Exception as e:
        info["error"] = str(e)
    return info


def index_health(store_dir: Path):
    meta_p = store_dir / "meta.pkl"
    idx_p = store_dir / "faiss.index"
    out = {
        "meta_exists": meta_p.exists(),
        "index_exists": idx_p.exists(),
        "chunks": 0,
        "dim": 0,
    }
    try:
        if meta_p.exists():
            store = pickle.load(open(meta_p, "rb"))
            chunks = store.get("chunks", [])
            out["chunks"] = len(chunks)
        if idx_p.exists():
            out["dim"] = 0  # opsional: baca dari FAISS kalau mau
    except Exception as e:
        out["error"] = str(e)
    return out
