"""Global configuration and manifest helpers for the ingestion pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import os
import json

from dotenv import load_dotenv

load_dotenv()

# ===================== Paths =====================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR") or (BASE_DIR / "data" / "raw"))
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))
PROC_DIR = Path(os.getenv("PROC_DIR") or (BASE_DIR / "data" / "processed"))

STORE_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = PROC_DIR / "manifest.json"

# ===================== Embedding / chunk config =====================

EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH_BASE = int(os.getenv("EMBED_BATCH_BASE", "128"))
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "auto")  # auto|cuda|cpu
EMBED_DTYPE = os.getenv("EMBED_DTYPE", "fp16")  # fp16|fp32

CHAR_CHUNK_SIZE = int(os.getenv("CHAR_CHUNK_SIZE", "4000"))
CHAR_CHUNK_OVERLAP = int(os.getenv("CHAR_CHUNK_OVERLAP", "600"))

PDF_MIN_TEXT_CHARS = int(os.getenv("PDF_MIN_TEXT_CHARS", "500"))
PAGE_MIN_TEXT_CHARS = int(os.getenv("PAGE_MIN_TEXT_CHARS", "120"))
OCR_LANG = os.getenv("OCR_LANG", "eng+ind")
OCR_DPI = int(os.getenv("OCR_DPI", "300"))

# ---- MinHash dedup params ----
MINHASH_PERM = int(os.getenv("MINHASH_PERM", "64"))
MINHASH_BANDS = int(os.getenv("MINHASH_BANDS", "8"))
MINHASH_THRESHOLD = float(os.getenv("MINHASH_THRESH", "0.82"))
SHINGLE_N = int(os.getenv("MINHASH_SHINGLE_N", "5"))

# ---- Gates ----
FAISS_PQ_MIN_CHUNKS_DEFAULT = int(os.getenv("FAISS_PQ_MIN_CHUNKS", "8000"))
FAISS_IVF_MIN_CHUNKS_DEFAULT = int(os.getenv("FAISS_IVF_MIN_CHUNKS", "1000"))


def load_manifest() -> Dict[str, Any]:
    """Load manifest.json or return a default empty manifest."""
    if MANIFEST_PATH.exists():
        try:
            text = MANIFEST_PATH.read_text(encoding="utf-8")
            return json.loads(text)
        except (OSError, json.JSONDecodeError):
            return {"files": {}}
    return {"files": {}}


def save_manifest(manifest: Dict[str, Any]) -> None:
    """Persist manifest.json atomically."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def rel_path(path: Path) -> str:
    """Return path relative to DATA_DIR when possible, otherwise str(path)."""
    try:
        return str(path.relative_to(DATA_DIR))
    except ValueError:
        return str(path)
