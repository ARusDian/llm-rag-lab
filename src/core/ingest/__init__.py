"""Public entrypoints for the ingestion subsystem."""

from __future__ import annotations

from src.core.ingest.config import (
    DATA_DIR,
    STORE_DIR,
    PROC_DIR,
    MANIFEST_PATH,
    load_manifest,
    save_manifest,
    rel_path,
)
from src.core.ingest.pipeline import build_index
from src.core.ingest.cache import clear_cache

__all__ = [
    "DATA_DIR",
    "STORE_DIR",
    "PROC_DIR",
    "MANIFEST_PATH",
    "load_manifest",
    "save_manifest",
    "rel_path",
    "build_index",
    "clear_cache",
]
