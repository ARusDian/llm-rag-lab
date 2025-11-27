"""Caching utilities for chunks, metas, and embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib
import pickle

import numpy as np

from .config import PROC_DIR, MANIFEST_PATH


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def cache_dir_for_hash(digest: str) -> Path:
    """Return cache directory path for a given hash value."""
    return PROC_DIR / "cache" / digest[:2] / digest[2:4] / digest


def write_cache(
    digest: str,
    chunks: List[str],
    metas: List[Dict[str, Any]],
    embeddings: np.ndarray,
) -> None:
    """Write embeddings + chunks + metas to a cache directory."""
    cache_dir = cache_dir_for_hash(digest)
    cache_dir.mkdir(parents=True, exist_ok=True)

    np.save(cache_dir / "emb.npy", embeddings.astype("float32"))
    with (cache_dir / "data.pkl").open("wb") as handle:
        pickle.dump({"chunks": chunks, "metas": metas}, handle)


def read_cache(
    digest: str,
) -> Optional[tuple[np.ndarray, List[str], List[Dict[str, Any]]]]:
    """Read cached embeddings/chunks/metas if all files exist."""
    cache_dir = cache_dir_for_hash(digest)
    emb_path = cache_dir / "emb.npy"
    data_path = cache_dir / "data.pkl"

    if not emb_path.exists() or not data_path.exists():
        return None

    try:
        embeddings = np.load(emb_path).astype("float32")
        with data_path.open("rb") as handle:
            data = pickle.load(handle)
        chunks = data["chunks"]
        metas = data["metas"]
        return embeddings, chunks, metas
    except (OSError, pickle.UnpicklingError, KeyError, ValueError):
        return None


def clear_cache(remove_manifest: bool = False) -> Dict[str, int]:
    """Clear embedding cache and optionally remove manifest.json."""
    cache_root = PROC_DIR / "cache"
    removed_files = 0

    if cache_root.exists():
        for path in cache_root.rglob("*"):
            try:
                if path.is_file():
                    path.unlink()
                    removed_files += 1
            except Exception:  # pylint: disable=broad-exception-caught
                pass

        # Clean up empty dirs, deepest first
        for path in sorted(cache_root.rglob("*"), reverse=True):
            if path.is_dir():
                try:
                    path.rmdir()
                except Exception:  # pylint: disable=broad-exception-caught
                    pass

    if remove_manifest and MANIFEST_PATH.exists():
        try:
            MANIFEST_PATH.unlink()
        except Exception:  # pylint: disable=broad-exception-caught
            pass

    print(
        f"[cache] cleared files={removed_files} removed_manifest={int(remove_manifest)}"
    )
    return {
        "removed_files": removed_files,
        "manifest_removed": int(remove_manifest),
    }
