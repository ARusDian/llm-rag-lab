# src/core/chunking.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import os

from .chunkers.chunk_utils import detect_doc_profile
from .chunkers.chunk_academic import chunk_academic
from .chunkers.chunk_simple import chunk_simple
from .chunkers.chunk_code import chunk_code_or_log
from .chunkers.chunk_tabular import chunk_tabular

CHAR_CHUNK_SIZE = int(os.getenv("CHAR_CHUNK_SIZE", "1600"))
CHAR_CHUNK_OVERLAP = int(os.getenv("CHAR_CHUNK_OVERLAP", "250"))
CHUNK_PROFILE = os.getenv("CHUNK_PROFILE", "auto").lower()


def _page_to_text(page: Any) -> str:
    """
    Normalisasi objek 'page' menjadi string.
    - Kalau sudah string → pakai langsung
    - Kalau tuple/list → ambil elemen string pertama
      (misal (page_num, text) / (text, meta))
    - Kalau tidak ada string sama sekali → str(page)
    """
    if isinstance(page, str):
        return page
    if isinstance(page, (tuple, list)):
        for item in page:
            if isinstance(item, str):
                return item
        return str(page)
    return str(page)


def chunk_pages(
    path: Path,
    pages: List[Any],
    max_chars: Optional[int] = None,
    overlap_chars: Optional[int] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    max_chars = max_chars or CHAR_CHUNK_SIZE
    overlap_chars = overlap_chars or CHAR_CHUNK_OVERLAP

    # ambil sampel teks untuk deteksi profil dokumen
    first_pages_text = [_page_to_text(p) for p in pages[:5]]
    joined = "\n\n".join(first_pages_text)
    sample = joined[:5000]
    profile = detect_doc_profile(sample, path)

    # hard override
    if CHUNK_PROFILE == "char":
        return chunk_simple(path, pages, max_chars, overlap_chars)
    if CHUNK_PROFILE == "semantic":
        return chunk_academic(path, pages, max_chars, overlap_chars)

    # auto mode
    if profile == "academic":
        return chunk_academic(path, pages, max_chars, overlap_chars)
    if profile in {"log", "code"}:
        return chunk_code_or_log(path, pages, max_chars, overlap_chars)
    if profile == "table":
        return chunk_tabular(path, pages, max_chars, overlap_chars)

    return chunk_simple(path, pages, max_chars, overlap_chars)
