# src/core/chunkers/chunk_simple.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple

from ..loaders import chunk_text_chars  # pakai fungsi lama


def chunk_simple(
    path: Path,
    pages: List[str],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    for page_num, page_text in enumerate(pages, start=1):
        page_chunks = chunk_text_chars(page_text, max_chars, overlap_chars)
        for i, (start, end, text) in enumerate(page_chunks):
            chunks.append(text)
            metas.append(
                {
                    "source": str(path),
                    "page": page_num,
                    "char_start": start,
                    "char_end": end,
                    "n_chars": len(text),
                    "doc_type": "generic",
                    "section_title": None,
                    "section_level": None,
                    "section_index": None,
                    "chunk_in_section": i,
                }
            )

    return chunks, metas
