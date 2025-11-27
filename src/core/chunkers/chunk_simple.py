"""Simple paragraph-based chunker for generic documents.

Used for non-academic documents:
- General PDFs, guides, articles
- Fallback when the document profile is not academic / code / table.

Strategy:
- Normalize + split into paragraphs (see split_paragraphs_with_spans)
- Sliding window over paragraphs (see build_chunks_from_paragraphs)
- Build metadata via shared `build_chunk_metadata`
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any

from .chunk_utils import (
    split_paragraphs_with_spans,
    build_chunks_from_paragraphs,
    build_chunk_metadata,
)


def chunk_simple(
    path: Path,
    full_text: str,
    doc_type: str = "generic",
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Paragraph-based chunking for generic documents.

    Args:
        path: Path to the source file (used in metadata["source"]).
        full_text: The full text content (already joined across pages).
        doc_type: Label of the document type (default "generic").

    Returns:
        chunks: List of chunk texts.
        metas: List of metadata dicts (1:1 with chunks).
    """
    full_text = full_text or ""
    paragraphs = split_paragraphs_with_spans(full_text)
    if not paragraphs:
        return [], []

    para_chunks = build_chunks_from_paragraphs(paragraphs)

    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    for idx, ch in enumerate(para_chunks):
        txt = ch["text"]
        if not txt or not txt.strip():
            continue

        chunks.append(txt)

        meta = build_chunk_metadata(
            path=path,
            char_start=ch["start"],
            char_end=ch["end"],
            n_chars=len(txt),
            doc_type=doc_type,
            page=None,
            chunk_in_section=idx,
        )
        metas.append(meta)

    return chunks, metas
