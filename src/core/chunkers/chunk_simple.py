# src/core/chunkers/chunk_simple.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict

from .chunk_utils import split_paragraphs_with_spans, build_chunks_from_paragraphs


def chunk_simple(
    path: Path,
    full_text: str,
    doc_type: str = "generic",
) -> Tuple[List[str], List[dict]]:
    """
    Chunking generic (buat PDF populer, guidebook, doc random):

    - paragraph-based
    - max ~1200 chars per chunk
    - sedikit overlap
    - meta minimal: doc_type, tanpa section_title
    """
    paras = split_paragraphs_with_spans(full_text)
    if not paras:
        return [], []

    chunk_spans = build_chunks_from_paragraphs(
        paras,
        max_chars=1200,
        min_chars=250,
        overlap_paragraphs=1,
    )

    chunks: List[str] = []
    metas: List[dict] = []

    for idx, ch in enumerate(chunk_spans):
        txt = ch["text"].strip()
        if not txt:
            continue

        chunks.append(txt)
        metas.append(
            {
                "source": str(path),
                "page": None,
                "char_start": ch["start"],
                "char_end": ch["end"],
                "n_chars": len(txt),
                "doc_type": doc_type,
                "section_title": None,
                "section_level": None,
                "chunk_in_section": idx,
                "section_index": 0,
            }
        )

    return chunks, metas
