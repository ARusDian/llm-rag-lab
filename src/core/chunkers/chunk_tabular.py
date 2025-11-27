"""Chunker for tabular or table-like documents (CSV-like text from PDFs or logs).

This chunker is used when the document is classified as "table", such as:
- CSV / TSV files
- Plain-text tables extracted from PDFs
- Blocks of text that look like columns

Strategy:
    1. Join all pages into a single table-like text.
    2. Detect table rows by splitting on newlines.
    3. Group rows into chunks of a reasonable size.
    4. Build metadata using the shared `build_chunk_metadata` helper.

This chunker intentionally avoids semantic chunking because table-like data
does not follow paragraph structure.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any

from .chunk_utils import build_chunk_metadata, join_pages, infer_page_for_span


def _split_rows(full_text: str) -> List[str]:
    """Split the table text into rows, removing empty ones."""
    rows = []
    for line in full_text.splitlines():
        cleaned = line.strip()
        if cleaned:
            rows.append(cleaned)
    return rows


def _group_rows_into_chunks(
    rows: List[str],
    max_chars: int,
) -> List[Dict[str, Any]]:
    """
    Group table rows into chunks.

    We accumulate rows until we exceed `max_chars`, then start a new chunk.
    This is a char-based chunker (not semantic).
    """
    chunks: List[Dict[str, Any]] = []

    cur_rows: List[str] = []
    cur_len = 0
    cur_start_char = 0  # synthetic character offset
    cursor = 0

    for row in rows:
        row_len = len(row) + 1  # include newline

        if cur_rows and cur_len + row_len > max_chars:
            # Emit current chunk
            text = "\n".join(cur_rows)
            chunks.append(
                {
                    "text": text,
                    "start": cur_start_char,
                    "end": cur_start_char + cur_len,
                }
            )

            # Start new chunk
            cur_rows = [row]
            cur_len = row_len
            cur_start_char = cursor
        else:
            if not cur_rows:
                cur_start_char = cursor
            cur_rows.append(row)
            cur_len += row_len

        cursor += row_len

    # Emit last chunk
    if cur_rows:
        text = "\n".join(cur_rows)
        chunks.append(
            {
                "text": text,
                "start": cur_start_char,
                "end": cur_start_char + cur_len,
            }
        )

    return chunks


def chunk_tabular(
    path: Path,
    pages: List[str],
    max_chars: int,
    _overlap_chars: int,  # unused but kept for function signature compatibility
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Chunker for table-like / CSV-like documents.

    Args:
        path:
            Source file path.
        pages:
            List of plain-text pages.
        max_chars:
            Approx maximum characters per chunk.
        _overlap_chars:
            (Unused) Present only for interface consistency with other chunkers.

    Returns:
        chunks: List[str]
        metas:  List[Dict[str, Any]]
    """
    # 1. Join pages & retain page spans for proper metadata mapping
    full_text, page_spans = join_pages(pages)

    # 2. Split into rows
    rows = _split_rows(full_text)
    if not rows:
        return [], []

    # 3. Chunk rows
    row_chunks = _group_rows_into_chunks(rows, max_chars)

    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    for idx, ch in enumerate(row_chunks):
        txt = ch["text"].strip()
        if not txt:
            continue

        start = ch["start"]
        end = ch["end"]

        page = infer_page_for_span(page_spans, start, end)

        chunks.append(txt)

        meta = build_chunk_metadata(
            path=path,
            char_start=start,
            char_end=end,
            n_chars=len(txt),
            doc_type="table",
            page=page,
            section_title=None,
            section_level=None,
            section_index=0,
            chunk_in_section=idx,
            chunk_type="table_block",
        )

        metas.append(meta)

    return chunks, metas
