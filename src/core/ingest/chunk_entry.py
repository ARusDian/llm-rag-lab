"""Entry-point chunking per file (DOCX / PDF / text)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple

from .config import rel_path
from .extract import extract_text_pages
from ..chunkers.chunk_utils import classify_doc_type, load_docx_structured
from ..chunkers.chunk_academic import chunk_academic, chunk_academic_docx
from ..chunkers.chunk_simple import chunk_simple


def _assign_pages_to_metas(
    metas: List[Dict[str, Any]],
    page_spans: List[Dict[str, int]],
) -> List[Dict[str, Any]]:
    """Map char_start/char_end to page number based on page_spans."""
    if not metas or not page_spans:
        return metas

    for meta in metas:
        start = meta.get("char_start")
        end = meta.get("char_end")
        if start is None or end is None:
            continue

        best_page = None
        best_overlap = 0

        for ps in page_spans:
            os_ = max(start, ps["start"])
            oe_ = min(end, ps["end"])
            overlap = oe_ - os_
            if overlap > best_overlap:
                best_overlap = overlap
                best_page = ps["page"]

        if best_page is not None:
            meta["page"] = best_page

    return metas


def chunk_file(path: Path) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Chunk a single file into (chunks, metas).

    - DOCX: uses python-docx structured blocks + chunk_academic_docx (if academic)
    - Others: extract per page, join, classify doc_type, then use academic or simple.
    """
    # pylint: disable=too-many-locals,too-many-branches

    ext = path.suffix.lower()

    # ---------- DOCX: structured loader ----------
    if ext == ".docx":
        try:
            blocks = load_docx_structured(path)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(
                f"[chunk_debug] failed load_docx_structured for {rel_path(path)}: {exc}"
            )
            return [], []

        if not blocks:
            return [], []

        para_text = "\n\n".join(
            block["text"]
            for block in blocks
            if block.get("type") == "paragraph" and block.get("text")
        )

        doc_type = classify_doc_type(para_text, path)
        print(f"[chunk_debug] {rel_path(path)} (DOCX) -> doc_type={doc_type}")

        if doc_type == "academic":
            chunks, metas = chunk_academic_docx(path, blocks, doc_type=doc_type)
        else:
            chunks, metas = chunk_simple(path, para_text, doc_type=doc_type)

        if len(chunks) != len(metas):
            print(
                f"[chunk_debug] length mismatch for {rel_path(path)} (DOCX): "
                f"chunks={len(chunks)} metas={len(metas)}"
            )

        print(f"[chunk_debug] {rel_path(path)} (DOCX) -> n_chunks={len(chunks)}")
        return chunks, metas

    # ---------- Non-DOCX: PDF, TXT, etc. ----------
    pages = extract_text_pages(path)
    if not pages:
        return [], []

    full_text_parts: List[str] = []
    page_spans: List[Dict[str, int]] = []
    cursor = 0

    for page_num, text in pages:
        if not text:
            continue
        text_str = text or ""
        start = cursor
        full_text_parts.append(text_str)
        end = start + len(text_str)
        page_spans.append(
            {
                "page": page_num if page_num is not None else 1,
                "start": start,
                "end": end,
            }
        )
        # simulate "\n\n" between pages
        cursor = end + 2

    if not full_text_parts:
        return [], []

    full_text = "\n\n".join(full_text_parts)
    doc_type = classify_doc_type(full_text, path)

    if doc_type == "academic":
        chunks, metas = chunk_academic(path, full_text, doc_type=doc_type)
    else:
        chunks, metas = chunk_simple(path, full_text, doc_type=doc_type)

    metas = _assign_pages_to_metas(metas, page_spans)

    if len(chunks) != len(metas):
        print(
            f"[chunk_debug] length mismatch for {rel_path(path)}: "
            f"chunks={len(chunks)} metas={len(metas)}"
        )

    print(
        f"[chunk_debug] {rel_path(path)} -> n_chunks={len(chunks)} doc_type={doc_type}"
    )
    return chunks, metas
