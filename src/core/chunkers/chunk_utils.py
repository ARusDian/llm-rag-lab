# src/core/chunkers/chunk_utils.py
"""Utility helpers for text normalization, heading detection, and block-level chunking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any


# ========= Normalization =========
def normalize_text(text: str) -> str:
    """Normalize line endings and strip trailing spaces on each line."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines)


def guess_doc_type_from_text(path: Optional[Path], text: str) -> str:
    """
    Guess whether a document is 'academic' or 'generic' from the first snippet.

    This is intentionally cheap and heuristic-based. It is only used to
    decide which chunker to use at a higher level.
    """
    text = normalize_text(text)
    snippet = text[:4000].lower()

    score = 0

    # Typical academic cues
    if "abstrak" in snippet or "abstract" in snippet:
        score += 2
    if "bab i" in snippet or "bab 1" in snippet or "pendahuluan" in snippet:
        score += 2
    if "daftar pustaka" in snippet or "references" in snippet:
        score += 2
    if "tugas akhir" in snippet or "skripsi" in snippet or "thesis" in snippet:
        score += 3
    if "universitas" in snippet or "faculty of" in snippet:
        score += 1
    if "metode penelitian" in snippet:
        score += 2
    if "landasan teori" in snippet or "tinjauan pustaka" in snippet:
        score += 2

    # More catalog / brochure-like
    if "catalog" in snippet or "brochure" in snippet:
        score -= 1

    # Additional hint from filename
    if path is not None:
        name = path.name.lower()
        if any(
            k in name
            for k in ("skripsi", "tugas akhir", " ta", "ta ", "ta-", "thesis", "tesis")
        ):
            score += 3

    return "academic" if score >= 2 else "generic"


def classify_doc_type(text: str, path: Path) -> str:
    """Thin wrapper used by `chunking.py` for document classification."""
    return guess_doc_type_from_text(path, text)


# ========= Paragraph splitting =======

_para_split_re = re.compile(r"\n\s*\n+")


def split_paragraphs_with_spans(text: str) -> List[Dict[str, Any]]:
    """
    Split text into paragraphs and approximate character spans in the original text.

    Returns a list of dicts, each like:
    {
        "text": paragraph_text,
        "start": start_index_in_full_text,
        "end":   end_index_in_full_text,
    }
    """
    text = normalize_text(text)
    if not text:
        return []

    paragraphs: List[Dict[str, Any]] = []

    pos = 0
    for match in _para_split_re.finditer(text):
        start = pos
        end = match.start()
        para_text = text[start:end]
        paragraphs.append(
            {
                "text": para_text,
                "start": start,
                "end": end,
            }
        )
        pos = match.end()

    # Tail
    if pos < len(text):
        paragraphs.append(
            {
                "text": text[pos:],
                "start": pos,
                "end": len(text),
            }
        )

    return paragraphs


# ========= Heading detection (academic) =========

_heading_bab_re = re.compile(
    r"""
    ^\s*
    (bab)                  # "BAB"
    \s+
    ([ivxlcdm]+|\d{1,3})   # roman or decimal number
    \s+
    (.+?)                  # title
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

_heading_numbered_re = re.compile(
    r"""
    ^\s*
    (\d+(?:\.\d+){0,3})    # section number: 2, 2.1, 2.1.3, 2.1.3.4
    [\.\)]?
    \s+
    (.+?)                  # title
    \s*$
    """,
    re.VERBOSE,
)

_all_caps_re = re.compile(r"^[A-Z0-9\s\-\(\)/]+$")


def _slugify_heading(text: str) -> str:
    """Normalize a heading string for deduplication (TOC vs main body)."""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    # Drop leading numbering and "BAB" markers
    text = re.sub(r"^\d+(?:\.\d+)*[\.\)]\s*", "", text)
    text = re.sub(r"^bab\s+[ivxlcdm\d]+\s+", "", text)
    return text


def detect_headings_academic(paragraphs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect main headings in academic documents (chapters / numbered subsections).

    Returns a list of dicts:
    {
        "para_idx": int,   # paragraph index
        "level":    int,   # 1/2/3/4
        "title":    str,   # heading text
    }

    Notes:
        - "BAB I ..." is treated as level 1.
        - "2.1 Title ..." is level 2/3 depending on depth.
        - ALL CAPS lines (without digits) are heuristically treated as headings.
        - If the same logical heading appears multiple times (TOC vs body),
          the *last* occurrence is used.
    """
    raw_headings: List[Dict[str, Any]] = []

    for i, para in enumerate(paragraphs):
        txt = para["text"].strip()
        if not txt:
            continue

        # "BAB I PENDAHULUAN" / "BAB 2 TINJAUAN PUSTAKA"
        match_bab = _heading_bab_re.match(txt)
        if match_bab:
            title = txt
            raw_headings.append(
                {
                    "para_idx": i,
                    "level": 1,
                    "title": title,
                }
            )
            continue

        # "2.10 Sistem Kamera Stereo"
        match_num = _heading_numbered_re.match(txt)
        if match_num:
            number_str = match_num.group(1)
            title = match_num.group(2).strip()

            depth = number_str.count(".") + 1
            if depth <= 3:
                level = depth + 1  # 2→sub-chapter, 3→sub-sub-chapter
            else:
                level = 4

            raw_headings.append(
                {
                    "para_idx": i,
                    "level": level,
                    "title": title,
                }
            )
            continue

        # ALL CAPS headings, e.g. "TINJAUAN PUSTAKA"
        if 6 < len(txt) < 80 and _all_caps_re.match(txt):
            # skip things that look like codes (contain digits)
            if not re.search(r"\d", txt):
                raw_headings.append(
                    {
                        "para_idx": i,
                        "level": 2,
                        "title": txt.title(),
                    }
                )
                continue

    # Deduplicate by slug; prefer the last occurrence (TOC usually appears earlier)
    unique_by_slug: Dict[str, Dict[str, Any]] = {}
    for heading in raw_headings:
        slug = _slugify_heading(heading["title"])
        if not slug:
            continue
        unique_by_slug[slug] = heading

    final_headings = sorted(unique_by_slug.values(), key=lambda h: h["para_idx"])
    return final_headings


# ========= Helper sliding window over paragraphs =========


def build_chunks_from_paragraphs(  # pylint: disable=too-many-locals
    paragraphs: List[Dict[str, Any]],
    max_chars: int = 1400,
    min_chars: int = 300,
    overlap_paragraphs: int = 1,
) -> List[Dict[str, Any]]:
    """
    Build chunks from a list of paragraphs (with character spans):

    - Concatenate paragraphs until ~max_chars.
    - If a chunk is too small (< min_chars), merge it with subsequent paragraphs.
    - `overlap_paragraphs` controls how many paragraphs to overlap between chunks.
    """
    chunks: List[Dict[str, Any]] = []
    n = len(paragraphs)
    i = 0

    while i < n:
        if not paragraphs[i]["text"].strip():
            i += 1
            continue

        start_idx = i
        cur_texts = [paragraphs[i]["text"]]
        cur_start = paragraphs[i]["start"]
        cur_end = paragraphs[i]["end"]
        cur_len = len(paragraphs[i]["text"])

        i += 1

        # Grow the chunk
        while i < n and cur_len < max_chars:
            text = paragraphs[i]["text"]
            if not text.strip():
                i += 1
                continue

            candidate_len = cur_len + 2 + len(text)  # +2 for "\n\n"
            if candidate_len > max_chars and cur_len >= min_chars:
                break

            cur_texts.append(text)
            cur_end = paragraphs[i]["end"]
            cur_len = candidate_len
            i += 1

        chunk_text = "\n\n".join(cur_texts)

        # If the chunk is still too small, try to merge with following paragraphs.
        if len(chunk_text) < min_chars and i < n:
            j = i
            extra_texts: List[str] = []
            extra_end = cur_end
            extra_len = 0
            while j < n and extra_len < min_chars:
                text = paragraphs[j]["text"]
                if not text.strip():
                    j += 1
                    continue
                extra_texts.append(text)
                extra_end = paragraphs[j]["end"]
                extra_len += len(text) + 2
                j += 1

            if extra_texts:
                chunk_text = chunk_text + "\n\n" + "\n\n".join(extra_texts)
                cur_end = extra_end
                i = j

        chunks.append(
            {
                "text": chunk_text,
                "start": cur_start,
                "end": cur_end,
                "start_para_idx": start_idx,
            }
        )

        # Paragraph overlap for extra context
        i = max(i - overlap_paragraphs, i)

    return chunks


# ========= Table-like block detection (for tabular/spec) =========


def _is_numericish(text: str) -> bool:
    """Heuristic: detect strings that are mostly numeric (numbers / percentages)."""
    text = text.strip()
    if not text:
        return False
    if re.fullmatch(r"[0-9\.,]+", text):
        return True
    if re.fullmatch(r"[0-9\.\,\s%-]+", text):
        return True
    return False


def detect_table_blocks(paragraphs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect groups of paragraphs that are likely tables or specification blocks.

    Returns a list of blocks:
    {
        "kind": "spec" | "literature",
        "para_indices": [i, j, ...],
    }
    """
    blocks: List[List[int]] = []
    current: List[int] = []

    def flush_current() -> None:
        nonlocal current
        if len(current) >= 2:
            blocks.append(current)
        current = []

    for i, para in enumerate(paragraphs):
        txt = para["text"].strip()
        if not txt:
            flush_current()
            continue

        is_short = len(txt) < 160

        if is_short and _is_numericish(txt):
            current.append(i)
        else:
            flush_current()

    flush_current()

    results: List[Dict[str, Any]] = []
    for indices in blocks:
        if not indices:
            continue
        lengths = [len(paragraphs[i]["text"].strip()) for i in indices]
        avg_len = sum(lengths) / max(1, len(lengths))
        long_ratio = sum(1 for length in lengths if length > 220) / max(1, len(lengths))

        if long_ratio > 0.3 or avg_len > 220:
            kind = "literature"
        else:
            kind = "spec"

        results.append(
            {
                "kind": kind,
                "para_indices": indices,
            }
        )

    return results


# ========= DOCX structured loader (python-docx) =========


def load_docx_structured(path: Path) -> List[Dict[str, Any]]:
    """
    Read a DOCX file as structured blocks (paragraph + table) using python-docx.

    Returns a list of blocks in document order:
        - {"type": "paragraph", "text": str, "style": str}
        - {"type": "table", "rows": [[cell_text, ...], ...]}

    Importing python-docx happens inside this function so that the rest of the
    library does not have a hard dependency on it when DOCX support is unused.
    """
    try:
        # Local import to avoid a hard dependency when DOCX support is unused.
        # pylint: disable=import-outside-toplevel
        from docx import Document  # type: ignore[import]
        from docx.text.paragraph import Paragraph  # type: ignore[import]
        from docx.table import Table  # type: ignore[import]
    except Exception:  # pylint: disable=broad-exception-caught
        # If python-docx is not installed, fall back to plain text.
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [{"type": "paragraph", "text": text, "style": "Normal"}]

    doc = Document(str(path))
    blocks: List[Dict[str, Any]] = []

    def iter_block_items(parent):
        """
        Yield paragraphs and tables in document order.

        This is adapted from examples in the python-docx documentation.
        """
        # pylint: disable=import-outside-toplevel
        from docx.oxml.table import CT_Tbl  # type: ignore[import]
        from docx.oxml.text.paragraph import CT_P  # type: ignore[import]
        from docx.document import Document as _Document  # type: ignore[import]
        from docx.table import _Cell  # type: ignore[import]
        from docx.text.paragraph import Paragraph as _Paragraph  # type: ignore[import]

        if isinstance(parent, _Document):
            parent_elm = parent.element.body
        elif isinstance(parent, _Cell):
            # Accessing _tc is the recommended way in python-docx internals.
            parent_elm = parent._tc  # pylint: disable=protected-access
        else:
            parent_elm = parent

        for child in parent_elm.iterchildren():
            if isinstance(child, CT_P):
                yield _Paragraph(child, parent)
            elif isinstance(child, CT_Tbl):
                yield Table(child, parent)

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = (block.text or "").rstrip()
            style_name = getattr(block.style, "name", "") or ""
            blocks.append(
                {
                    "type": "paragraph",
                    "text": text,
                    "style": style_name,
                }
            )
        elif isinstance(block, Table):
            rows: List[List[str]] = []
            for row in block.rows:
                cells: List[str] = []
                for cell in row.cells:
                    cell_text = (cell.text or "").strip()
                    cells.append(cell_text)
                if any(cells):
                    rows.append(cells)

            if rows:
                blocks.append(
                    {
                        "type": "table",
                        "rows": rows,
                    }
                )

    return blocks


# ========= Page-level span helpers =========


def join_pages(pages: List[str]) -> Tuple[str, List[Tuple[int, int, int]]]:
    """Join a list of page texts into a single string and keep per-page spans.

    Args:
        pages:
            List of page texts in order. Each element may be empty but not None.

    Returns:
        full_text:
            Concatenation of all pages separated by two newlines.
        page_spans:
            List of tuples ``(page_number, start, end)`` giving the character
            span of each page *within* ``full_text``. Page numbers are 1-based.
    """
    full_parts: List[str] = []
    page_spans: List[Tuple[int, int, int]] = []

    cursor = 0
    n_pages = len(pages)

    for idx, page_text in enumerate(pages):
        text = page_text or ""
        start = cursor
        full_parts.append(text)
        cursor += len(text)

        # span for this page (without inter-page separators)
        page_spans.append((idx + 1, start, cursor))

        # separator between pages, not attributed to any specific page
        if idx < n_pages - 1:
            full_parts.append("\n\n")
            cursor += 2

    full_text = "".join(full_parts)
    return full_text, page_spans


def infer_page_for_span(
    page_spans: List[Tuple[int, int, int]],
    start: int,
    end: int,
) -> int:
    """Infer the most likely page number for a character span.

    The page with the largest positive overlap with ``[start, end)`` is
    returned. If there is no overlap at all, ``-1`` is returned.
    """
    best_page = -1
    best_overlap = 0

    for page_number, p_start, p_end in page_spans:
        overlap = min(end, p_end) - max(start, p_start)
        if overlap > 0 and overlap > best_overlap:
            best_overlap = overlap
            best_page = page_number

    return best_page


# ========= Metadata builder =========


def build_chunk_metadata(  # pylint: disable=too-many-arguments
    *,
    path: Path,
    char_start: int,
    char_end: int,
    n_chars: int,
    doc_type: str,
    page: Optional[int] = None,
    section_title: Optional[str] = None,
    section_level: Optional[int] = None,
    section_index: Optional[int] = None,
    chunk_in_section: Optional[int] = None,
    is_front_matter: Optional[bool] = None,
    chunk_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a standard metadata dict for a text chunk.

    This is used by various chunkers (simple/academic/etc.) so that the
    metadata shape is consistent. Fields that are not relevant can be left
    as None; they are still included in the dict.
    """
    meta: Dict[str, Any] = {
        "source": str(path),
        "page": page,
        "char_start": char_start,
        "char_end": char_end,
        "n_chars": n_chars,
        "doc_type": doc_type,
        "section_title": section_title,
        "section_level": section_level,
        "section_index": section_index if section_index is not None else 0,
        "chunk_in_section": chunk_in_section if chunk_in_section is not None else 0,
    }

    if is_front_matter is not None:
        meta["is_front_matter"] = is_front_matter
    if chunk_type is not None:
        meta["chunk_type"] = chunk_type

    return meta
