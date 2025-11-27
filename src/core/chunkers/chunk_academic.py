"""Academic chunker for theses, dissertations, and research papers.

This module provides two main entry points:

- ``chunk_academic``: chunk plain text (e.g. PDF text) using academic
  structure (chapters, numbered headings, tables).
- ``chunk_academic_docx``: chunk structured DOCX blocks produced by
  ``load_docx_structured`` in ``chunk_utils``.

Both functions produce:

- a list of chunk texts
- a list of metadata dicts built via ``build_chunk_metadata``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import re

from .chunk_utils import (
    split_paragraphs_with_spans,
    detect_headings_academic,
    build_chunks_from_paragraphs,
    detect_table_blocks,
    build_chunk_metadata,
)

# ---------------------------------------------------------------------------
# Plain-text academic chunking (PDF / TXT)
# ---------------------------------------------------------------------------


def _find_main_body_start_para(
    paragraphs: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> int:
    """Heuristic for the start of the main body (chapters / introduction).

    All paragraphs before this index are considered front matter.
    """
    if not paragraphs:
        return 0

    # Prefer an explicit level-1 heading if we have one
    for h in headings:
        if h.get("level") == 1 and h.get("para_idx") is not None:
            return int(h["para_idx"])

    # Otherwise, look for an "abstract" paragraph
    for idx, p in enumerate(paragraphs):
        txt = (p.get("text") or "").lower()
        if "abstrak" in txt or "abstract" in txt:
            # Start from the paragraph after the abstract, if any.
            return min(idx + 1, len(paragraphs) - 1)

    # Fallback: start from the very beginning
    return 0


def _group_paragraphs_by_section(
    paragraphs: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group paragraphs into sections based on detected academic headings.

    Returns a list of section dicts:

        {
            "title": Optional[str],
            "level": Optional[int],
            "para_indices": List[int],
            "is_front_matter": bool,
        }
    """
    if not paragraphs:
        return []

    sections: List[Dict[str, Any]] = []

    # 1) Determine where the main body starts, so we can mark front matter.
    main_body_start = _find_main_body_start_para(paragraphs, headings)

    # Front matter = paragraphs before main_body_start
    if main_body_start > 0:
        sections.append(
            {
                "title": "FRONT_MATTER",
                "level": 0,
                "para_indices": list(range(main_body_start)),
                "is_front_matter": True,
            }
        )

    # 2) Sections in the main body based on headings
    body_headings = [h for h in headings if h["para_idx"] >= main_body_start]
    if not body_headings:
        sections.append(
            {
                "title": None,
                "level": None,
                "para_indices": list(range(main_body_start, len(paragraphs))),
                "is_front_matter": False,
            }
        )
        return sections

    # Add a sentinel to make ranges easier
    extended = body_headings + [
        {
            "para_idx": len(paragraphs),
            "level": None,
            "title": None,
        }
    ]

    for i, h in enumerate(body_headings):
        start = h["para_idx"]
        end = extended[i + 1]["para_idx"]
        para_indices = list(range(start, end))

        sections.append(
            {
                "title": h.get("title"),
                "level": h.get("level"),
                "para_indices": para_indices,
                "is_front_matter": False,
            }
        )

    return sections


def _build_section_chunks_plain(
    path: Path,
    doc_type: str,
    paras: List[Dict[str, Any]],
    sec: Dict[str, Any],
    sec_idx: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Build chunks and metadata for a single section in plain-text mode."""
    para_indices = sec.get("para_indices") or []
    if not para_indices:
        return [], []

    section_paras = [paras[i] for i in para_indices]

    # 1) Detect table-like blocks in this section
    table_blocks = detect_table_blocks(section_paras)
    table_para_local_idxs = {idx for blk in table_blocks for idx in blk["para_indices"]}

    # 2) Narrative paragraphs (non-table)
    narrative_paras: List[Dict[str, Any]] = []
    for local_idx, p in enumerate(section_paras):
        if local_idx in table_para_local_idxs:
            continue
        narrative_paras.append(p)

    section_chunks: List[Dict[str, Any]] = []

    # 3) Chunk narrative paragraphs
    if narrative_paras:
        para_chunks = build_chunks_from_paragraphs(
            narrative_paras,
            max_chars=1500,
            min_chars=350,
            overlap_paragraphs=1,
        )
        for ch in para_chunks:
            txt = (ch["text"] or "").strip()
            if not txt:
                continue
            section_chunks.append(
                {
                    "text": txt,
                    "start": ch["start"],
                    "end": ch["end"],
                    "chunk_type": "narrative",
                }
            )

    # 4) Add chunks for table-like blocks
    for blk in table_blocks:
        kind = blk.get("kind") or "spec"
        local_indices = blk.get("para_indices") or []
        if not local_indices:
            continue

        p0 = section_paras[local_indices[0]]
        p1 = section_paras[local_indices[-1]]
        block_start = p0["start"]
        block_end = p1["end"]

        if kind == "spec":
            # One chunk for the entire specification block
            text_lines: List[str] = []
            for idx in local_indices:
                t = (section_paras[idx]["text"] or "").strip()
                if t:
                    text_lines.append(t)
            if not text_lines:
                continue

            section_chunks.append(
                {
                    "text": "\n".join(text_lines),
                    "start": block_start,
                    "end": block_end,
                    "chunk_type": "table_spec",
                }
            )
        else:
            # Literature-style: one paragraph per row-like entry
            for idx in local_indices:
                p = section_paras[idx]
                txt = (p["text"] or "").strip()
                if not txt:
                    continue
                section_chunks.append(
                    {
                        "text": txt,
                        "start": p["start"],
                        "end": p["end"],
                        "chunk_type": f"table_{kind}_row",
                    }
                )

    # 5) Sort by position and convert to (text, meta)
    section_chunks.sort(key=lambda c: c["start"])

    out_chunks: List[str] = []
    out_metas: List[Dict[str, Any]] = []

    for local_idx, ch in enumerate(section_chunks):
        txt = ch["text"].strip()
        if not txt:
            continue

        out_chunks.append(txt)
        meta = build_chunk_metadata(
            path=path,
            char_start=ch["start"],
            char_end=ch["end"],
            n_chars=len(txt),
            doc_type=doc_type,
            page=None,
            section_title=sec.get("title"),
            section_level=sec.get("level"),
            section_index=sec_idx,
            chunk_in_section=local_idx,
            is_front_matter=bool(sec.get("is_front_matter")),
            chunk_type=ch.get("chunk_type", "narrative"),
        )
        out_metas.append(meta)

    return out_chunks, out_metas


def chunk_academic(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    path: Path,
    full_text: str,
    doc_type: str = "academic",
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk academic documents (plain text mode: PDFs, TXT, etc.)."""
    paragraphs = split_paragraphs_with_spans(full_text)
    if not paragraphs:
        return [], []

    headings = detect_headings_academic(paragraphs)
    sections = _group_paragraphs_by_section(paragraphs, headings)

    all_chunks: List[str] = []
    all_metas: List[Dict[str, Any]] = []

    for sec_idx, sec in enumerate(sections):
        sec_chunks, sec_metas = _build_section_chunks_plain(
            path=path,
            doc_type=doc_type,
            paras=paragraphs,
            sec=sec,
            sec_idx=sec_idx,
        )
        all_chunks.extend(sec_chunks)
        all_metas.extend(sec_metas)

    if not all_chunks:
        return [], []

    # Post-process: merge caption + pseudocode chunks where it makes sense.
    all_chunks, all_metas = _merge_caption_pseudocode_chunks(all_chunks, all_metas)
    return all_chunks, all_metas


# ---------------------------------------------------------------------------
# DOCX academic chunking (structured blocks)
# ---------------------------------------------------------------------------

FIG_ID_RE = re.compile(r"\b(gambar|figure|fig|gbr)\s+(\d+(?:\.\d+)*)", re.I)
TABLE_ID_RE = re.compile(r"\b(tabel|table|tbl)\s+(\d+(?:\.\d+)*)", re.I)


def _is_figure_like_paragraph(text: str) -> bool:
    """Return True if the paragraph text looks like a figure caption."""
    t = text.strip().lower()
    if not t:
        return False
    if FIG_ID_RE.search(t):
        return True
    if t.startswith(("gambar", "figure", "fig", "gbr")):
        return True
    return False


def _assign_block_offsets_docx(blocks: List[Dict[str, Any]]) -> None:
    """Assign synthetic char offsets (start, end) to DOCX blocks.

    This lets us reason about approximate positions within the document for
    page inference and chunk metadata.
    """
    cursor = 0
    for b in blocks:
        if b.get("type") == "paragraph":
            length = len(b.get("text") or "")
        elif b.get("type") == "table":
            table_text = "\n".join(" | ".join(row) for row in b.get("rows", []))
            length = len(table_text)
        else:
            length = 0

        b["start"] = cursor
        b["end"] = cursor + length
        cursor = b["end"] + 2  # simulate a blank line between blocks


def _detect_headings_docx(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect headings in DOCX blocks using styles + simple ALL CAPS fallback."""
    headings: List[Dict[str, Any]] = []

    for idx, b in enumerate(blocks):
        if b.get("type") != "paragraph":
            continue

        text = (b.get("text") or "").strip()
        if not text:
            continue

        style = (b.get("style") or "").lower()

        # Skip explicit TOC paragraphs
        if "toc" in style:
            continue

        if "heading 1" in style:
            level = 1
        elif "heading 2" in style:
            level = 2
        elif "heading 3" in style:
            level = 3
        else:
            # Fallback heuristic: ALL CAPS short-ish text
            if len(text) < 80 and text.isupper():
                level = 2
            else:
                continue

        headings.append(
            {
                "para_idx": idx,
                "level": level,
                "title": text,
            }
        )

    return headings


def _group_blocks_by_section(
    blocks: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group DOCX blocks (paragraph + table) into sections based on headings."""
    sections: List[Dict[str, Any]] = []

    if not blocks:
        return sections

    if not headings:
        sections.append(
            {
                "title": None,
                "level": None,
                "block_indices": list(range(len(blocks))),
                "is_front_matter": False,
            }
        )
        return sections

    # Assume front matter = before the first heading
    first_idx = headings[0]["para_idx"]
    if first_idx > 0:
        sections.append(
            {
                "title": "FRONT_MATTER",
                "level": 0,
                "block_indices": list(range(first_idx)),
                "is_front_matter": True,
            }
        )

    extended = headings + [
        {
            "para_idx": len(blocks),
            "level": None,
            "title": None,
        }
    ]

    for i, h in enumerate(headings):
        start = h["para_idx"]
        end = extended[i + 1]["para_idx"]
        sections.append(
            {
                "title": h.get("title"),
                "level": h.get("level"),
                "block_indices": list(range(start, end)),
                "is_front_matter": False,
            }
        )

    return sections


def _merge_paragraphs_around_figures(
    blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge figure captions with their short descriptive paragraphs."""
    merged: List[Dict[str, Any]] = []
    i = 0
    n = len(blocks)

    while i < n:
        b = blocks[i]
        if b.get("type") != "paragraph":
            merged.append(b)
            i += 1
            continue

        text = (b.get("text") or "").strip()
        if not text or not _is_figure_like_paragraph(text.splitlines()[0]):
            merged.append(b)
            i += 1
            continue

        # Found a figure caption: optionally merge a few short paragraphs after it.
        start = b.get("start", 0)
        end = b.get("end", 0)
        style = b.get("style")

        texts = [text]
        j = i + 1
        while j < n and blocks[j].get("type") == "paragraph":
            t = (blocks[j].get("text") or "").strip()
            if not t or len(t) > 300:
                break
            texts.append(t)
            end = blocks[j].get("end", end)
            j += 1

        merged.append(
            {
                "type": "paragraph",
                "text": "\n\n".join(texts),
                "start": start,
                "end": end,
                "style": style,
                "is_figure_block": True,
            }
        )
        i = j

    return merged


def _chunk_paragraph_blocks(
    paragraph_blocks: List[Dict[str, Any]],
    max_chars: int = 2400,
    min_chars: int = 500,
) -> List[Dict[str, Any]]:
    """Chunk DOCX paragraph blocks by concatenating until ~max_chars."""
    chunks: List[Dict[str, Any]] = []
    if not paragraph_blocks:
        return chunks

    cur_texts: List[str] = []
    cur_start = paragraph_blocks[0]["start"]
    cur_end = paragraph_blocks[0]["start"]
    cur_len = 0

    for p in paragraph_blocks:
        t = (p.get("text") or "").strip()
        if not t:
            continue
        t_len = len(t)

        if cur_texts and cur_len + 2 + t_len > max_chars and cur_len >= min_chars:
            chunks.append(
                {
                    "text": "\n\n".join(cur_texts),
                    "start": cur_start,
                    "end": cur_end,
                }
            )
            cur_texts = [t]
            cur_start = p.get("start", cur_start)
            cur_end = p.get("end", cur_end)
            cur_len = t_len
        else:
            if not cur_texts:
                cur_start = p.get("start", cur_start)
            cur_texts.append(t)
            cur_end = p.get("end", cur_end)
            cur_len += (2 if cur_len else 0) + t_len

    if cur_texts:
        chunks.append(
            {
                "text": "\n\n".join(cur_texts),
                "start": cur_start,
                "end": cur_end,
            }
        )

    return chunks


def _classify_table_kind(rows: List[List[str]]) -> str:
    """Classify a DOCX table as 'spec' or 'literature' based on shape."""
    if not rows:
        return "spec"
    n_cols = max(len(row) for row in rows)
    if n_cols <= 3:
        return "spec"
    # Heuristic: tables with many columns tend to be literature summaries
    if n_cols >= 4:
        return "literature"
    return "spec"


def chunk_academic_docx(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    path: Path,
    blocks: List[Dict[str, Any]],
    doc_type: str = "academic",
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk academic DOCX documents (paragraph + table blocks)."""
    if not blocks:
        return [], []

    _assign_block_offsets_docx(blocks)
    headings = _detect_headings_docx(blocks)
    sections = _group_blocks_by_section(blocks, headings)

    merged_blocks = _merge_paragraphs_around_figures(blocks)

    all_chunks: List[str] = []
    all_metas: List[Dict[str, Any]] = []

    for sec_idx, sec in enumerate(sections):
        block_indices = sec.get("block_indices") or []
        if not block_indices:
            continue

        para_blocks: List[Dict[str, Any]] = []
        table_blocks: Dict[int, Dict[str, Any]] = {}
        table_captions: Dict[int, Dict[str, Any]] = {}

        for i in block_indices:
            b = merged_blocks[i]
            if b.get("type") == "paragraph":
                para_blocks.append(b)
            elif b.get("type") == "table":
                table_blocks[i] = b

        # Caption for tables = the paragraph just before the table that
        # contains a table identifier (Table 3.1, Tabel 2.1, etc.).
        for i in block_indices:
            if i not in table_blocks:
                continue
            j = i - 1
            while j >= 0:
                b_prev = merged_blocks[j]
                if b_prev.get("type") == "paragraph":
                    txt_prev = (b_prev.get("text") or "").strip()
                    if TABLE_ID_RE.search(txt_prev.lower()):
                        table_captions[i] = b_prev
                    break
                j -= 1

        para_chunks = _chunk_paragraph_blocks(
            para_blocks,
            max_chars=2400,
            min_chars=500,
        )

        local_idx = 0
        for ch in para_chunks:
            txt = (ch.get("text") or "").strip()
            if not txt:
                continue

            first_line = txt.splitlines()[0].strip().lower()
            is_figure_chunk = _is_figure_like_paragraph(first_line)

            all_chunks.append(txt)
            meta = build_chunk_metadata(
                path=path,
                char_start=ch.get("start") or 0,
                char_end=ch.get("end") or 0,
                n_chars=len(txt),
                doc_type=doc_type,
                page=None,
                section_title=sec.get("title"),
                section_level=sec.get("level"),
                section_index=sec_idx,
                chunk_in_section=local_idx,
                is_front_matter=bool(sec.get("is_front_matter", False)),
                chunk_type="figure_block" if is_figure_chunk else "narrative",
            )
            all_metas.append(meta)
            local_idx += 1

        # Table chunks
        for i in block_indices:
            b = table_blocks.get(i)
            if not b:
                continue

            rows = b.get("rows") or []
            if not rows:
                continue

            kind = _classify_table_kind(rows)
            caption_text = ""
            if i in table_captions:
                caption_text = (table_captions[i].get("text") or "").strip()

            if kind == "spec":
                # One chunk per table: caption + all rows
                text_lines: List[str] = []
                if caption_text:
                    text_lines.append(caption_text)
                for row in rows:
                    row_text = " | ".join([c for c in row if c]).strip()
                    if row_text:
                        text_lines.append(row_text)
                table_text = "\n".join(text_lines)
                if not table_text.strip():
                    continue

                all_chunks.append(table_text)
                meta = build_chunk_metadata(
                    path=path,
                    char_start=b.get("start") or 0,
                    char_end=b.get("end") or 0,
                    n_chars=len(table_text),
                    doc_type=doc_type,
                    page=None,
                    section_title=sec.get("title"),
                    section_level=sec.get("level"),
                    section_index=sec_idx,
                    chunk_in_section=local_idx,
                    is_front_matter=bool(sec.get("is_front_matter", False)),
                    chunk_type="table_spec",
                )
                all_metas.append(meta)
                local_idx += 1
            else:
                # Literature-style: one chunk per row, caption attached to the first row.
                for row_idx, row in enumerate(rows):
                    row_text = " | ".join([c for c in row if c]).strip()
                    if not row_text:
                        continue

                    if row_idx == 0 and caption_text:
                        row_text = caption_text + "\n" + row_text

                    all_chunks.append(row_text)
                    meta = build_chunk_metadata(
                        path=path,
                        char_start=b.get("start") or 0,
                        char_end=b.get("end") or 0,
                        n_chars=len(row_text),
                        doc_type=doc_type,
                        page=None,
                        section_title=sec.get("title"),
                        section_level=sec.get("level"),
                        section_index=sec_idx,
                        chunk_in_section=local_idx,
                        is_front_matter=bool(sec.get("is_front_matter", False)),
                        chunk_type="table_literature_row",
                    )
                    meta["table_row_index"] = row_idx
                    all_metas.append(meta)
                    local_idx += 1

    # Filter out small equation-only chunks and then run caption+pseudocode merge.
    def _looks_like_equation_stub(text: str) -> bool:
        s = text.strip()
        if not s:
            return False
        if len(s) < 20 and any(ch in s for ch in ("=", "\\", "^", "_", "{", "}")):
            return True
        return False

    kept_chunks: List[str] = []
    kept_metas: List[Dict[str, Any]] = []
    for ch, meta in zip(all_chunks, all_metas):
        if _looks_like_equation_stub(ch):
            continue
        kept_chunks.append(ch)
        kept_metas.append(meta)

    if kept_chunks:
        kept_chunks, kept_metas = _merge_caption_pseudocode_chunks(
            kept_chunks, kept_metas
        )

    return kept_chunks, kept_metas


# ---------------------------------------------------------------------------
# Post-processing: merge caption + pseudocode chunks
# ---------------------------------------------------------------------------


def _merge_caption_pseudocode_chunks(
    chunks: List[str],
    metas: List[Dict[str, Any]],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Merge a few common patterns of closely related chunks.

    Currently this focuses on:
        - table caption + short pseudocode chunk right after it
    """
    if not chunks or not metas:
        return chunks, metas

    merged_chunks: List[str] = []
    merged_metas: List[Dict[str, Any]] = []
    n = len(chunks)
    i = 0

    while i < n:
        cur_text = chunks[i]
        cur_meta = metas[i]

        if i + 1 < n:
            next_text = chunks[i + 1]
            next_meta = metas[i + 1]

            if (
                cur_meta.get("chunk_type") == "table_spec"
                and next_meta.get("chunk_type") == "narrative"
                and len(next_text) < 320
                and any(
                    kw in next_text.lower()
                    for kw in ("kode program", "pseudocode", "algoritma", "listing")
                )
            ):
                new_text = cur_text.rstrip() + "\n\n" + next_text.lstrip()
                m0 = cur_meta
                m1 = metas[i + 1]

                new_meta = dict(m0)
                new_meta["char_start"] = min(
                    m0.get("char_start", 0),
                    m1.get("char_start", 0),
                )
                new_meta["char_end"] = max(
                    m0.get("char_end", 0),
                    m1.get("char_end", 0),
                )
                new_meta["n_chars"] = len(new_text)

                merged_chunks.append(new_text)
                merged_metas.append(new_meta)
                i += 2
                continue

        merged_chunks.append(cur_text)
        merged_metas.append(cur_meta)
        i += 1

    return merged_chunks, merged_metas
