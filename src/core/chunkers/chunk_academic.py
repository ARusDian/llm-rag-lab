# src/core/chunkers/chunk_academic.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import re

from .chunk_utils import (
    BAB_RE,
    SEC_NUM_RE,
    FRONT_SECTIONS,
    normalize_section_title,
    is_name_heading,
    join_pages,
    infer_page_for_span,
    paragraph_spans,
    split_long_text_simple,
)

MIN_BODY_CHARS = 80  # minimal isi (di luar heading) supaya chunk dianggap berguna
MIN_SECTION_CHARS = 200  # kalau satu section terlalu pendek → gabung dg tetangga


def _find_headings(full_text: str) -> List[Dict[str, Any]]:
    """
    Temukan semua heading:
    - BAB ...
    - 2.1 Judul Subbab
    - ABSTRAK, ABSTRACT, dll
    Return list dict {start, end, title, level}
    """
    headings: List[Dict[str, Any]] = []

    for m in BAB_RE.finditer(full_text):
        line_end = full_text.find("\n", m.start())
        if line_end == -1:
            line_end = len(full_text)
        raw = full_text[m.start() : line_end]
        title = normalize_section_title(raw)
        if is_name_heading(title):
            continue
        headings.append(
            {
                "start": m.start(),
                "end": line_end,
                "title": title,
                "level": 1,
            }
        )

    for m in SEC_NUM_RE.finditer(full_text):
        line_end = full_text.find("\n", m.start())
        if line_end == -1:
            line_end = len(full_text)
        raw = full_text[m.start() : line_end]
        title = normalize_section_title(raw)
        if is_name_heading(title):
            continue
        headings.append(
            {
                "start": m.start(),
                "end": line_end,
                "title": title,
                "level": 2,
            }
        )

    # ABSTRAK / ABSTRACT / KATA PENGANTAR dsb
    for token in FRONT_SECTIONS:
        for m in re.finditer(
            rf"^\s*{token}\s*$", full_text, re.IGNORECASE | re.MULTILINE
        ):
            line_end = full_text.find("\n", m.start())
            if line_end == -1:
                line_end = len(full_text)
            title = normalize_section_title(full_text[m.start() : line_end])
            headings.append(
                {
                    "start": m.start(),
                    "end": line_end,
                    "title": title,
                    "level": 1,
                }
            )

    # sort by posisi
    headings.sort(key=lambda h: h["start"])
    return headings


def _build_sections(full_text: str) -> List[Dict[str, Any]]:
    """
    Bangun section dari daftar heading.
    Setiap heading → [start, next_heading.start)
    """
    heads = _find_headings(full_text)
    if not heads:
        # kalau tidak ada heading, anggap satu section full dokumen
        return [
            {
                "title": "",
                "level": 1,
                "start": 0,
                "end": len(full_text),
                "index": 0,
            }
        ]

    sections: List[Dict[str, Any]] = []
    for i, h in enumerate(heads):
        start = h["start"]
        end = heads[i + 1]["start"] if i + 1 < len(heads) else len(full_text)
        sections.append(
            {
                "title": h["title"],
                "level": h["level"],
                "start": start,
                "end": end,
                "index": i,
            }
        )

    # optional: gabungkan section sangat pendek ke section berikutnya
    merged: List[Dict[str, Any]] = []
    i = 0
    while i < len(sections):
        sec = sections[i]
        length = sec["end"] - sec["start"]
        if length < MIN_SECTION_CHARS and i + 1 < len(sections):
            # merge dengan next
            nxt = sections[i + 1]
            sec["end"] = nxt["end"]
            sec["title"] = sec["title"] or nxt["title"]
            i += 1  # skip next
        merged.append(sec)
        i += 1

    return merged


def chunk_academic(
    path: Path,
    pages: List[str],
    max_chars: int,
    overlap_chars: int,
):
    """
    Chunking khusus TA / laporan:
    - chunk per section
    - heading tidak jadi chunk kosong
    """
    full_text, page_spans = join_pages(pages)
    sections = _build_sections(full_text)

    all_chunks: List[str] = []
    all_metas: List[Dict[str, Any]] = []

    for sec in sections:
        sec_text = full_text[sec["start"] : sec["end"]]
        # buang heading line dari body, tapi heading disimpan di metadata
        # (asumsi heading ada di awal section sebelum blank line pertama)
        para_list = paragraph_spans(sec_text)
        if not para_list:
            continue

        # cek paragraf pertama, kalau < MIN_BODY_CHARS dan mostly uppercase → anggap heading
        first_start, first_end, first_para = para_list[0]
        first_clean = first_para.strip()
        is_heading_para = len(first_clean) < 120 and sum(
            c.isupper() for c in first_clean
        ) >= sum(c.islower() for c in first_clean)
        body_paras = para_list[1:] if is_heading_para else para_list

        if not body_paras:
            # kalau section benar-benar kosong → skip, jangan bikin chunk kosong
            continue

        # Group paragraf → chunk dalam batas max_chars
        cur_paras: List[Tuple[int, int, str]] = []
        cur_len = 0
        chunk_idx = 0

        def flush_chunk():
            nonlocal chunk_idx, cur_paras, cur_len
            if not cur_paras:
                return
            start = sec["start"] + cur_paras[0][0]
            end = sec["start"] + cur_paras[-1][1]
            text = "\n\n".join(p[2] for p in cur_paras).strip()
            if len(text) < MIN_BODY_CHARS:
                # terlalu pendek → skip (biar nggak jadi noise)
                cur_paras = []
                cur_len = 0
                return

            page = infer_page_for_span(page_spans, start, end)
            meta = {
                "source": str(path),
                "page": page if page != -1 else None,
                "char_start": start,
                "char_end": end,
                "n_chars": len(text),
                "doc_type": "academic",
                "section_title": sec["title"],
                "section_level": sec["level"],
                "section_index": sec["index"],
                "chunk_in_section": chunk_idx,
            }
            all_chunks.append(text)
            all_metas.append(meta)
            chunk_idx += 1
            cur_paras = []
            cur_len = 0

        for p_start, p_end, para in body_paras:
            if len(para) > max_chars:
                # flush chunk sebelumnya dulu
                flush_chunk()
                # split paragraf panjang
                for s_start, s_end, s_text in split_long_text_simple(
                    para, p_start, max_chars
                ):
                    cur_paras = [(s_start, s_end, s_text)]
                    cur_len = len(s_text)
                    flush_chunk()
                continue

            if cur_len + len(para) + 2 > max_chars and cur_paras:
                # kasih overlap satu paragraf terakhir kalau cukup pendek
                last_para = (
                    cur_paras[-1] if len(cur_paras[-1][2]) < overlap_chars else None
                )
                flush_chunk()
                if last_para:
                    cur_paras = [last_para]
                    cur_len = len(last_para[2])
            cur_paras.append((p_start, p_end, para))
            cur_len += len(para) + 2

        flush_chunk()

    return all_chunks, all_metas
