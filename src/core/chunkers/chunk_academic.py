from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple, Dict, Any

from .chunk_utils import (
    split_paragraphs_with_spans,
    detect_headings_academic,
    build_chunks_from_paragraphs,
    detect_table_blocks,
)

# ========= MODE TEKS (PDF / TXT / dsb) =========


def _find_main_body_start_para(
    paragraphs: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> int:
    """
    Perkiraan awal isi utama (BAB/CHAPTER/PENDAHULUAN/INTRODUCTION).
    Semua paragraf sebelum ini dianggap front matter.
    """
    if not headings:
        return 0

    for h in headings:
        title = (h.get("title") or "").lower()
        if "bab " in title or "chapter " in title:
            return h["para_idx"]
        if "pendahuluan" in title or "introduction" in title:
            return h["para_idx"]

    # fallback: heading pertama
    return headings[0]["para_idx"]


def _group_paragraphs_by_section(
    paragraphs: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Group paragraf menjadi section berdasarkan heading.

    Return list section:
    {
      "title": section_title,
      "level": section_level,
      "para_indices": [idx_paragraf ...],
      "is_front_matter": bool,
    }
    """
    sections: List[Dict[str, Any]] = []

    if not paragraphs:
        return sections

    headings = list(headings or [])
    headings.sort(key=lambda h: h["para_idx"])

    n_paras = len(paragraphs)
    if not headings:
        sections.append(
            {
                "title": None,
                "level": None,
                "para_indices": list(range(n_paras)),
                "is_front_matter": False,
            }
        )
        return sections

    main_body_start = _find_main_body_start_para(paragraphs, headings)

    # 1) front matter (sebelum BAB/CHAPTER)
    if main_body_start > 0:
        fm_indices = list(range(0, main_body_start))
        sections.append(
            {
                "title": "FRONT_MATTER",
                "level": 0,
                "para_indices": fm_indices,
                "is_front_matter": True,
            }
        )

    # 2) sections di main body berdasarkan heading
    body_headings = [h for h in headings if h["para_idx"] >= main_body_start]
    if not body_headings:
        sections.append(
            {
                "title": None,
                "level": None,
                "para_indices": list(range(main_body_start, n_paras)),
                "is_front_matter": False,
            }
        )
        return sections

    indices = [h["para_idx"] for h in body_headings] + [n_paras]

    for i, h in enumerate(body_headings):
        start = h["para_idx"]
        end = indices[i + 1]
        if end <= start:
            continue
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


# ========= UTIL: caption / pseudocode detector (dipakai di dua mode) =========


def _is_table_caption(text: str) -> bool:
    """
    Deteksi caption tabel untuk berbagai bahasa/jurnal.
    Mengcover:
    - Tabel 2.1 ...
    - Table 3.2 ...
    - Tbl. 4 ...
    """
    if not text:
        return False

    s = text.strip().lower()

    patterns = [
        r"^tabel\s+\d",  # Indonesia
        r"^table\s+\d",  # English
        r"^tbl\.?\s*\d",  # Tbl 4 / Tbl. 4
        r"^tabla\s+\d",  # Spanish (optional)
    ]
    for pat in patterns:
        if re.match(pat, s, flags=re.IGNORECASE):
            return True

    return False


def _is_pseudocode_paragraph(text: str) -> bool:
    """
    Deteksi paragraf yang kemungkinan berisi pseudocode / algoritma.
    Contoh:
    - IF ...
    - WHILE ...
    - banyak baris dengan step-step
    """
    if not text:
        return False

    s = text.strip()

    # banyak baris → kemungkinan pseudocode / list step
    if "\n" in s and len(s.splitlines()) >= 2:
        return True

    # keyword algoritma / pseudocode
    if re.search(r"\b(pseudocode|algoritma|algorithm)\b", s, re.IGNORECASE):
        return True

    # baris awal seperti IF, ELSE, WHILE, FOR, RETURN, BREAK
    if re.match(r"^(if|else|while|for|return|break)\b", s.strip().lower()):
        return True

    # banyak operator logika
    if sum(c in s for c in "<>=") >= 2:
        return True

    return False


def _merge_caption_pseudocode_chunks(
    chunks: List[str],
    metas: List[dict],
) -> Tuple[List[str], List[dict]]:
    """
    POST-PASS (paling akhir):
    Gabungkan dua chunk berurutan:
    - chunk[i]   caption tabel (Tabel 4.10 ...)
    - chunk[i+1] pseudocode (IF ...)

    Jadi 1 chunk final.
    Ini membuat kasus "Tabel 4.10 ..." + pseudocode
    jadi 1 chunk, baik untuk teks biasa maupun DOCX.
    """
    merged_chunks: List[str] = []
    merged_metas: List[dict] = []

    i = 0
    n = len(chunks)

    while i < n:
        cur_text = (chunks[i] or "").strip()
        cur_meta = metas[i]

        if i + 1 < n:
            next_text = (chunks[i + 1] or "").strip()
            # caption tabel = baris pertama chunk
            first_line = cur_text.splitlines()[0].strip() if cur_text else ""
            if _is_table_caption(first_line) and _is_pseudocode_paragraph(next_text):
                # gabungkan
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
                # kalau caption tabel, chunk_type layak dianggap tabel
                if m0.get("chunk_type") == "narrative":
                    new_meta["chunk_type"] = "table_spec"

                merged_chunks.append(new_text)
                merged_metas.append(new_meta)
                i += 2
                continue

        merged_chunks.append(cur_text)
        merged_metas.append(cur_meta)
        i += 1

    return merged_chunks, merged_metas


def chunk_academic(
    path: Path,
    full_text: str,
    doc_type: str = "academic",
) -> Tuple[List[str], List[dict]]:
    """
    Chunking khusus dokumen akademik (TA / skripsi / paper) untuk teks polos.
    """
    paras = split_paragraphs_with_spans(full_text)
    if not paras:
        return [], []

    headings = detect_headings_academic(paras)
    sections = _group_paragraphs_by_section(paras, headings)

    all_chunks: List[str] = []
    all_metas: List[dict] = []

    for sec_idx, sec in enumerate(sections):
        para_indices = sec.get("para_indices") or []
        if not para_indices:
            continue

        sec_paras = [paras[i] for i in para_indices]

        # 1) deteksi blok tabel di section ini
        table_blocks = detect_table_blocks(sec_paras)
        table_para_local_idxs = {
            idx for blk in table_blocks for idx in blk["para_indices"]
        }

        # 2) paragraf naratif (bukan bagian tabel)
        narrative_paras: List[Dict[str, Any]] = []
        for local_idx, p in enumerate(sec_paras):
            if local_idx in table_para_local_idxs:
                continue
            narrative_paras.append(p)

        # 3) chunk paragraf naratif
        section_chunks: List[Dict[str, Any]] = []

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

        # 4) tambahkan chunk untuk tiap baris tabel
        for blk in table_blocks:
            kind = blk.get("kind") or "spec"
            for local_idx in blk["para_indices"]:
                p = sec_paras[local_idx]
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

        # 5) sort chunk di section ini berdasarkan posisi
        section_chunks.sort(key=lambda c: c["start"])

        # 6) masukkan ke list global + isi metadata
        for local_idx, ch in enumerate(section_chunks):
            txt = ch["text"].strip()
            if not txt:
                continue

            all_chunks.append(txt)
            all_metas.append(
                {
                    "source": str(path),
                    "page": None,
                    "char_start": ch["start"],
                    "char_end": ch["end"],
                    "n_chars": len(txt),
                    "doc_type": doc_type,
                    "section_title": sec.get("title"),
                    "section_level": sec.get("level"),
                    "section_index": sec_idx,
                    "chunk_in_section": local_idx,
                    "is_front_matter": bool(sec.get("is_front_matter")),
                    "chunk_type": ch.get("chunk_type", "narrative"),
                }
            )

    # post-pass: gabung caption tabel + pseudocode (kalau ada)
    if all_chunks:
        all_chunks, all_metas = _merge_caption_pseudocode_chunks(all_chunks, all_metas)

    return all_chunks, all_metas


# ========= MODE DOCX (structured blocks) =========

FIG_ID_RE = re.compile(r"\b(gambar|figure|fig|gbr)\s+(\d+(?:\.\d+)*)", re.IGNORECASE)


def _extract_figure_id(text: str) -> str | None:
    """
    Ekstrak ID gambar dari teks.
    """
    if not text:
        return None
    s = text.strip().lower()
    m = FIG_ID_RE.search(s)
    if not m:
        return None
    prefix = m.group(1).lower()
    num = m.group(2)
    return f"{prefix} {num}"


def _is_figure_like_paragraph(text: str) -> bool:
    """
    Deteksi paragraf yang kemungkinan caption gambar / figure.
    """
    if not text:
        return False

    s = text.strip()
    if len(s) < 4:
        return False

    # pakai regex ID gambar
    if _extract_figure_id(s) is not None:
        if len(s.split()) <= 20:
            return True

    # caption super pendek: 1–4 kata + angka (bukan tahun)
    words = s.split()
    if 1 <= len(words) <= 4 and re.search(r"\d", s):
        if not re.match(r"^\d{4}\b", s):
            return True

    return False


def _assign_block_offsets_docx(blocks: List[Dict[str, Any]]) -> None:
    """
    Beri setiap block (paragraph / table) offset start/end sintetis.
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
        cursor = b["end"] + 2  # simulasi "\n\n"


def _detect_headings_docx(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deteksi heading di DOCX berdasarkan style (Heading 1/2/3) + fallback BAB/CHAPTER.
    """
    headings: List[Dict[str, Any]] = []

    for idx, b in enumerate(blocks):
        if b.get("type") != "paragraph":
            continue

        text = (b.get("text") or "").strip()
        if not text:
            continue

        style = (b.get("style") or "").lower()

        # skip Table of Contents styles
        if "toc" in style:
            continue

        level: Any = None

        # style-based
        if "heading 1" in style:
            level = 1
        elif "heading 2" in style:
            level = 2
        elif "heading 3" in style:
            level = 3

        # fallback text-based
        if level is None:
            if re.match(r"^\s*(bab|chapter)\s+\w+", text, flags=re.IGNORECASE):
                level = 1
            else:
                m = re.match(r"^\s*(\d+\.\d+(?:\.\d+)*)\s+(.+)$", text)
                if m:
                    depth = m.group(1).count(".") + 1
                    level = min(3, max(2, depth + 1))

        if level is None:
            continue

        title = re.sub(r"\s+\d{1,3}\s*$", "", text).strip()
        headings.append(
            {
                "block_idx": idx,
                "level": level,
                "title": title,
            }
        )

    if not headings:
        return []

    # Dedup berdasarkan slug, simpan kemunculan TERAKHIR
    unique_by_slug: Dict[str, Dict[str, Any]] = {}
    for h in reversed(headings):
        slug = re.sub(r"\s+", " ", (h.get("title") or "").strip().lower())
        if slug and slug not in unique_by_slug:
            unique_by_slug[slug] = h

    final_headings = sorted(unique_by_slug.values(), key=lambda h: h["block_idx"])
    return final_headings


def _group_blocks_by_section(
    blocks: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Group block DOCX (paragraph + table) menjadi section berdasarkan heading.
    """
    sections: List[Dict[str, Any]] = []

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

    # Section "Front Matter" kalau ada konten sebelum heading pertama
    if headings[0]["block_idx"] > 0:
        sections.append(
            {
                "title": "Front Matter",
                "level": 0,
                "block_indices": list(range(0, headings[0]["block_idx"])),
                "is_front_matter": True,
            }
        )

    # Section per heading
    for i, h in enumerate(headings):
        start = h["block_idx"]
        end = headings[i + 1]["block_idx"] if i + 1 < len(headings) else len(blocks)
        sections.append(
            {
                "title": h.get("title"),
                "level": h.get("level"),
                "block_indices": list(range(start, end)),
                "is_front_matter": False,
            }
        )

    # Tandai front matter vs main body
    main_idx: Any = None
    for i, sec in enumerate(sections):
        title = (sec.get("title") or "").lower()
        if not title:
            continue

        if re.search(r"\bbab\s+1\b", title) or re.search(r"\bchapter\s+1\b", title):
            main_idx = i
            break
        if "pendahuluan" in title or "introduction" in title:
            main_idx = i
            break

    if main_idx is None:
        for i, sec in enumerate(sections):
            if not sec.get("is_front_matter"):
                main_idx = i
                break

    if main_idx is not None:
        for i in range(len(sections)):
            sections[i]["is_front_matter"] = i < main_idx

    return sections


def _chunk_paragraph_blocks(
    paragraph_blocks: List[Dict[str, Any]],
    max_chars: int = 1400,
    min_chars: int = 350,
) -> List[Dict[str, Any]]:
    """
    Chunk sederhana: gabung beberapa paragraf sampai ~max_chars.
    """
    chunks: List[Dict[str, Any]] = []
    if not paragraph_blocks:
        return chunks

    cur_texts: List[str] = []
    cur_start: int = paragraph_blocks[0]["start"]
    cur_end: int = paragraph_blocks[0]["start"]
    cur_len: int = 0

    for p in paragraph_blocks:
        t = (p.get("text") or "").strip()
        if not t:
            continue
        t_len = len(t)

        if cur_texts and (cur_len + t_len + 2 > max_chars) and (cur_len >= min_chars):
            chunks.append(
                {
                    "text": "\n\n".join(cur_texts),
                    "start": cur_start,
                    "end": cur_end,
                }
            )
            cur_texts = [t]
            cur_start = p["start"]
            cur_end = p["end"]
            cur_len = t_len
        else:
            if not cur_texts:
                cur_start = p["start"]
            cur_texts.append(t)
            cur_end = p["end"]
            cur_len += t_len + (2 if cur_texts else 0)

    if cur_texts:
        chunks.append(
            {
                "text": "\n\n".join(cur_texts),
                "start": cur_start,
                "end": cur_end,
            }
        )

    return chunks


def _merge_figure_blocks(
    para_blocks: List[Dict[str, Any]],
    max_forward: int = 3,
    max_backward: int = 1,
) -> List[Dict[str, Any]]:
    """
    Gabungkan caption gambar + paragraf penjelasan menjadi 1 block.
    """
    n = len(para_blocks)
    if n == 0:
        return para_blocks

    merged: List[Dict[str, Any]] = []
    used = set()

    i = 0
    while i < n:
        if i in used:
            i += 1
            continue

        blk = para_blocks[i]
        text = (blk.get("text") or "").strip()

        if _is_figure_like_paragraph(text):
            fig_id = _extract_figure_id(text)
            indices = [i]
            used.add(i)

            # backward: paragraf penjelasan sebelum caption
            if fig_id is not None:
                for back in range(1, max_backward + 1):
                    j = i - back
                    if j < 0 or j in used:
                        break
                    t_prev = (para_blocks[j].get("text") or "").strip()
                    if not t_prev:
                        continue
                    if _is_figure_like_paragraph(t_prev):
                        break
                    if fig_id in t_prev.lower():
                        indices.insert(0, j)
                        used.add(j)
                    else:
                        break

            # forward: paragraf penjelasan setelah caption
            if fig_id is not None:
                for step in range(1, max_forward + 1):
                    j = i + step
                    if j >= n or j in used:
                        break
                    t_next = (para_blocks[j].get("text") or "").strip()
                    if not t_next:
                        continue
                    if _is_figure_like_paragraph(t_next):
                        break
                    if fig_id in t_next.lower():
                        indices.append(j)
                        used.add(j)
                    else:
                        break

            # build 1 block gabungan
            indices_sorted = sorted(indices)
            texts = []
            start = para_blocks[indices_sorted[0]].get("start")
            end = para_blocks[indices_sorted[-1]].get("end")
            style = para_blocks[indices_sorted[0]].get("style")

            for k in indices_sorted:
                t_k = (para_blocks[k].get("text") or "").strip()
                if t_k:
                    texts.append(t_k)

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

            i += 1
            continue

        # bukan figure caption: lewat apa adanya
        merged.append(blk)
        used.add(i)
        i += 1

    return merged


def _classify_docx_table(rows: List[List[str]]) -> str:
    """
    Klasifikasi tabel DOCX:
    - 'spec'       : tabel spesifikasi pendek (IMX219 dsb)
    - 'literature' : baris berisi paragraf panjang (ringkasan studi)
    """
    if not rows:
        return "spec"

    lengths = [len(" ".join(r)) for r in rows]
    avg_len = sum(lengths) / max(1, len(lengths))
    long_ratio = sum(1 for L in lengths if L > 220) / max(1, len(lengths))

    # kalau banyak row panjang → literatur
    if long_ratio > 0.3 or avg_len > 220:
        return "literature"

    # kalau row sedikit dan pendek → spek
    if len(rows) <= 15 and avg_len < 180:
        return "spec"

    # default aman: spek
    return "spec"


def chunk_academic_docx(
    path: Path,
    blocks: List[Dict[str, Any]],
    doc_type: str = "academic",
) -> Tuple[List[str], List[dict]]:
    """
    Chunking khusus DOCX terstruktur (pakai python-docx blocks).

    - Heading 1/2/3 (+ fallback regex) → section.
    - Paragraph:
        - merge figure caption + penjelasan (figure-aware)
        - lalu chunk naratif.
    - Table:
        - spec → 1 chunk = 1 tabel (caption + semua row)
        - literature → 1 chunk = 1 row (caption ikut row pertama)

    Pseudocode caption (Tabel 4.10 ...) + IF ... masih
    diamankan lagi di _merge_caption_pseudocode_chunks di akhir.
    """
    if not blocks:
        return [], []

    _assign_block_offsets_docx(blocks)
    headings = _detect_headings_docx(blocks)
    sections = _group_blocks_by_section(blocks, headings)

    all_chunks: List[str] = []
    all_metas: List[dict] = []

    for sec_idx, sec in enumerate(sections):
        block_indices = sec.get("block_indices") or []

        # detect table-block indices in this section
        table_indices = [i for i in block_indices if blocks[i].get("type") == "table"]

        # detect captions immediately before each table
        table_captions: Dict[int, Dict[str, Any]] = {}
        caption_block_indices: set[int] = set()
        for idx in table_indices:
            prev_idx = idx - 1
            if prev_idx >= 0 and prev_idx in block_indices:
                b_prev = blocks[prev_idx]
                if b_prev.get("type") == "paragraph":
                    text_prev = (b_prev.get("text") or "").strip()
                    if _is_table_caption(text_prev):
                        table_captions[idx] = b_prev
                        caption_block_indices.add(prev_idx)

        # Paragraph → exclude caption tabel yang sudah dipakai untuk table chunk
        para_blocks_raw = [
            blocks[i]
            for i in block_indices
            if blocks[i].get("type") == "paragraph" and i not in caption_block_indices
        ]

        # merge figure-block (caption gambar + penjelasan)
        para_blocks = _merge_figure_blocks(para_blocks_raw)

        # Lalu chunk naratif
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

            # figure-block detection: lihat baris pertama chunk
            first_line = txt.splitlines()[0].strip().lower()
            is_figure_chunk = _is_figure_like_paragraph(first_line)

            all_chunks.append(txt)
            all_metas.append(
                {
                    "source": str(path),
                    "page": None,
                    "char_start": ch.get("start"),
                    "char_end": ch.get("end"),
                    "n_chars": len(txt),
                    "doc_type": doc_type,
                    "section_title": sec.get("title"),
                    "section_level": sec.get("level"),
                    "chunk_in_section": local_idx,
                    "section_index": sec_idx,
                    "chunk_type": "figure_block" if is_figure_chunk else "narrative",
                    "is_front_matter": bool(sec.get("is_front_matter", False)),
                }
            )
            local_idx += 1

        # Table → beda perlakuan: spek vs literatur
        for i in block_indices:
            b = blocks[i]
            if b.get("type") != "table":
                continue

            rows = b.get("rows") or []
            if not rows:
                continue

            table_kind = _classify_docx_table(rows)

            if table_kind == "spec":
                # ==== TABEL SPEK (contoh: Arducam IMX219 B0191) ====
                # → 1 chunk = 1 tabel (caption + semua row)
                table_lines: List[str] = []

                if i in table_captions:
                    caption = (table_captions[i].get("text") or "").strip()
                    if caption:
                        table_lines.append(caption)

                for row in rows:
                    row_txt = " | ".join([c for c in row if c]).strip()
                    if row_txt:
                        table_lines.append(row_txt)

                if not table_lines:
                    continue

                table_text = "\n".join(table_lines)

                all_chunks.append(table_text)
                all_metas.append(
                    {
                        "source": str(path),
                        "page": None,
                        "char_start": b.get("start"),
                        "char_end": b.get("end"),
                        "n_chars": len(table_text),
                        "doc_type": doc_type,
                        "section_title": sec.get("title"),
                        "section_level": sec.get("level"),
                        "chunk_in_section": local_idx,
                        "section_index": sec_idx,
                        "chunk_type": "table_spec",
                        "is_front_matter": bool(sec.get("is_front_matter", False)),
                    }
                )
                local_idx += 1

            else:
                # ==== TABEL LITERATUR ====
                # → 1 row = 1 chunk, caption ikut row pertama
                for row_idx, row in enumerate(rows):
                    row_text = " | ".join([c for c in row if c]).strip()
                    if not row_text:
                        continue

                    if row_idx == 0 and i in table_captions:
                        caption = (table_captions[i].get("text") or "").strip()
                        if caption:
                            row_text = caption + "\n" + row_text

                    all_chunks.append(row_text)
                    all_metas.append(
                        {
                            "source": str(path),
                            "page": None,
                            "char_start": b.get("start"),
                            "char_end": b.get("end"),
                            "n_chars": len(row_text),
                            "doc_type": doc_type,
                            "section_title": sec.get("title"),
                            "section_level": sec.get("level"),
                            "chunk_in_section": local_idx,
                            "section_index": sec_idx,
                            "chunk_type": "table_literature_row",
                            "table_row_index": row_idx,
                            "is_front_matter": bool(sec.get("is_front_matter", False)),
                        }
                    )
                    local_idx += 1

    # ==== Filter post-processing: buang chunk rumus pendek kosong ====
    def _looks_like_equation_stub(text: str) -> bool:
        s = text.strip()
        if len(s) == 0:
            return True
        if len(s) > 40:
            return False

        has_letters = bool(re.search(r"[A-Za-z]{3,}", s))
        has_eq = "=" in s
        has_eqnum = bool(re.search(r"\(\s*\d+(\.\d+)?\s*\)", s))

        # contoh: "(2.3)", "= | (2.3)", "(2.4)", "(2.5)"
        if has_eqnum and not has_letters:
            return True
        if has_eq and not has_letters and len(s) < 30:
            return True
        return False

    kept_chunks: List[str] = []
    kept_metas: List[dict] = []
    dropped_eq = 0

    for txt, meta in zip(all_chunks, all_metas):
        if _looks_like_equation_stub(txt):
            dropped_eq += 1
            continue
        kept_chunks.append(txt)
        kept_metas.append(meta)

    if dropped_eq:
        print(
            f"[chunk_docx] dropped {dropped_eq} tiny equation-only chunks "
            f"for {path.name}"
        )

    # post-pass: gabung caption tabel + pseudocode (kalau ada)
    if kept_chunks:
        kept_chunks, kept_metas = _merge_caption_pseudocode_chunks(
            kept_chunks, kept_metas
        )

    return kept_chunks, kept_metas
