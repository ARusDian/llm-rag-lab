# src/core/chunkers/chunk_utils.py
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any


# ========= Normalization =========
def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines)


# ========= Doc type classifier =========

# bisa kamu perluas lagi kalau mau
_ACAD_HINTS = [
    "tugas akhir",
    "skripsi",
    "tesis",
    "thesis",
    "daftar pustaka",
    "bab i",
    "bab 1",
    "bab ii",
    "bab 2",
    "daftar isi",
    "abstrak",
    "abstract",
    "introduction",
    "pendahuluan",
]


def classify_doc_type(text: str, path: Optional[Path] = None) -> str:
    """
    Klasifikasi kasar: academic vs generic.

    Heuristik:
    - cek kata kunci akademik di isi
    - cek pola BAB I / BAB 2 / DAFTAR PUSTAKA
    - cek nama file: 'skripsi', 'tugas akhir', 'thesis', dll
    """
    if not text:
        return "generic"

    snippet = normalize_text(text).lower()[:12000]

    acad_score = 0
    for kw in _ACAD_HINTS:
        if kw in snippet:
            acad_score += 1

    if re.search(r"\btugas\s+akhir\b", snippet):
        acad_score += 2
    if re.search(r"\bbab\s+[ivxlcdm]+\b", snippet, re.I):
        acad_score += 2
    if re.search(r"\bbab\s+[0-9]+\b", snippet):
        acad_score += 1
    if re.search(r"\bdaftar\s+isi\b", snippet):
        acad_score += 1
    if re.search(r"\bdaftar\s+pustaka\b", snippet):
        acad_score += 1
    if "references" in snippet or "bibliography" in snippet:
        acad_score += 1

    if path is not None:
        name = path.name.lower()
        if any(
            k in name
            for k in ("skripsi", "tugas akhir", " ta", "ta ", "ta-", "thesis", "tesis")
        ):
            acad_score += 3

    return "academic" if acad_score >= 2 else "generic"


# ========= Paragraph splitting =========

_para_split_re = re.compile(r"\n\s*\n+")


def split_paragraphs_with_spans(text: str) -> List[Dict[str, Any]]:
    """
    Split text menjadi paragraf + approx char span di teks asli.

    Return list of dict:
    {
      "text": paragraf,
      "start": index_start_di_full_text,
      "end":   index_end_di_full_text,
    }
    """
    norm = normalize_text(text)
    paras = [p.strip() for p in _para_split_re.split(norm) if p.strip()]

    result: List[Dict[str, Any]] = []
    cursor = 0
    for p in paras:
        idx = norm.find(p, cursor)
        if idx == -1:
            idx = cursor  # fallback
        result.append(
            {
                "text": p,
                "start": idx,
                "end": idx + len(p),
            }
        )
        cursor = idx + len(p)
    return result


# ========= Heading detection (academic, text-based) =========

_heading_bab_re = re.compile(r"^\s*(bab\s+[ivxlcdm0-9]+)\b", re.IGNORECASE)
_heading_numbered_re = re.compile(r"^\s*(\d+(?:\.\d+){0,3})\s*[\.\-)]?\s+(.*)$")


def detect_headings_academic(
    paragraphs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Deteksi heading di teks akademik (BAB, sub-bab, dsb).

    Return list of:
    {
      "para_idx": index paragraf,
      "level":    1 / 2 / 3 (kasar),
      "title":    judul heading (tanpa nomor halaman),
    }

    Sudah diperbaiki supaya:
    - "8 Megapiksel" TIDAK dianggap heading (butuh ada titik di nomornya).
    - ALL CAPS yang mengandung digit (misal "IMX219") TIDAK dianggap heading.
    - heading yang sama di TOC vs di isi → hanya kemunculan TERAKHIR yang dipakai.
    """
    raw_headings: List[Dict[str, Any]] = []

    for i, p in enumerate(paragraphs):
        txt = p["text"].strip()
        if not txt:
            continue

        # --- BAB I PENDAHULUAN / BAB 2 TINJAUAN PUSTAKA ---
        m_bab = _heading_bab_re.match(txt)
        if m_bab:
            title = re.sub(r"\s+\d{1,3}\s*$", "", txt).strip()
            raw_headings.append(
                {
                    "para_idx": i,
                    "level": 1,
                    "title": title,
                }
            )
            continue

        # --- Heading bernomor: 2.10 Sistem Kamera Stereo ---
        m_num = _heading_numbered_re.match(txt)
        if m_num:
            num = m_num.group(1)
            # Hanya terima kalau ada titik → mencegah "8 MegaPiksel" jadi heading.
            if "." in num:
                body = m_num.group(2).strip()
                body = re.sub(r"\s+\d{1,3}\s*$", "", body).strip()
                depth = num.count(".") + 1
                level = min(3, max(2, depth + 1))
                title = f"{num} {body}".strip()
                raw_headings.append(
                    {
                        "para_idx": i,
                        "level": level,
                        "title": title,
                    }
                )
                continue

        # --- ALL CAPS heading (pendek) TANPA digit ---
        if (
            len(txt) <= 80
            and txt == txt.upper()
            and re.search(r"[A-Z]", txt)
            and not re.search(r"\d", txt)
        ):
            title = re.sub(r"\s+\d{1,3}\s*$", "", txt).strip()
            raw_headings.append(
                {
                    "para_idx": i,
                    "level": 2,
                    "title": title,
                }
            )
            continue

    if not raw_headings:
        return []

    # Dedup heading berdasarkan slug; simpan kemunculan TERAKHIR (menghilangkan entri TOC).
    unique_by_slug: Dict[str, Dict[str, Any]] = {}
    for h in reversed(raw_headings):
        slug = re.sub(r"\s+", " ", (h.get("title") or "").strip().lower())
        if slug and slug not in unique_by_slug:
            unique_by_slug[slug] = h

    final_headings = sorted(unique_by_slug.values(), key=lambda h: h["para_idx"])
    return final_headings


# ========= Helper sliding window over paragraphs =========


def build_chunks_from_paragraphs(
    paragraphs: List[Dict[str, Any]],
    max_chars: int = 1400,
    min_chars: int = 300,
    overlap_paragraphs: int = 1,
) -> List[Dict[str, Any]]:
    """
    Build chunk dari list paragraf (dengan span):
    - join paragraf sampai ~max_chars
    - jika chunk terlalu kecil (< min_chars) akan digabung dengan berikutnya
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

        j = i + 1
        while j < n and cur_len < max_chars:
            t = paragraphs[j]["text"].strip()
            if not t:
                j += 1
                continue
            add_len = len(t) + 2  # +2 untuk "\n\n"
            if cur_len + add_len > max_chars and cur_len >= min_chars:
                break
            cur_texts.append(t)
            cur_end = paragraphs[j]["end"]
            cur_len += add_len
            j += 1

        chunk_text = "\n\n".join(cur_texts).strip()
        if not chunk_text:
            i = max(i + 1, j)
            continue

        chunks.append(
            {
                "text": chunk_text,
                "start": cur_start,
                "end": cur_end,
            }
        )

        # overlap paragraf
        if overlap_paragraphs > 0 and j < n:
            i = max(j - overlap_paragraphs, start_idx + 1)
        else:
            i = j

    return chunks


# ========= Table detection (shape-based, language agnostic, untuk teks polos) =========


def _is_numericish(text: str) -> bool:
    """
    Heuristik kasar: baris yang didominasi angka / unit dibanding huruf.
    Dipakai untuk mendeteksi baris tabel spek (parameter + angka).
    """
    if not text:
        return False

    s = text.strip()
    if not s:
        return False

    digits = sum(c.isdigit() for c in s)
    letters = sum(c.isalpha() for c in s)

    unit_hits = len(
        re.findall(
            r"(mm|cm|m\b|fps|hz|khz|mhz|ghz|°|deg|µm|um|x\s*\d+|@\d+fps|pixel|piksel)",
            s.lower(),
        )
    )

    if (
        len(s) < 160
        and (digits + unit_hits) > 0
        and (letters == 0 or (digits + unit_hits) / max(1, letters) > 0.4)
    ):
        return True

    return False


def detect_table_blocks(
    paragraphs: List[Dict[str, Any]],
    min_rows: int = 3,
) -> List[Dict[str, Any]]:
    """
    Deteksi blok-blok tabel di dalam list paragraf (1 section, mode teks polos).

    Output list blok:
    {
      "kind": "spec" | "literature",
      "para_indices": [local_idx_paragraf_di_section, ...],
    }

    Heuristik:
      - blok = beberapa baris pendek berturut-turut yang numeric-ish
      - jika rata-rata panjang baris besar / banyak kalimat → "literature"
      - jika rata-rata pendek & numeric-ish → "spec"
    """
    blocks: List[List[int]] = []
    current: List[int] = []

    def flush_current():
        nonlocal current
        if len(current) >= min_rows:
            blocks.append(list(current))
        current = []

    for i, p in enumerate(paragraphs):
        txt = (p.get("text") or "").strip()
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
    for idxs in blocks:
        if not idxs:
            continue
        lengths = [len(paragraphs[i]["text"].strip()) for i in idxs]
        avg_len = sum(lengths) / max(1, len(lengths))
        long_ratio = sum(1 for L in lengths if L > 220) / max(1, len(lengths))

        if long_ratio > 0.3 or avg_len > 220:
            kind = "literature"
        else:
            kind = "spec"

        results.append(
            {
                "kind": kind,
                "para_indices": idxs,
            }
        )

    return results


# ========= DOCX structured loader (python-docx) =========


def load_docx_structured(path: Path) -> List[Dict[str, Any]]:
    """
    Baca DOCX sebagai blok terstruktur (paragraph + table) pakai python-docx.

    Return list blocks dengan urutan sesuai dokumen:
    - {"type": "paragraph", "text": str, "style": str}
    - {"type": "table", "rows": List[List[str]]}
    """
    from docx import Document
    from docx.text.paragraph import Paragraph
    from docx.table import Table

    doc = Document(str(path))
    blocks: List[Dict[str, Any]] = []

    # iterchildren() mempertahankan urutan paragraph / table di body
    for el in doc.element.body.iterchildren():
        tag = el.tag

        # Paragraph
        if tag.endswith("}p"):
            p = Paragraph(el, doc)
            text = (p.text or "").strip()
            if not text:
                continue

            style_name = ""
            try:
                style = p.style
                if style is not None and getattr(style, "name", None):
                    style_name = style.name
            except Exception:
                style_name = ""

            blocks.append(
                {
                    "type": "paragraph",
                    "text": text,
                    "style": style_name,
                }
            )

        # Table
        elif tag.endswith("}tbl"):
            t = Table(el, doc)
            rows: List[List[str]] = []
            for row in t.rows:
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
