# src/core/chunkers/chunk_tabular.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import os

# param bisa di-tune via ENV
TABLE_MAX_CHARS = int(os.getenv("TABLE_MAX_CHARS", "2000"))
TABLE_MAX_ROWS_PER_CHUNK = int(os.getenv("TABLE_MAX_ROWS_PER_CHUNK", "80"))
TABLE_MIN_ROWS = int(os.getenv("TABLE_MIN_ROWS", "5"))
TABLE_MIN_CHARS = int(os.getenv("TABLE_MIN_CHARS", "120"))


def _prepare_lines(pages: List[str]) -> List[str]:
    """
    Gabungkan semua 'page' (untuk CSV/Excel biasanya cuma 1)
    dan buang baris kosong di awal/akhir.
    """
    full = "\n".join(pages)
    lines = [ln for ln in full.splitlines() if ln.strip() != ""]
    return lines


def chunk_tabular(
    path: Path,
    pages: List[str],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Chunking khusus CSV / Excel yang sudah dikonversi ke teks:
    - header = baris pertama non-kosong
    - tiap chunk = header + N baris data (tidak melebihi max_chars)
    - meta:
      - doc_type = "table"
      - page = 1 (konsep halaman nggak relevan di CSV)
    """
    lines = _prepare_lines(pages)
    if not lines:
        return [], []

    header = lines[0]
    rows = lines[1:]

    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    # Precompute offset per baris supaya char_start/char_end tetap konsisten
    all_lines = [header] + rows
    line_offsets: List[int] = []
    offset = 0
    for ln in all_lines:
        line_offsets.append(offset)
        offset += len(ln) + 1  # +1 buat newline

    # Iterasi baris data
    cur_rows: List[int] = []  # index di `rows`
    cur_chars = len(header) + 1  # header selalu ikut
    chunk_idx = 0

    def flush_chunk():
        nonlocal chunk_idx, cur_rows, cur_chars
        if not cur_rows:
            return

        # index baris global (0 = header)
        first_row_idx_global = 1 + cur_rows[0]
        last_row_idx_global = 1 + cur_rows[-1]

        # hitung char_start / char_end di full_text
        char_start = line_offsets[first_row_idx_global]
        last_line = all_lines[last_row_idx_global]
        char_end = line_offsets[last_row_idx_global] + len(last_line)

        # build text: header + rows terpilih
        lines_chunk = [header] + [rows[i] for i in cur_rows]
        text = "\n".join(lines_chunk).rstrip()

        # buang chunk terlalu kecil (sedikit baris & karakter)
        if len(cur_rows) < TABLE_MIN_ROWS and len(text) < TABLE_MIN_CHARS:
            cur_rows = []
            cur_chars = len(header) + 1
            return

        chunks.append(text)
        metas.append(
            {
                "source": str(path),
                "page": 1,  # CSV/Excel tidak punya halaman, anggap 1
                "char_start": char_start,
                "char_end": char_end,
                "n_chars": len(text),
                "doc_type": "table",
                "section_title": None,
                "section_level": None,
                "section_index": None,
                "chunk_in_section": chunk_idx,
            }
        )

        chunk_idx += 1
        cur_rows = []
        cur_chars = len(header) + 1

    # Pakai TABLE_MAX_CHARS jika max_chars belum di-set
    eff_max_chars = min(max_chars or TABLE_MAX_CHARS, TABLE_MAX_CHARS)

    for idx, row in enumerate(rows):
        row_len = len(row) + 1  # +1 newline

        # Kalau nambah row ini lewat batas dan sudah ada cukup isi → flush
        if cur_rows and (
            cur_chars + row_len > eff_max_chars
            or len(cur_rows) >= TABLE_MAX_ROWS_PER_CHUNK
        ):
            flush_chunk()

        cur_rows.append(idx)
        cur_chars += row_len

    flush_chunk()

    return chunks, metas
