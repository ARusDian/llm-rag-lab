# src/core/chunkers/chunk_code.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import re

from .chunk_utils import join_pages, infer_page_for_span

# Bisa kamu tune lagi
LOG_MIN_LINES = 5  # minimal jumlah baris dalam satu chunk log
LOG_MIN_CHARS = 120  # minimal panjang isi chunk log
CODE_MIN_CHARS = 120  # minimal panjang chunk code

CODE_BLOCK_START = re.compile(
    r"""
    ^\s*
    (def\s+\w+\s*\(      # Python def
    |class\s+\w+         # Python/Java class
    |(public|private|protected)?\s*(class|interface|enum)\s+\w+  # Java/C#
    |(if|for|while|switch)\s*\(                                # control
    )
    """,
    re.VERBOSE,
)


def _is_probably_log(text: str, path: Path) -> bool:
    if path.suffix.lower() in {".log"}:
        return True
    # pola timestamp di awal baris
    if re.search(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text, re.MULTILINE):
        return True
    if re.search(r"\b(ERROR|WARN|INFO|DEBUG|TRACE)\b", text):
        return True
    return False


def _is_probably_code(text: str, path: Path) -> bool:
    if path.suffix.lower() in {".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs"}:
        return True
    if re.search(r"\b(def|class|public|private|protected|import|#include)\b", text):
        return True
    if "{" in text and "}" in text:
        return True
    return False


def _chunk_log(
    path: Path,
    full_text: str,
    page_spans: List[Tuple[int, int, int]],
    max_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    lines = full_text.splitlines(keepends=True)

    cur_lines: List[str] = []
    cur_start_idx = 0
    cur_len = 0
    global_pos = 0  # posisi char berjalan di full_text
    chunk_idx = 0

    for line in lines:
        line_len = len(line)
        if not cur_lines:
            cur_start_idx = global_pos

        # Kalau tambah baris ini melebihi max_chars dan kita sudah punya cukup isi → flush
        if (
            cur_len + line_len > max_chars
            and len(cur_lines) >= LOG_MIN_LINES
            and cur_len >= LOG_MIN_CHARS
        ):
            text = "".join(cur_lines).rstrip()
            start = cur_start_idx
            end = start + len(text)

            page = infer_page_for_span(page_spans, start, end)
            chunks.append(text)
            metas.append(
                {
                    "source": str(path),
                    "page": page if page != -1 else None,
                    "char_start": start,
                    "char_end": end,
                    "n_chars": len(text),
                    "doc_type": "log",
                    "section_title": None,
                    "section_level": None,
                    "section_index": None,
                    "chunk_in_section": chunk_idx,
                }
            )
            chunk_idx += 1
            cur_lines = []
            cur_len = 0
            cur_start_idx = global_pos

        cur_lines.append(line)
        cur_len += line_len
        global_pos += line_len

    # flush terakhir
    if cur_lines and cur_len >= LOG_MIN_CHARS:
        text = "".join(cur_lines).rstrip()
        start = cur_start_idx
        end = start + len(text)
        page = infer_page_for_span(page_spans, start, end)
        chunks.append(text)
        metas.append(
            {
                "source": str(path),
                "page": page if page != -1 else None,
                "char_start": start,
                "char_end": end,
                "n_chars": len(text),
                "doc_type": "log",
                "section_title": None,
                "section_level": None,
                "section_index": None,
                "chunk_in_section": chunk_idx,
            }
        )

    return chunks, metas


def _chunk_code(
    path: Path,
    full_text: str,
    page_spans: List[Tuple[int, int, int]],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Heuristik:
    - deteksi awal blok via CODE_BLOCK_START
    - kalau tidak ada, fallback line-based seperti log
    """
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    # cari blok code
    lines = full_text.splitlines(keepends=True)
    block_starts = []
    cursor = 0
    for line in lines:
        if CODE_BLOCK_START.match(line):
            block_starts.append(cursor)
        cursor += len(line)

    if not block_starts:
        # fallback ke log-style tapi doc_type = code
        tmp_chunks, tmp_metas = _chunk_log(path, full_text, page_spans, max_chars)
        for m in tmp_metas:
            m["doc_type"] = "code"
        return tmp_chunks, tmp_metas

    # Tambah sentinel di ujung
    block_starts.append(len(full_text))

    chunk_idx = 0
    for i in range(len(block_starts) - 1):
        start = block_starts[i]
        end_block = block_starts[i + 1]
        block_text = full_text[start:end_block]

        # Kalau block terlalu panjang → pecah lagi per max_chars dengan overlap
        if len(block_text) > max_chars:
            sub_start = start
            while sub_start < end_block:
                sub_end = min(sub_start + max_chars, end_block)
                text = full_text[sub_start:sub_end].rstrip()
                if len(text) < CODE_MIN_CHARS:
                    break
                page = infer_page_for_span(page_spans, sub_start, sub_end)
                metas.append(
                    {
                        "source": str(path),
                        "page": page if page != -1 else None,
                        "char_start": sub_start,
                        "char_end": sub_end,
                        "n_chars": len(text),
                        "doc_type": "code",
                        "section_title": None,
                        "section_level": None,
                        "section_index": None,
                        "chunk_in_section": chunk_idx,
                    }
                )
                chunks.append(text)
                chunk_idx += 1
                # overlap
                sub_start = sub_end - overlap_chars
        else:
            if len(block_text) < CODE_MIN_CHARS:
                continue
            text = block_text.rstrip()
            end = start + len(text)
            page = infer_page_for_span(page_spans, start, end)
            metas.append(
                {
                    "source": str(path),
                    "page": page if page != -1 else None,
                    "char_start": start,
                    "char_end": end,
                    "n_chars": len(text),
                    "doc_type": "code",
                    "section_title": None,
                    "section_level": None,
                    "section_index": None,
                    "chunk_in_section": chunk_idx,
                }
            )
            chunks.append(text)
            chunk_idx += 1

    return chunks, metas


def chunk_code_or_log(
    path: Path,
    pages: List[str],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Dispatch internal: kalau pola log kuat → treat sebagai log,
    kalau pola code kuat → treat sebagai code.
    """
    full_text, page_spans = join_pages(pages)

    if _is_probably_log(full_text, path):
        return _chunk_log(path, full_text, page_spans, max_chars)

    if _is_probably_code(full_text, path):
        return _chunk_code(path, full_text, page_spans, max_chars, overlap_chars)

    # default fallback: anggap log (lebih aman daripada generic char-cut)
    return _chunk_log(path, full_text, page_spans, max_chars)
