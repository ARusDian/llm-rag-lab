# src/core/chunkers/chunk_utils.py
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple, Any

# Regex dasar untuk heading TA
BAB_RE = re.compile(r"^\s*BAB\s+[IVXLC0-9]+\b", re.IGNORECASE)
SEC_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s+[A-Z]", re.MULTILINE)
FRONT_SECTIONS = {
    "ABSTRAK",
    "ABSTRACT",
    "KATA PENGANTAR",
    "DAFTAR ISI",
    "DAFTAR TABEL",
    "DAFTAR GAMBAR",
}


def detect_doc_profile(text: str, path: Path) -> str:
    ext = path.suffix.lower()

    # 1) code
    if ext in {".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs", ".go", ".rs"}:
        return "code"
    if re.search(r"\b(def|class|public|private|protected|#include|import)\b", text):
        return "code"

    # 2) log
    if ext in {".log"}:
        return "log"
    if re.search(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text, re.MULTILINE):
        return "log"
    if re.search(r"\b(ERROR|WARN|INFO|DEBUG|TRACE)\b", text):
        return "log"

    if ext in {".csv", ".tsv"}:
        return "table"
    if ext in {".xlsx", ".xls"}:
        return "table"

    if ext in {".pdf", ".docx"}:
        if re.search(
            r"\bABSTRAK\b|\bABSTRACT\b|\bBAB\s+I\b|\bMETODOLOGI\b|\bTINJAUAN PUSTAKA\b",
            text,
            re.IGNORECASE,
        ):
            return "academic"

    # 5) default lain
    if ext in {".md", ".txt"}:
        return "generic"

    return "generic"


def normalize_section_title(raw: str) -> str:
    # hilangkan backtick, newline aneh
    t = raw.replace("`", " ").replace("\n", " ")
    # hilangkan nomor halaman di ujung (contoh: '... 23')
    t = re.sub(r"\s+\d{1,3}\s*$", "", t)
    # kompres spasi
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def is_name_heading(title: str) -> bool:
    # heuristik: banyak koma dan gelar → anggap bukan judul bab/section
    if re.search(r"\bS\.Si\.|\bS\.Kom\.|\bM\.Si\.|\bM\.Sc\.|\bM\.Eng\.", title):
        return True
    # panjang tapi tanpa kata kunci akademik
    if len(title) > 40 and not re.search(
        r"\bBAB\b|\bTINJAUAN\b|\bMETODOLOGI\b|\bHASIL\b", title, re.IGNORECASE
    ):
        return True
    return False


def _page_to_text(page: Any) -> str:
    if isinstance(page, str):
        return page
    if isinstance(page, (tuple, list)):
        for item in page:
            if isinstance(item, str):
                return item
        return str(page)
    return str(page)


def join_pages(pages: List[Any]) -> Tuple[str, List[Tuple[int, int, int]]]:
    full_parts = []
    spans: List[Tuple[int, int, int]] = []
    cursor = 0

    for i, raw_page in enumerate(pages, start=1):
        page = _page_to_text(raw_page)
        start = cursor
        full_parts.append(page)
        cursor += len(page)
        spans.append((i, start, cursor))
        # pemisah antar halaman
        full_parts.append("\n\n")
        cursor += 2

    full_text = "".join(full_parts)
    return full_text, spans


def infer_page_for_span(
    page_spans: List[Tuple[int, int, int]],
    start: int,
    end: int,
) -> int:
    """
    Cari page yang paling banyak overlap dengan span [start, end).
    Kalau gagal, return -1.
    """
    best_page = -1
    best_overlap = 0
    for page, p_start, p_end in page_spans:
        ovl = min(end, p_end) - max(start, p_start)
        if ovl > best_overlap:
            best_overlap = ovl
            best_page = page
    return best_page


def paragraph_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    Split per paragraf (dipisah blank line).
    Return list (start, end, paragraph_text).
    """
    spans = []
    pos = 0
    for block in re.split(r"\n\s*\n", text):
        block = block.rstrip()
        if not block:
            pos += 2
            continue
        start = text.find(block, pos)
        end = start + len(block)
        spans.append((start, end, block))
        pos = end
    return spans


def split_long_text_simple(
    text: str, base_start: int, max_chars: int
) -> List[Tuple[int, int, str]]:
    """
    Fallback untuk paragraf super panjang.
    Diusahakan putus di akhir kalimat.
    """
    parts: List[Tuple[int, int, str]] = []
    sent_re = re.compile(r"(?<=[.!?])\s+")
    sentences = sent_re.split(text)
    cur = ""
    cur_start = base_start
    cur_pos = base_start

    for sent in sentences:
        if not sent:
            continue
        candidate = (cur + " " + sent).strip() if cur else sent
        if len(candidate) > max_chars and cur:
            end = cur_start + len(cur)
            parts.append((cur_start, end, cur))
            cur = sent.strip()
            cur_start = cur_pos
        else:
            if not cur:
                cur_start = cur_pos
            cur = candidate
        cur_pos += len(sent) + 1  # kira-kira

    if cur:
        end = cur_start + len(cur)
        parts.append((cur_start, end, cur))

    return parts
