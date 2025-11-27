"""Chunker for source code and log-like text files.

This module decides whether a document is more like a *log* or *code* and then
applies a simple, char-based chunking strategy that is aware of line
boundaries, functions, and log entries.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Tuple
import re

from .chunk_utils import join_pages, infer_page_for_span, build_chunk_metadata

# Tunable thresholds
LOG_MIN_LINES = 5  # minimum number of lines in a log chunk
LOG_MIN_CHARS = 120  # minimum length of a log chunk
CODE_MIN_CHARS = 120  # minimum length of a code chunk


# ========= Heuristics: detect log vs code =========

# Rough pattern for timestamps at the beginning of a log line
LOG_TIMESTAMP_RE = re.compile(
    r"""^\s*(\d{4}-\d{2}-\d{2}|\d{2,4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}:\d{2}:\d{2})"""
)

LOG_LEVEL_RE = re.compile(r"\b(INFO|WARN|ERROR|DEBUG|TRACE|WARNING|CRITICAL)\b")

CODE_KEYWORD_RE = re.compile(
    r"""\b(def|class|import|package|public|private|protected|interface|enum|fn|using|namespace)\b"""
)


def _is_probably_log(text: str, path: Path) -> bool:
    """Heuristic classifier for log-like files.

    Signals:
        - file suffix is ``.log``
        - many lines start with timestamps
        - presence of log levels such as INFO / ERROR / DEBUG
    """
    suffix = path.suffix.lower()
    if suffix == ".log":
        return True

    lines = text.splitlines()
    if not lines:
        return False

    sample = lines[: min(400, len(lines))]
    ts_count = sum(1 for ln in sample if LOG_TIMESTAMP_RE.match(ln))
    level_count = sum(1 for ln in sample if LOG_LEVEL_RE.search(ln))

    # If more than ~20% of lines look like log lines, call it a log.
    ratio_ts = ts_count / max(1, len(sample))
    ratio_level = level_count / max(1, len(sample))

    return ratio_ts > 0.2 or ratio_level > 0.15


def is_probably_code(text: str, path: Path) -> bool:
    """Heuristic classifier for source code.

    Signals:
        - file suffix is typical code (py, js, ts, java, c, cpp, go, etc.)
        - high density of braces / semicolons
        - functions, classes, imports, etc.
    """
    suffix = path.suffix.lower()
    code_suffixes = {
        ".py",
        ".ipynb",
        ".js",
        ".ts",
        ".tsx",
        ".java",
        ".c",
        ".h",
        ".hpp",
        ".cpp",
        ".cc",
        ".go",
        ".rb",
        ".php",
        ".rs",
        ".cs",
        ".kt",
        ".m",
        ".swift",
        ".sh",
        ".bash",
        ".ps1",
    }
    if suffix in code_suffixes:
        return True

    # Very quick structural cues
    if CODE_KEYWORD_RE.search(text):
        return True

    brace_like = text.count("{") + text.count("}") + text.count(";")
    if brace_like > 0 and brace_like / max(1, len(text)) > 0.005:
        return True

    return False


# ========= Chunking for logs =========


def _chunk_log(
    path: Path,
    full_text: str,
    page_spans: List[Tuple[int, int, int]],
    max_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk log-like text by grouping consecutive lines.

    We keep chunks under ``max_chars`` but ensure they have at least
    ``LOG_MIN_LINES`` and ``LOG_MIN_CHARS`` when possible.
    """
    lines = full_text.splitlines(keepends=True)
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    if not lines:
        return chunks, metas

    chunk_lines: List[str] = []
    chunk_start_char = 0
    cursor = 0

    for ln in lines:
        line_len = len(ln)
        # Tentative addition
        prospective_len = sum(len(l) for l in chunk_lines) + line_len

        if chunk_lines and prospective_len > max_chars:
            text = "".join(chunk_lines).rstrip()
            if text:
                start = chunk_start_char
                end = start + len(text)
                page = infer_page_for_span(page_spans, start, end)

                chunks.append(text)
                metas.append(
                    build_chunk_metadata(
                        path=path,
                        char_start=start,
                        char_end=end,
                        n_chars=len(text),
                        doc_type="log",
                        page=page if page != -1 else None,
                        section_title=None,
                        section_level=None,
                        section_index=0,
                        chunk_in_section=len(chunks) - 1,
                        chunk_type="log_block",
                    )
                )

            # Start new chunk
            chunk_lines = [ln]
            chunk_start_char = cursor
        else:
            if not chunk_lines:
                chunk_start_char = cursor
            chunk_lines.append(ln)

        cursor += line_len

    # Emit last chunk
    if chunk_lines:
        text = "".join(chunk_lines).rstrip()
        if text:
            start = chunk_start_char
            end = start + len(text)
            page = infer_page_for_span(page_spans, start, end)

            chunks.append(text)
            metas.append(
                build_chunk_metadata(
                    path=path,
                    char_start=start,
                    char_end=end,
                    n_chars=len(text),
                    doc_type="log",
                    page=page if page != -1 else None,
                    section_title=None,
                    section_level=None,
                    section_index=0,
                    chunk_in_section=len(chunks) - 1,
                    chunk_type="log_block",
                )
            )

    # Filter out extremely small chunks if there is more than one
    if len(chunks) > 1:
        filtered_chunks: List[str] = []
        filtered_metas: List[Dict[str, Any]] = []
        for ch, meta in zip(chunks, metas):
            n_lines = ch.count("\n") + 1
            if n_lines < LOG_MIN_LINES and len(ch) < LOG_MIN_CHARS:
                continue
            filtered_chunks.append(ch)
            filtered_metas.append(meta)
        chunks, metas = filtered_chunks, filtered_metas

    return chunks, metas


# ========= Chunking for code =========


def _split_code_into_blocks(full_text: str) -> List[Tuple[int, int]]:
    """Split code text into simple blocks based on blank lines.

    Returns a list of (start_char, end_char) spans in the original text.
    """
    blocks: List[Tuple[int, int]] = []
    start = None
    cursor = 0
    for line in full_text.splitlines(keepends=True):
        is_blank = not line.strip()
        line_len = len(line)

        if start is None:
            if not is_blank:
                start = cursor
        else:
            if is_blank:
                blocks.append((start, cursor))
                start = None

        cursor += line_len

    if start is not None and start < cursor:
        blocks.append((start, cursor))

    return blocks


def _chunk_code(
    path: Path,
    full_text: str,
    page_spans: List[Tuple[int, int, int]],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk source code text.

    We first split into coarse blocks based on blank lines, then group blocks
    until approximately ``max_chars``. We also allow a character overlap for
    smoother context between chunks.
    """
    blocks = _split_code_into_blocks(full_text)
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    if not blocks:
        return chunks, metas

    current_start = blocks[0][0]
    current_end = blocks[0][1]

    for start, end in blocks[1:]:
        # If extending this block would exceed max_chars, flush the current chunk.
        if (end - current_start) > max_chars and (
            current_end - current_start
        ) >= CODE_MIN_CHARS:
            text = full_text[current_start:current_end]
            page = infer_page_for_span(page_spans, current_start, current_end)

            chunks.append(text)
            metas.append(
                build_chunk_metadata(
                    path=path,
                    char_start=current_start,
                    char_end=current_end,
                    n_chars=len(text),
                    doc_type="code",
                    page=page if page != -1 else None,
                    section_title=None,
                    section_level=None,
                    section_index=0,
                    chunk_in_section=len(chunks) - 1,
                    chunk_type="code_block",
                )
            )

            # Overlap: move start backwards up to overlap_chars
            new_start = max(current_end - overlap_chars, current_start)
            current_start = min(new_start, start)
            current_end = end
        else:
            current_end = end

    # Emit last chunk
    if current_end > current_start:
        text = full_text[current_start:current_end]
        page = infer_page_for_span(page_spans, current_start, current_end)

        chunks.append(text)
        metas.append(
            build_chunk_metadata(
                path=path,
                char_start=current_start,
                char_end=current_end,
                n_chars=len(text),
                doc_type="code",
                page=page if page != -1 else None,
                section_title=None,
                section_level=None,
                section_index=0,
                chunk_in_section=len(chunks) - 1,
                chunk_type="code_block",
            )
        )

    return chunks, metas


# ========= Public dispatcher =========


def chunk_code_or_log(
    path: Path,
    pages: List[str],
    max_chars: int,
    overlap_chars: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk a document that may be either log-like or code-like.

    The dispatcher:
        1. Joins pages into a single string and keeps page spans.
        2. Uses light heuristics to decide between log vs code.
        3. Applies the corresponding chunker.

    If neither heuristic is strong, we default to log chunking, which is safer
    than naive fixed-size character cuts.
    """
    full_text, page_spans = join_pages(pages)

    if _is_probably_log(full_text, path):
        return _chunk_log(path, full_text, page_spans, max_chars)

    if is_probably_code(full_text, path):
        return _chunk_code(path, full_text, page_spans, max_chars, overlap_chars)

    # Default fallback: treat as log (more conservative than raw char slicing)
    return _chunk_log(path, full_text, page_spans, max_chars)
