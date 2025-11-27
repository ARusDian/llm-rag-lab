"""High-level chunking dispatcher that chooses appropriate chunker for a document."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import os

from .chunkers import chunk_utils
from .chunkers.chunk_academic import chunk_academic
from .chunkers.chunk_simple import chunk_simple
from .chunkers.chunk_code import chunk_code_or_log, is_probably_code
from .chunkers.chunk_tabular import chunk_tabular

# Default limits for character-based chunkers (code / log / table).
CHAR_CHUNK_SIZE = int(os.getenv("CHAR_CHUNK_SIZE", "1600"))
CHAR_CHUNK_OVERLAP = int(os.getenv("CHAR_CHUNK_OVERLAP", "250"))

# Override for forcing a specific profile:
#   - "auto"     → let the heuristics decide
#   - "char"     → always use simple char-based chunking
#   - "semantic" → always use academic-style semantic chunking
CHUNK_PROFILE = os.getenv("CHUNK_PROFILE", "auto").lower()


def _page_to_text(page: Any) -> str:
    """Normalize a raw page object into a text string.

    Loaders upstream may return:
      - a plain string
      - a tuple/list where one element is the text
      - a dict containing a text-like field

    We try those options in order and fall back to ``str(page)`` as a last resort.
    """
    # already text
    if isinstance(page, str):
        return page

    # tuple / list, e.g. (page_num, text) or (text, meta)
    if isinstance(page, (list, tuple)):
        for item in page:
            if isinstance(item, str):
                return item

    # dict-ish: look for common text keys
    if isinstance(page, dict):
        for key in ("text", "content", "page_text"):
            val = page.get(key)
            if isinstance(val, str):
                return val

    # fallback
    return str(page)


def _detect_doc_profile(sample: str, path: Path) -> str:
    """Lightweight document profile classifier.

    Returns one of:
      - "academic"
      - "table"
      - "log"
      - "code"
      - "generic"

    Heuristics:
      - file extension hints for table / log
      - coarse academic vs generic classification
      - code detection delegated to `is_probably_code` from chunk_code.
    """
    name = path.name.lower()
    suffix = path.suffix.lower()
    sample = (sample or "")[:8000]

    # --- Table-like formats (handled by chunk_tabular) ---
    if suffix in {".csv", ".tsv", ".xlsx", ".xls"}:
        return "table"
    if "table" in name and suffix in {".txt", ".md"}:
        return "table"

    # --- Log-like formats ---
    if suffix in {".log", ".out"}:
        return "log"
    if "log" in name and suffix in {".txt", ".log"}:
        return "log"

    # --- Code-like formats ---
    if is_probably_code(sample, path):
        return "code"

    # --- Academic vs generic (text-based) ---
    doc_type = chunk_utils.classify_doc_type(sample, path)
    if doc_type == "academic":
        return "academic"

    return "generic"


def chunk_pages(
    path: Path,
    pages: List[Any],
    max_chars: Optional[int] = None,
    overlap_chars: Optional[int] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunk a list of pages into text chunks and metadata.

    This is the main dispatcher used by the ingest pipeline. It:

      1. Normalizes pages into plain text.
      2. Detects a coarse document profile (academic / code / log / table / generic).
      3. Chooses the appropriate chunker or honors the ``CHUNK_PROFILE`` override.

    Args:
        path:
            Path to the original document (used for heuristics + metadata).
        pages:
            Raw pages as returned by the loaders.
        max_chars:
            Desired maximum characters per chunk for code/log/table chunkers.
            If None, falls back to ``CHAR_CHUNK_SIZE``.
        overlap_chars:
            Desired character overlap between code/log/table chunks.
            If None, falls back to ``CHAR_CHUNK_OVERLAP``.

    Returns:
        A tuple of (chunks, metas).
    """
    eff_max_chars = max_chars or CHAR_CHUNK_SIZE
    eff_overlap = overlap_chars or CHAR_CHUNK_OVERLAP

    # Normalize page objects to text once
    page_texts: List[str] = [_page_to_text(p) for p in pages]
    joined = "\n\n".join(page_texts)

    # Take a sample for profile detection
    sample = joined[:5000]
    profile = _detect_doc_profile(sample, path)

    # Hard overrides via env
    if CHUNK_PROFILE == "char":
        # Simple paragraph-based chunking, char-oriented
        return chunk_simple(path, joined, doc_type="generic")
    if CHUNK_PROFILE == "semantic":
        # Academic-style semantic chunking
        return chunk_academic(path, joined, doc_type="academic")

    # Auto mode
    if profile == "academic":
        return chunk_academic(path, joined, doc_type="academic")
    if profile in {"log", "code"}:
        return chunk_code_or_log(path, page_texts, eff_max_chars, eff_overlap)
    if profile == "table":
        return chunk_tabular(path, page_texts, eff_max_chars, eff_overlap)

    # Fallback: generic char-based chunking
    return chunk_simple(path, joined, doc_type="generic")
