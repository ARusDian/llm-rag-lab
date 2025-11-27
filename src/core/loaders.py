"""Helpers for loading and extracting text from local documents.

This module provides:

- Plain text + Markdown loaders
- PDF text extraction using:
  - PyMuPDF (fitz)
  - pypdf
  - pdf2image + Tesseract OCR
  - `pdftotext` CLI (fallback)
- Simple character-based text chunking
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import re
import subprocess

import fitz
from pypdf import PdfReader
from pdf2image import convert_from_path
from PIL import Image
import pytesseract


def _clean(text: str) -> str:
    """Normalize whitespace in *text* and strip leading/trailing spaces."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def read_text_file(path: Path) -> str:
    """Read a plain text file and normalize whitespace."""
    return _clean(path.read_text(encoding="utf-8", errors="ignore"))


def simple_markdown_loader(path: Path) -> str:
    """Read a Markdown file as plain text (no special parsing for now)."""
    return read_text_file(path)


def pdf_pages_fitz(path: Path) -> List[str]:
    """Extract per-page text from a PDF using PyMuPDF (fitz).

    Returns:
        List of cleaned page texts. Empty list if anything fails.
    """
    try:
        doc = fitz.open(str(path))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[loaders] fitz.open failed for {path}: {exc}")
        return []

    pages: List[str] = []
    for page in doc:
        try:
            pages.append(_clean(page.get_text("text") or ""))
        except Exception:  # pylint: disable=broad-exception-caught
            pages.append("")
    return pages


def pdf_pages_pypdf(path: Path) -> List[str]:
    """Extract per-page text from a PDF using pypdf.

    Returns:
        List of cleaned page texts. Empty list if anything fails.
    """
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[loaders] PdfReader failed for {path}: {exc}")
        return []

    pages: List[str] = []
    for page in reader.pages:
        try:
            pages.append(_clean(page.extract_text() or ""))
        except Exception:  # pylint: disable=broad-exception-caught
            pages.append("")
    return pages


def pdf_pages_ocr(path: Path, dpi: int = 300, lang: str = "eng+ind") -> List[str]:
    """Extract per-page text from a PDF using OCR (pdf2image + Tesseract).

    Args:
        path: Path to the PDF.
        dpi: DPI for rasterization.
        lang: Tesseract language string, e.g. ``"eng+ind"``.

    Returns:
        List of cleaned page texts (one per rendered page). Empty list on failure.
    """
    try:
        images = convert_from_path(str(path), dpi=dpi)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"[loaders] convert_from_path failed for {path}: {exc}")
        return []

    texts: List[str] = []
    for img in images:
        try:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            ocr_text = pytesseract.image_to_string(img, lang=lang) or ""
            texts.append(_clean(ocr_text))
        except Exception:  # pylint: disable=broad-exception-caught
            texts.append("")
    return texts


def pdf_pages_pdftotext_cmd(path: Path) -> List[str]:
    """Extract PDF text using the `pdftotext` CLI (single big page).

    Returns:
        Single-element list containing all text (layout-preserving),
        or an empty list if the command fails or is unavailable.
    """
    try:
        raw = subprocess.check_output(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return [_clean(raw.decode("utf-8", errors="ignore"))]
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ):
        return []


def chunk_text_chars(
    text: str,
    size: int = 4000,
    overlap: int = 600,
) -> List[Tuple[int, int, str]]:
    """Split *text* into overlapping character chunks.

    Args:
        text: Input text.
        size: Target chunk size in characters.
        overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of tuples ``(char_start, char_end, chunk_text)``.
    """
    chunks: List[Tuple[int, int, str]] = []
    n = len(text)
    start = 0

    while start < n:
        end = min(n, start + size)
        piece = text[start:end]
        chunks.append((start, end, piece))
        if end == n:
            break
        start = max(0, end - overlap)

    return chunks
