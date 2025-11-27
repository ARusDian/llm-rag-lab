"""Text extraction utilities (PDF, txt, md, log, csv, ...)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Any

from pdf2image import convert_from_path
from PIL import Image
import pytesseract

from .config import PAGE_MIN_TEXT_CHARS, OCR_DPI, OCR_LANG
from ..loaders import (
    read_text_file,
    simple_markdown_loader,
    pdf_pages_fitz,
    pdf_pages_pypdf,
    pdf_pages_ocr,
)


def _normalize_page_list(raw_list: Any) -> List[str]:
    """Normalize loader output into a list[str] for each page."""
    out: List[str] = []
    for item in raw_list or []:
        if isinstance(item, tuple) and len(item) >= 2:
            out.append(str(item[1] or ""))
        else:
            out.append(str(item or ""))
    return out


def extract_text_pages(path: Path) -> List[Tuple[int, str]]:
    """Return list of (page_num, text). For non-PDF, page_num=0."""
    # pylint: disable=too-many-locals,too-many-branches

    ext = path.suffix.lower()

    # ---------- Non-PDF ----------

    if ext == ".md":
        text = simple_markdown_loader(path)
        return [(0, text)] if text else []

    if ext in [".txt", ".log", ".csv", ".rst"]:
        text = read_text_file(path)
        return [(0, text)] if text else []

    if ext == ".docx":
        # DOCX is handled separately using structured loader, see chunk_entry.py
        return []

    if ext != ".pdf":
        return []

    # ---------- PDF: multi-backend ----------

    pages_fitz_raw = pdf_pages_fitz(path)
    pages_pypdf_raw = pdf_pages_pypdf(path)

    pages_fitz = _normalize_page_list(pages_fitz_raw)
    pages_pypdf = _normalize_page_list(pages_pypdf_raw)

    pages: List[Tuple[int, str]] = []

    max_pages = max(len(pages_fitz), len(pages_pypdf))
    if max_pages == 0:
        # full-document OCR fallback
        ocr_all = pdf_pages_ocr(path, dpi=OCR_DPI, lang=OCR_LANG)
        return [(i + 1, page_text) for i, page_text in enumerate(ocr_all) if page_text]

    for i in range(max_pages):
        text = ""
        if i < len(pages_fitz) and pages_fitz[i]:
            text = pages_fitz[i]
        if len(text) < PAGE_MIN_TEXT_CHARS and i < len(pages_pypdf) and pages_pypdf[i]:
            if len(pages_pypdf[i]) > len(text):
                text = pages_pypdf[i]

        if len(text) < PAGE_MIN_TEXT_CHARS:
            # single-page OCR fallback
            try:
                images = convert_from_path(
                    str(path), dpi=OCR_DPI, first_page=i + 1, last_page=i + 1
                )
                if images:
                    img = images[0]
                    if not isinstance(img, Image.Image):
                        img = Image.fromarray(img)
                    ocr_txt = pytesseract.image_to_string(img, lang=OCR_LANG) or ""
                    if len(ocr_txt) > len(text):
                        text = ocr_txt
            except Exception:  # pylint: disable=broad-exception-caught
                # OCR failure is non-critical; keep best text so far.
                pass

        text = (text or "").strip()
        if text:
            pages.append((i + 1, text))

    return pages
