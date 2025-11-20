# src/core/loaders.py
from pathlib import Path
import re, subprocess
from typing import List, Tuple, Optional


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip()


def read_text_file(path: Path) -> str:
    return _clean(path.read_text(encoding="utf-8", errors="ignore"))


def simple_markdown_loader(path: Path) -> str:
    return read_text_file(path)


# fitz
try:
    import fitz

    HAVE_FITZ = True
except Exception:
    fitz = None
    HAVE_FITZ = False

# pypdf
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from pdf2image import convert_from_path
from PIL import Image
import pytesseract


def pdf_pages_fitz(path: Path) -> List[str]:
    if not HAVE_FITZ:
        return []
    try:
        doc = fitz.open(str(path))
        out = []
        for p in doc:
            try:
                out.append(_clean(p.get_text("text") or ""))
            except Exception:
                out.append("")
        return out
    except Exception:
        return []


def pdf_pages_pypdf(path: Path) -> List[str]:
    if PdfReader is None:
        return []
    try:
        reader = PdfReader(str(path))
    except Exception:
        return []
    pages = []
    for p in reader.pages:
        try:
            pages.append(_clean(p.extract_text() or ""))
        except Exception:
            pages.append("")
    return pages


def pdf_pages_ocr(path: Path, dpi: int = 300, lang: str = "eng+ind") -> List[str]:
    try:
        images = convert_from_path(str(path), dpi=dpi)
    except Exception:
        return []
    out = []
    for img in images:
        try:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            out.append(_clean(pytesseract.image_to_string(img, lang=lang) or ""))
        except Exception:
            out.append("")
    return out


def pdf_pages_pdftotext_cmd(path: Path) -> List[str]:
    try:
        raw = subprocess.check_output(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return [_clean(raw.decode("utf-8", errors="ignore"))]
    except Exception:
        return []


def chunk_text_chars(
    text: str, size: int = 4000, overlap: int = 600
) -> List[Tuple[int, int, str]]:
    chunks, n, start = [], len(text), 0
    while start < n:
        end = min(n, start + size)
        piece = text[start:end]
        chunks.append((start, end, piece))
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks
