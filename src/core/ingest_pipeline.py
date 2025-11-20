# src/core/ingest_pipeline.py
from __future__ import annotations

import os
import json
import pickle
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ---- FAISS (optional GPU) detection ----
HAVE_FAISS = True
try:
    import faiss  # type: ignore

    try:
        from faiss import (
            StandardGpuResources,
            index_cpu_to_gpu,
            index_gpu_to_cpu,
        )  # type: ignore

        HAVE_FAISS_GPU = True
    except Exception:
        HAVE_FAISS_GPU = False
except Exception:
    HAVE_FAISS = False
    HAVE_FAISS_GPU = False
    faiss = None  # type: ignore

# ---- local loaders ----
from .loaders import (
    read_text_file,
    simple_markdown_loader,
    pdf_pages_fitz,
    pdf_pages_pypdf,
    pdf_pages_ocr,
)

# ---- new chunkers ----
from .chunkers.chunk_utils import (
    classify_doc_type,
    load_docx_structured,
)
from .chunkers.chunk_academic import (
    chunk_academic,
    chunk_academic_docx,
)
from .chunkers.chunk_simple import chunk_simple

load_dotenv()

# ===================== Paths (absolute) =====================
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR") or (BASE_DIR / "data" / "raw"))
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))
PROC_DIR = Path(os.getenv("PROC_DIR") or (BASE_DIR / "data" / "processed"))
STORE_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ===================== Config =====================
EMBED_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH_BASE = int(os.getenv("EMBED_BATCH_BASE", "128"))
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "auto")  # auto|cuda|cpu
EMBED_DTYPE = os.getenv("EMBED_DTYPE", "fp16")  # fp16|fp32

CHAR_CHUNK_SIZE = int(os.getenv("CHAR_CHUNK_SIZE", "4000"))
CHAR_CHUNK_OVERLAP = int(os.getenv("CHAR_CHUNK_OVERLAP", "600"))

PDF_MIN_TEXT_CHARS = int(os.getenv("PDF_MIN_TEXT_CHARS", "500"))
PAGE_MIN_TEXT_CHARS = int(os.getenv("PAGE_MIN_TEXT_CHARS", "120"))
OCR_LANG = os.getenv("OCR_LANG", "eng+ind")
OCR_DPI = int(os.getenv("OCR_DPI", "300"))

MANIFEST_PATH = PROC_DIR / "manifest.json"

# ---- MinHash dedup params ----
MINHASH_PERM = int(os.getenv("MINHASH_PERM", "64"))
MINHASH_BANDS = int(os.getenv("MINHASH_BANDS", "8"))
MINHASH_THRESHOLD = float(os.getenv("MINHASH_THRESH", "0.82"))
SHINGLE_N = int(os.getenv("MINHASH_SHINGLE_N", "5"))

# ---- Gates ----
FAISS_PQ_MIN_CHUNKS_DEFAULT = int(os.getenv("FAISS_PQ_MIN_CHUNKS", "8000"))
FAISS_IVF_MIN_CHUNKS_DEFAULT = int(os.getenv("FAISS_IVF_MIN_CHUNKS", "1000"))


# ===================== Helpers =====================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"files": {}}


def _save_manifest(m: Dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(DATA_DIR))
    except Exception:
        return str(p)


# ===================== Extract & chunk per file =====================
def _extract_text_pages(path: Path) -> List[Tuple[int, str]]:
    """
    Return list of (page_num, text). For non-PDF, page_num=0.

    Untuk DOCX, kita tidak gunakan lagi di sini (DOCX di-handle terpisah di _chunk_file),
    jadi branch DOCX bisa dibiarkan kosong atau return [].
    """
    ext = path.suffix.lower()

    # ---------- Non-PDF ----------
    if ext == ".md":
        t = simple_markdown_loader(path)
        return [(0, t)] if t else []
    if ext in [".txt", ".log", ".csv", ".rst"]:
        t = read_text_file(path)
        return [(0, t)] if t else []
    if ext == ".docx":
        # DOCX sekarang di-handle oleh load_docx_structured di _chunk_file
        return []

    # ---------- Other non-PDF ----------
    if ext != ".pdf":
        return []

    # ---------- PDF: multi-backend ----------
    def _normalize_page_list(raw_list):
        out: List[str] = []
        for item in raw_list or []:
            if isinstance(item, tuple) and len(item) >= 2:
                out.append(str(item[1] or ""))
            else:
                out.append(str(item or ""))
        return out

    pages_fitz_raw = pdf_pages_fitz(path)
    pages_pypdf_raw = pdf_pages_pypdf(path)

    pages_fitz = _normalize_page_list(pages_fitz_raw)
    pages_pypdf = _normalize_page_list(pages_pypdf_raw)

    pages: List[Tuple[int, str]] = []

    max_pages = max(len(pages_fitz), len(pages_pypdf))
    if max_pages == 0:
        ocr_all = pdf_pages_ocr(path, dpi=OCR_DPI, lang=OCR_LANG)
        return [(i + 1, p) for i, p in enumerate(ocr_all) if p]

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
                from pdf2image import convert_from_path
                from PIL import Image
                import pytesseract

                imgs = convert_from_path(
                    str(path), dpi=OCR_DPI, first_page=i + 1, last_page=i + 1
                )
                if imgs:
                    img = imgs[0]
                    if not isinstance(img, Image.Image):
                        img = Image.fromarray(img)
                    ocr_txt = pytesseract.image_to_string(img, lang=OCR_LANG) or ""
                    if len(ocr_txt) > len(text):
                        text = ocr_txt
            except Exception:
                pass

        text = (text or "").strip()
        if text:
            pages.append((i + 1, text))

    return pages


def _assign_pages_to_metas(
    metas: List[Dict[str, Any]],
    page_spans: List[Dict[str, int]],
) -> List[Dict[str, Any]]:
    """
    Map char_start/char_end -> nomor halaman berdasarkan page_spans.
    page_spans: [{"page": int, "start": int, "end": int}, ...]
    """
    if not metas or not page_spans:
        return metas

    for m in metas:
        s = m.get("char_start")
        e = m.get("char_end")
        if s is None or e is None:
            continue

        best_page = None
        best_overlap = 0

        for ps in page_spans:
            os_ = max(s, ps["start"])
            oe_ = min(e, ps["end"])
            overlap = oe_ - os_
            if overlap > best_overlap:
                best_overlap = overlap
                best_page = ps["page"]

        if best_page is not None:
            m["page"] = best_page

    return metas


def _chunk_file(path: Path):
    """
    Entry-point chunking per file.

    - DOCX: pakai loader terstruktur + chunk_academic_docx (kalau academic)
    - Selain DOCX: ekstrak per halaman, gabung, klasifikasi doc_type,
      lalu pakai chunk_academic / chunk_simple.
    """
    ext = path.suffix.lower()

    # ---------- DOCX: pakai python-docx structured blocks ----------
    if ext == ".docx":
        try:
            blocks = load_docx_structured(path)
        except Exception as e:
            print(f"[chunk_debug] failed load_docx_structured for {_rel(path)}: {e}")
            return [], []

        if not blocks:
            return [], []

        para_text = "\n\n".join(
            b["text"] for b in blocks if b.get("type") == "paragraph" and b.get("text")
        )

        doc_type = classify_doc_type(para_text, path)
        print(f"[chunk_debug] {_rel(path)} (DOCX) -> doc_type={doc_type}")

        if doc_type == "academic":
            chunks, metas = chunk_academic_docx(path, blocks, doc_type=doc_type)
        else:
            chunks, metas = chunk_simple(path, para_text, doc_type=doc_type)

        if len(chunks) != len(metas):
            print(
                f"[chunk_debug] length mismatch for {_rel(path)} (DOCX): "
                f"chunks={len(chunks)} metas={len(metas)}"
            )

        print(f"[chunk_debug] {_rel(path)} (DOCX) -> n_chunks={len(chunks)}")
        return chunks, metas

    # ---------- Non-DOCX: PDF, TXT, dll ----------
    pages = _extract_text_pages(path)
    if not pages:
        return [], []

    full_text_parts: List[str] = []
    page_spans: List[Dict[str, int]] = []
    cursor = 0

    for page_num, t in pages:
        if not t:
            continue
        t_str = t or ""
        start = cursor
        full_text_parts.append(t_str)
        end = start + len(t_str)
        page_spans.append(
            {
                "page": page_num if page_num is not None else 1,
                "start": start,
                "end": end,
            }
        )
        cursor = end + 2  # simulasi "\n\n" antar halaman

    if not full_text_parts:
        return [], []

    full_text = "\n\n".join(full_text_parts)

    doc_type = classify_doc_type(full_text, path)

    if doc_type == "academic":
        chunks, metas = chunk_academic(path, full_text, doc_type=doc_type)
    else:
        chunks, metas = chunk_simple(path, full_text, doc_type=doc_type)

    metas = _assign_pages_to_metas(metas, page_spans)

    if len(chunks) != len(metas):
        print(
            f"[chunk_debug] length mismatch for {_rel(path)}: "
            f"chunks={len(chunks)} metas={len(metas)}"
        )

    print(f"[chunk_debug] {_rel(path)} -> n_chunks={len(chunks)} doc_type={doc_type}")
    return chunks, metas


# ===================== Cache I/O =====================
def _cache_dir_for_hash(h: str) -> Path:
    return PROC_DIR / "cache" / h[:2] / h[2:4] / h


def _write_cache(h: str, chunks: List[str], metas: List[dict], emb: np.ndarray) -> None:
    cdir = _cache_dir_for_hash(h)
    cdir.mkdir(parents=True, exist_ok=True)
    np.save(cdir / "emb.npy", emb.astype("float32"))
    with open(cdir / "data.pkl", "wb") as f:
        pickle.dump({"chunks": chunks, "metas": metas}, f)


def _read_cache(h: str):
    cdir = _cache_dir_for_hash(h)
    emb_p, dat_p = cdir / "emb.npy", cdir / "data.pkl"
    if not emb_p.exists() or not dat_p.exists():
        return None
    emb = np.load(emb_p).astype("float32")
    data = pickle.load(open(dat_p, "rb"))
    return emb, data["chunks"], data["metas"]


# ===================== Embedding with OOM backoff =====================
def _pick_device_kwargs():
    device = EMBED_DEVICE
    if device == "auto":
        try:
            import torch  # noqa

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    dtype = EMBED_DTYPE.lower()
    if dtype not in ("fp16", "fp32"):
        dtype = "fp16"
    model_kwargs = {}
    if dtype == "fp16" and device == "cuda":
        model_kwargs["torch_dtype"] = "float16"
    return {"device": device, "model_kwargs": model_kwargs}


def _encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_base: int = 128,
    normalize: bool = True,
) -> np.ndarray:
    """Encode with simple batch backoff on CUDA OOM."""
    bsz = max(4, int(batch_base))
    while True:
        try:
            embs = model.encode(
                texts,
                batch_size=bsz,
                show_progress_bar=False,
                normalize_embeddings=normalize,
            )
            embs = np.asarray(embs, dtype="float32")
            print(f"[embed] success: n={len(texts)} dim={embs.shape[1]} batch={bsz}")
            return embs
        except RuntimeError as e:
            msg = str(e).lower()
            if "cuda" in msg and "out of memory" in msg and bsz > 8:
                bsz = max(8, bsz // 2)
                print(f"[embed] OOM, backoff batch -> {bsz}")
                continue
            raise


# ===================== MinHash de-dup =====================
_WORD_RE = __import__("re").compile(r"[A-Za-z0-9]+")


def _tok(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="ignore")
    elif not isinstance(text, str):
        text = str(text) if text is not None else ""

    if not text:
        return []

    return [t.lower() for t in _WORD_RE.findall(text)]


def _shingles(tokens: List[str], n: int) -> List[int]:
    if n <= 1:
        return [hash(t) & 0xFFFFFFFF for t in tokens]
    if len(tokens) < n:
        return [hash(" ".join(tokens)) & 0xFFFFFFFF]
    out = []
    for i in range(len(tokens) - n + 1):
        out.append(hash(" ".join(tokens[i : i + n])) & 0xFFFFFFFF)
    return out


def _minhash_signature(shingle_hashes: List[int], seeds: np.ndarray) -> np.ndarray:
    if not shingle_hashes:
        return np.full(len(seeds), np.uint32(2**32 - 1), dtype=np.uint32)
    arr = np.asarray(shingle_hashes, dtype=np.uint32)
    sig = np.empty(len(seeds), dtype=np.uint32)
    for i, s in enumerate(seeds):
        sig[i] = np.min(arr ^ s)
    return sig


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / (union + 1e-9)


def _dedup_minhash(
    chunks: List[str],
    metas: List[dict],
    emb: np.ndarray,
    threshold: float = MINHASH_THRESHOLD,
    num_perm: int = MINHASH_PERM,
    bands: int = MINHASH_BANDS,
    shingle_n: int = SHINGLE_N,
) -> Tuple[np.ndarray, List[str], List[dict], Dict[str, Any]]:
    """
    LSH MinHash dedup: token -> shingles -> minhash -> banding -> verify Jaccard.
    Returns: (emb_pruned, chunks_pruned, metas_pruned, stats)
    """
    n = len(chunks)
    if n == 0:
        return (
            emb,
            chunks,
            metas,
            {"dedup_skipped_total": 0, "dedup_skipped_by_file": {}},
        )

    num_perm = max(16, int(num_perm))
    bands = max(1, int(bands))
    rows = max(1, num_perm // bands)
    P = bands * rows
    if P != num_perm:
        num_perm = P
        print(f"[dedup] adjust num_perm -> {num_perm} (bands={bands}, rows={rows})")

    rng = np.random.default_rng(42)
    seeds = rng.integers(1, 2**31 - 1, size=num_perm, dtype=np.uint32)

    sigs = np.zeros((n, num_perm), dtype=np.uint32)
    token_sets: List[set] = []
    for i, txt in enumerate(chunks):
        toks = _tok(txt)
        sh = _shingles(toks, shingle_n)
        sigs[i] = _minhash_signature(sh, seeds)
        token_sets.append(set(sh))

    band_buckets: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        sig = sigs[i]
        for b in range(bands):
            key = (b, hash(bytes(sig[b * rows : (b + 1) * rows])) & 0xFFFFFFFF)
            band_buckets.setdefault(key, []).append(i)

    candidates: set[Tuple[int, int]] = set()
    for ids in band_buckets.values():
        if len(ids) < 2:
            continue
        ids_sorted = sorted(ids)
        for a in range(len(ids_sorted)):
            for b in range(a + 1, len(ids_sorted)):
                i, j = ids_sorted[a], ids_sorted[b]
                candidates.add((i, j))

    print(
        f"[dedup] candidates ~ {len(candidates)} from n={n}, bands={bands}, rows={rows}"
    )

    keep = np.ones(n, dtype=bool)
    skipped_by_file: Dict[str, int] = {}
    dropped = 0

    for i, j in candidates:
        if not keep[i] or not keep[j]:
            continue
        s = _jaccard(token_sets[i], token_sets[j])
        if s >= threshold:
            drop = j if len(chunks[j]) <= len(chunks[i]) else i
            keep[drop] = False
            src = metas[drop].get("source", "unknown")
            skipped_by_file[src] = skipped_by_file.get(src, 0) + 1
            dropped += 1

    emb_pruned = emb[keep]
    chunks_pruned = [c for k, c in enumerate(chunks) if keep[k]]
    metas_pruned = [m for k, m in enumerate(metas) if keep[k]]

    print(
        f"[dedup] kept={len(chunks_pruned)} dropped={dropped} "
        f"(threshold={threshold}, num_perm={num_perm}, bands={bands}, rows={rows})"
    )

    return (
        emb_pruned,
        chunks_pruned,
        metas_pruned,
        {
            "dedup_skipped_total": int(dropped),
            "dedup_skipped_by_file": skipped_by_file,
        },
    )


# ===================== FAISS write helpers =====================
def _ensure_dir_writable(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    testfile = p.parent / ".write_test.__tmp__"
    try:
        with open(testfile, "wb") as f:
            f.write(b"ok")
        testfile.unlink(missing_ok=True)
    except Exception as e:
        raise RuntimeError(f"STORE_DIR not writable: {p.parent} ({e})")


def _cpu_index(idx):
    if HAVE_FAISS and hasattr(faiss, "index_gpu_to_cpu"):
        try:
            return faiss.index_gpu_to_cpu(idx)  # type: ignore
        except Exception:
            pass
    return idx


def _atomic_write_index(idx, out_path: Path):
    _ensure_dir_writable(out_path)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        idx_cpu = _cpu_index(idx)
        faiss.write_index(idx_cpu, str(tmp))  # type: ignore
        tmp.replace(out_path)
        print(f"[faiss] wrote index atomically -> {out_path}")
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


# ===================== Build / Clear =====================
def build_index(
    incremental: bool = True,
    progress_cb=None,
    faiss_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuild FAISS index (incremental).
    Menulis meta.pkl meski tanpa FAISS agar BM25/LLM-only tetap jalan.
    """
    if isinstance(faiss_overrides, dict):
        for k, v in faiss_overrides.items():
            os.environ[str(k)] = str(v)

    pq_min_gate = int(
        os.getenv("FAISS_PQ_MIN_CHUNKS", str(FAISS_PQ_MIN_CHUNKS_DEFAULT))
    )
    ivf_min_gate = int(
        os.getenv("FAISS_IVF_MIN_CHUNKS", str(FAISS_IVF_MIN_CHUNKS_DEFAULT))
    )
    force_type = os.getenv("FAISS_FORCE_TYPE", "0") == "1"

    print(f"[paths] BASE_DIR={BASE_DIR}")
    print(f"[paths] DATA_DIR={DATA_DIR} exists={DATA_DIR.exists()}")
    print(
        f"[paths] STORE_DIR={STORE_DIR} exists={STORE_DIR.exists()} is_dir={STORE_DIR.is_dir()}"
    )
    print(
        f"[config] EMBED_MODEL={EMBED_MODEL_NAME} device={EMBED_DEVICE} dtype={EMBED_DTYPE} base_batch={EMBED_BATCH_BASE}"
    )

    manifest = _load_manifest()
    files_now = sorted([p for p in DATA_DIR.rglob("*") if p.is_file()])
    total = len(files_now)
    print(f"[ingest] files found={total}")

    rel_now = set(_rel(p) for p in files_now)
    rel_old = set(manifest["files"].keys())
    deleted = list(rel_old - rel_now)
    if deleted:
        print(f"[manifest] drop deleted entries: {deleted}")
    for relp in deleted:
        manifest["files"].pop(relp, None)

    device_kwargs = _pick_device_kwargs()
    model = SentenceTransformer(EMBED_MODEL_NAME, **device_kwargs)

    all_embs: List[np.ndarray] = []
    all_chunks: List[str] = []
    all_metas: List[dict] = []
    reused_files, reembedded_files, per_file = [], [], []

    def report(i, action, relp):
        if progress_cb:
            try:
                progress_cb(i, total, {"path": relp, "action": action})
            except Exception:
                pass
        per_file.append({"path": relp, "action": action})

    for idx, path in enumerate(files_now, start=1):
        relp = _rel(path)
        h = _sha256_file(path)
        old = manifest["files"].get(relp)
        used_cache = False

        if incremental and old and old.get("hash") == h:
            cached = _read_cache(h)
            if cached:
                emb, chunks, metas = cached
                all_embs.append(emb)
                all_chunks.extend(chunks)
                all_metas.extend(metas)
                reused_files.append(relp)
                used_cache = True
                report(idx, "reused", relp)

        if not used_cache:
            chunks, metas = _chunk_file(path)
            if chunks:
                emb = _encode_texts(
                    model, chunks, batch_base=EMBED_BATCH_BASE, normalize=True
                )
                _write_cache(h, chunks, metas, emb)
                all_embs.append(emb)
                all_chunks.extend(chunks)
                all_metas.extend(metas)
                manifest["files"][relp] = {
                    "hash": h,
                    "n_chunks": len(chunks),
                    "dim": int(emb.shape[1]),
                    "cache_dir": str(_cache_dir_for_hash(h)),
                }
                reembedded_files.append(relp)
                report(idx, "reembedded", relp)
            else:
                manifest["files"].pop(relp, None)
                report(idx, "skipped_empty", relp)

    _save_manifest(manifest)

    if len(all_embs) == 0:
        for f in ["faiss.index", "meta.pkl", "faiss_params.json"]:
            p = STORE_DIR / f
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        print("[build] no documents → cleared store artifacts")
        return {
            "n_docs": 0,
            "n_chunks": 0,
            "dim": 0,
            "store_dir": str(STORE_DIR),
            "reused": reused_files,
            "reembedded": reembedded_files,
            "per_file": per_file,
            "cleared": True,
        }

    emb_all = np.concatenate(all_embs, axis=0)
    chunks_all = list(all_chunks)
    metas_all = list(all_metas)
    print(f"[build] pre-dedup: chunks={len(chunks_all)} dim={emb_all.shape[1]}")

    emb_all, chunks_all, metas_all, dd_stats = _dedup_minhash(
        chunks_all,
        metas_all,
        emb_all,
        threshold=MINHASH_THRESHOLD,
        num_perm=MINHASH_PERM,
        bands=MINHASH_BANDS,
        shingle_n=SHINGLE_N,
    )
    print(
        f"[build] post-dedup: chunks={len(chunks_all)} kept={len(chunks_all)} dim={emb_all.shape[1]}"
    )

    # Filter out front-matter sebelum index FAISS (kalau mau).
    if metas_all:
        keep_mask = []
        dropped_fm = 0
        for m in metas_all:
            is_fm = bool(m.get("is_front_matter"))
            if is_fm:
                keep_mask.append(False)
                dropped_fm += 1
            else:
                keep_mask.append(True)
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if not keep_mask.all():
            before = len(chunks_all)
            emb_all = emb_all[keep_mask]
            chunks_all = [c for i, c in enumerate(chunks_all) if keep_mask[i]]
            metas_all = [m for i, m in enumerate(metas_all) if keep_mask[i]]
            print(
                f"[build] filtered front-matter: removed={dropped_fm} kept={len(chunks_all)} from={before}"
            )

    dedup_by_file = dd_stats.get("dedup_skipped_by_file", {})
    for it in per_file:
        it["dedup_skipped"] = int(dedup_by_file.get(it["path"], 0))

    with open(STORE_DIR / "meta.pkl", "wb") as f:
        pickle.dump({"metas": metas_all, "chunks": chunks_all}, f)
    print(f"[store] wrote meta.pkl → {STORE_DIR / 'meta.pkl'}")

    if not HAVE_FAISS:
        params = {
            "type_requested": os.getenv("FAISS_TYPE", "auto"),
            "type_final": "none",
            "n_total": int(len(chunks_all)),
            "dim": int(emb_all.shape[1]),
            "reason": "faiss_not_available",
        }
        (STORE_DIR / "faiss_params.json").write_text(
            json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[faiss] FAISS not available. Skipping index build.")
        return {
            "n_docs": len({m["source"] for m in metas_all}),
            "n_chunks": len(chunks_all),
            "dim": int(emb_all.shape[1]),
            "store_dir": str(STORE_DIR),
            "reused": reused_files,
            "reembedded": reembedded_files,
            "per_file": per_file,
            "cleared": False,
            **dd_stats,
        }

    dim = emb_all.shape[1]
    n_total = len(chunks_all)
    type_req = (os.getenv("FAISS_TYPE", "auto") or "auto").lower()

    print(
        f"[faiss] requested type={type_req} n_total={n_total} dim={dim} HAVE_GPU={HAVE_FAISS_GPU} force_type={force_type}"
    )

    params: Dict[str, Any] = {
        "type_requested": type_req,
        "n_total": int(n_total),
        "dim": int(dim),
    }
    index = None

    def clamp_nlist(desired: int, n: int) -> int:
        if n <= 0:
            return max(1, int(desired))
        hard = min(int(desired), int(n))
        soft = max(1, int(n // 39))
        return hard if n >= 200000 else max(1, min(hard, soft))

    def clamp_nprobe(desired: int, nlist_eff: int) -> int:
        return max(1, min(int(desired), max(1, int(nlist_eff))))

    if type_req == "auto":
        if n_total < 8000:
            type_use = "flat"
        elif n_total < 50000:
            type_use = "ivf"
        else:
            type_use = "ivf_pq"
        print(f"[faiss] auto-chosen type={type_use}")
    else:
        type_use = type_req

    try:
        if type_use == "hnsw":
            M = int(os.getenv("HNSW_M", "32"))
            efC = int(os.getenv("HNSW_EFCONSTRUCT", "200"))
            index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = efC
            index.add(emb_all)
            params.update({"type_final": "hnsw", "M": M, "efConstruction": efC})

        elif type_use in ("ivf", "ivf_flat"):
            if not force_type and n_total < ivf_min_gate:
                index = faiss.IndexFlatIP(dim)
                index.add(emb_all)
                params.update(
                    {
                        "type_final": "flat",
                        "reason": f"fallback(flat; n_chunks={n_total} < FAISS_IVF_MIN_CHUNKS={ivf_min_gate})",
                    }
                )
            else:
                desired = int(os.getenv("IVF_NLIST", "4096"))
                nlist_eff = clamp_nlist(desired, n_total)
                nprobe = clamp_nprobe(
                    int(os.getenv("IVF_NPROBE", os.getenv("IVFPQ_NPROBE", "32"))),
                    nlist_eff,
                )
                quant = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFFlat(
                    quant, dim, nlist_eff, faiss.METRIC_INNER_PRODUCT
                )
                if not index.is_trained:
                    print(f"[faiss] training IVF with n_total={n_total}")
                    index.train(emb_all)
                index.add(emb_all)
                params.update(
                    {"type_final": "ivf", "nlist": nlist_eff, "nprobe": nprobe}
                )

        elif type_use == "ivf_pq":
            if not force_type and n_total < pq_min_gate:
                index = faiss.IndexFlatIP(dim)
                index.add(emb_all)
                params.update(
                    {
                        "type_final": "flat",
                        "reason": f"fallback(flat; n_chunks={n_total} < FAISS_PQ_MIN_CHUNKS={pq_min_gate})",
                    }
                )
            else:
                desired = int(os.getenv("IVFPQ_NLIST", os.getenv("IVF_NLIST", "4096")))
                nlist_eff = clamp_nlist(desired, n_total)
                nprobe = clamp_nprobe(
                    int(os.getenv("IVFPQ_NPROBE", os.getenv("IVF_NPROBE", "32"))),
                    nlist_eff,
                )
                m = int(os.getenv("IVFPQ_M", "64"))
                nbits = int(os.getenv("IVFPQ_BITS", "8"))
                quant = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFPQ(
                    quant, dim, nlist_eff, m, nbits, faiss.METRIC_INNER_PRODUCT
                )
                if not index.is_trained:
                    print(f"[faiss] training IVFPQ with n_total={n_total}")
                    index.train(emb_all)
                index.add(emb_all)
                params.update(
                    {
                        "type_final": "ivf_pq",
                        "nlist": nlist_eff,
                        "nprobe": nprobe,
                        "pq_m": m,
                        "pq_bits": nbits,
                    }
                )

        else:
            index = faiss.IndexFlatIP(dim)
            index.add(emb_all)
            params.update({"type_final": "flat"})

        use_gpu_build = os.getenv("FAISS_USE_GPU", "0") == "1"
        dev_id = int(os.getenv("FAISS_DEVICE", "0"))
        if use_gpu_build and HAVE_FAISS_GPU and index is not None:
            try:
                res = StandardGpuResources()
                print(f"[faiss] moving index to GPU device={dev_id} for build/add")
                index = index_cpu_to_gpu(res, dev_id, index)
                params["gpu_build"] = {"device": dev_id}
            except Exception as ge:
                print(f"[faiss][gpu] build transfer failed → stay CPU: {ge}")

    except Exception as build_e:
        print(f"[faiss] build error, fallback to FLAT. reason={build_e}")
        index = faiss.IndexFlatIP(dim)
        index.add(emb_all)
        params.update(
            {"type_final": "flat", "reason": f"fallback(flat; build_error={build_e})"}
        )

    index_path = STORE_DIR / "faiss.index"
    print(
        json.dumps(
            {
                "write_target": str(index_path),
                "store_exists": STORE_DIR.exists(),
                "store_is_dir": STORE_DIR.is_dir(),
                "cwd": os.getcwd(),
                **params,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    try:
        _atomic_write_index(index, index_path)
    except Exception as e:
        print(f"[faiss] write_index error → final FLAT fallback: {e}")
        try:
            idx_flat = faiss.IndexFlatIP(dim)
            idx_flat.add(emb_all)
            params.update(
                {"type_final": "flat", "reason": f"fallback(flat; write_error={e})"}
            )
            _atomic_write_index(idx_flat, index_path)
        except Exception as e2:
            raise RuntimeError(
                f"Failed to write FAISS index to {index_path} "
                f"(first error: {e}; second error: {e2}). "
                f"Check STORE_DIR permissions or other processes using the file."
            )

    (STORE_DIR / "faiss_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[store] wrote faiss_params.json → {STORE_DIR / 'faiss_params.json'}")

    return {
        "n_docs": len({m["source"] for m in metas_all}),
        "n_chunks": len(chunks_all),
        "dim": int(dim),
        "store_dir": str(STORE_DIR),
        "reused": reused_files,
        "reembedded": reembedded_files,
        "per_file": per_file,
        "cleared": False,
        **dd_stats,
    }


def clear_cache(remove_manifest: bool = False) -> Dict[str, int]:
    cache_root = PROC_DIR / "cache"
    removed = 0
    if cache_root.exists():
        for p in cache_root.rglob("*"):
            try:
                if p.is_file():
                    p.unlink()
                    removed += 1
            except Exception:
                pass
        for p in sorted(cache_root.rglob("*"), reverse=True):
            if p.is_dir():
                try:
                    p.rmdir()
                except Exception:
                    pass

    if remove_manifest and MANIFEST_PATH.exists():
        try:
            MANIFEST_PATH.unlink()
        except Exception:
            pass

    print(f"[cache] cleared files={removed} removed_manifest={int(remove_manifest)}")
    return {
        "removed_files": removed,
        "manifest_removed": int(remove_manifest),
    }
