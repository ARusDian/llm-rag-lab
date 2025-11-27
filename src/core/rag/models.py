"""Model loading (SentenceTransformer + CrossEncoder) and encoding helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

from .config import (
    EMBED_MODEL_NAME,
    RERANKER_MODEL_NAME,
    EMBED_DEVICE_STR,
    EMBED_DTYPE_STR,
    EMBED_BATCH_BASE,
    TORCH_NUM_THREADS,
)

_emb_model: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None


# ========= Device / dtype helpers =========
def _select_device() -> str:
    """Pilih device untuk embedding: cuda / cpu."""
    if EMBED_DEVICE_STR == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if EMBED_DEVICE_STR == "cpu":
        return "cpu"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


def _select_dtype() -> torch.dtype:
    """Pilih dtype untuk embedding."""
    if EMBED_DTYPE_STR == "fp16" and torch.cuda.is_available():
        return torch.float16
    return torch.float32


# ========= Embedding model =========
def get_embed_model() -> SentenceTransformer:
    """Lazy-load the SentenceTransformer embedding model with safe dtype handling."""
    global _emb_model  # pylint: disable=global-statement

    if _emb_model is not None:
        return _emb_model

    device = _select_device()
    dtype = _select_dtype()

    # Build kwargs in a way that is compatible with older sentence-transformers versions.
    kwargs: Dict[str, Any] = {"device": device}

    if device == "cuda" and dtype == torch.float16:
        try:
            kwargs["torch_dtype"] = torch.float16
            _emb_model = SentenceTransformer(EMBED_MODEL_NAME, **kwargs)
            return _emb_model
        except TypeError:
            # Fallback: remove unsupported argument and load normally.
            kwargs.pop("torch_dtype", None)
            _emb_model = SentenceTransformer(EMBED_MODEL_NAME, **kwargs)
            return _emb_model

    # CPU or float32 path: no special dtype argument needed.
    _emb_model = SentenceTransformer(EMBED_MODEL_NAME, **kwargs)
    return _emb_model


def encode_texts(
    texts: List[str],
    batch_base: int = EMBED_BATCH_BASE,
    normalize: bool = True,
) -> np.ndarray:
    """
    Encode list of texts -> float32 numpy array.

    - Menggunakan batch backoff kalau kena CUDA OOM (turunkan batch size).
    - Normalisasi L2 kalau `normalize=True`.
    """
    model = get_embed_model()

    if not texts:
        dim = model.get_sentence_embedding_dimension()
        return np.zeros((0, dim), dtype="float32")

    device = _select_device()
    dtype = _select_dtype()

    if device == "cpu":
        torch.set_num_threads(TORCH_NUM_THREADS)
    else:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True

    batch_size = max(8, int(batch_base))
    outputs: List[np.ndarray] = []
    idx = 0

    while idx < len(texts):
        end = min(len(texts), idx + batch_size)
        chunk = texts[idx:end]
        try:
            if device == "cuda" and dtype == torch.float16:
                with torch.inference_mode(), torch.amp.autocast("cuda"):
                    vec = model.encode(
                        chunk,
                        batch_size=batch_size,
                        show_progress_bar=False,
                        normalize_embeddings=normalize,
                        convert_to_numpy=True,
                        device=device,
                    )
            else:
                vec = model.encode(
                    chunk,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=normalize,
                    convert_to_numpy=True,
                    device=device,
                )
            outputs.append(vec.astype("float32"))
            idx = end
        except RuntimeError as exc:  # OOM backoff
            msg = str(exc).lower()
            if "cuda" in msg and "out of memory" in msg and batch_size > 8:
                batch_size = max(8, batch_size // 2)
                print(f"[embed] CUDA OOM, backoff batch -> {batch_size}")
            else:
                raise

    return np.vstack(outputs).astype("float32")


# ========= Reranker =========
def get_reranker() -> Optional[CrossEncoder]:
    """
    Lazy-load CrossEncoder reranker.

    Kalau model gagal di-load (misal belum di-download), akan return None
    dan pipeline jatuh ke urutan retrieval awal (tanpa rerank).
    """
    global _reranker  # pylint: disable=global-statement

    if _reranker is None and RERANKER_MODEL_NAME:
        try:
            _reranker = CrossEncoder(RERANKER_MODEL_NAME)
        except Exception:  # pylint: disable=broad-exception-caught
            _reranker = None
    return _reranker
