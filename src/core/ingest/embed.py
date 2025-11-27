"""Embedding utilities with simple CUDA OOM backoff."""

from __future__ import annotations

from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_DEVICE, EMBED_DTYPE


def pick_device_kwargs() -> Dict[str, Any]:
    """Return device/model_kwargs for SentenceTransformer based on env settings."""
    device = EMBED_DEVICE
    if device == "auto":
        try:
            import torch  # type: ignore  # pylint: disable=import-outside-toplevel

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pylint: disable=broad-exception-caught
            device = "cpu"

    dtype = EMBED_DTYPE.lower()
    if dtype not in ("fp16", "fp32"):
        dtype = "fp16"

    model_kwargs: Dict[str, Any] = {}
    if dtype == "fp16" and device == "cuda":
        # SentenceTransformers expects torch dtype; we pass string to avoid hard torch dep here.
        model_kwargs["torch_dtype"] = "float16"

    return {"device": device, "model_kwargs": model_kwargs}


def encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_base: int = 128,
    normalize: bool = True,
) -> np.ndarray:
    """Encode texts with simple batch-size backoff on CUDA OOM."""
    bsz = max(4, int(batch_base))
    while True:
        try:
            embeddings = model.encode(
                texts,
                batch_size=bsz,
                show_progress_bar=False,
                normalize_embeddings=normalize,
            )
            embeddings = np.asarray(embeddings, dtype="float32")
            print(
                f"[embed] success: n={len(texts)} dim={embeddings.shape[1]} batch={bsz}"
            )
            return embeddings
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "cuda" in msg and "out of memory" in msg and bsz > 8:
                bsz = max(8, bsz // 2)
                print(f"[embed] OOM, backoff batch -> {bsz}")
                continue
            raise
