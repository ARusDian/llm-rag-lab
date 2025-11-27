"""MinHash + LSH-based deduplication for text chunks."""

from __future__ import annotations

from typing import List, Dict, Any, Tuple, Set

import numpy as np

from .config import (
    MINHASH_PERM,
    MINHASH_BANDS,
    MINHASH_THRESHOLD,
    SHINGLE_N,
)

_WORD_RE = __import__("re").compile(r"[A-Za-z0-9]+")


def _tok(text) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="ignore")
    elif not isinstance(text, str):
        text = str(text) if text is not None else ""

    if not text:
        return []

    return [token.lower() for token in _WORD_RE.findall(text)]


def _shingles(tokens: List[str], n: int) -> List[int]:
    """Build n-gram shingles and hash them to 32-bit ints."""
    if n <= 1:
        return [hash(token) & 0xFFFFFFFF for token in tokens]
    if len(tokens) < n:
        return [hash(" ".join(tokens)) & 0xFFFFFFFF]

    out: List[int] = []
    for i in range(len(tokens) - n + 1):
        out.append(hash(" ".join(tokens[i : i + n])) & 0xFFFFFFFF)
    return out


def _minhash_signature(shingle_hashes: List[int], seeds: np.ndarray) -> np.ndarray:
    """Compute MinHash signature for a set of shingle hashes."""
    if not shingle_hashes:
        return np.full(len(seeds), np.uint32(2**32 - 1), dtype=np.uint32)
    arr = np.asarray(shingle_hashes, dtype=np.uint32)
    sig = np.empty(len(seeds), dtype=np.uint32)
    for i, seed in enumerate(seeds):
        sig[i] = np.min(arr ^ seed)
    return sig


def _jaccard(a: Set[int], b: Set[int]) -> float:
    """Jaccard similarity between two int sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / (union + 1e-9)


def dedup_minhash(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    chunks: List[str],
    metas: List[dict],
    embeddings: np.ndarray,
    threshold: float = MINHASH_THRESHOLD,
    num_perm: int = MINHASH_PERM,
    bands: int = MINHASH_BANDS,
    shingle_n: int = SHINGLE_N,
) -> Tuple[np.ndarray, List[str], List[dict], Dict[str, Any]]:
    """
    LSH MinHash dedup: token -> shingles -> minhash -> bands -> verify Jaccard.

    Returns:
        (emb_pruned, chunks_pruned, metas_pruned, stats_dict)
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements

    n = len(chunks)
    if n == 0:
        return (
            embeddings,
            chunks,
            metas,
            {"dedup_skipped_total": 0, "dedup_skipped_by_file": {}},
        )

    num_perm = max(16, int(num_perm))
    bands = max(1, int(bands))
    rows = max(1, num_perm // bands)
    prod = bands * rows
    if prod != num_perm:
        num_perm = prod
        print(f"[dedup] adjust num_perm -> {num_perm} (bands={bands}, rows={rows})")

    rng = np.random.default_rng(42)
    seeds = rng.integers(1, 2**31 - 1, size=num_perm, dtype=np.uint32)

    sigs = np.zeros((n, num_perm), dtype=np.uint32)
    token_sets: List[set[int]] = []
    for i, txt in enumerate(chunks):
        tokens = _tok(txt)
        shingle_hashes = _shingles(tokens, shingle_n)
        sigs[i] = _minhash_signature(shingle_hashes, seeds)
        token_sets.append(set(shingle_hashes))

    band_buckets: Dict[Tuple[int, int], List[int]] = {}
    for i, sig in enumerate(sigs):
        for band_idx in range(bands):
            key = (
                band_idx,
                hash(bytes(sig[band_idx * rows : (band_idx + 1) * rows])) & 0xFFFFFFFF,
            )
            band_buckets.setdefault(key, []).append(i)

    candidates: set[Tuple[int, int]] = set()
    for ids in band_buckets.values():
        if len(ids) < 2:
            continue
        ids_sorted = sorted(ids)
        for i_idx, left in enumerate(ids_sorted):
            for right in ids_sorted[i_idx + 1 :]:
                candidates.add((left, right))

    print(
        f"[dedup] candidates ~ {len(candidates)} from n={n}, "
        f"bands={bands}, rows={rows}"
    )

    keep = np.ones(n, dtype=bool)
    skipped_by_file: Dict[str, int] = {}
    dropped = 0

    for left, right in candidates:
        if not keep[left] or not keep[right]:
            continue
        score = _jaccard(token_sets[left], token_sets[right])
        if score >= threshold:
            drop_idx = right if len(chunks[right]) <= len(chunks[left]) else left
            keep[drop_idx] = False
            src = metas[drop_idx].get("source", "unknown")
            skipped_by_file[src] = skipped_by_file.get(src, 0) + 1
            dropped += 1

    emb_pruned = embeddings[keep]
    chunks_pruned = [c for idx, c in enumerate(chunks) if keep[idx]]
    metas_pruned = [m for idx, m in enumerate(metas) if keep[idx]]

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
