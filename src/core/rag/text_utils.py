"""
Text utilities used across RAG modules:

- Multi-language tokenization via regex + stopwordsiso
- Heading boost (deteksi heading skripsi/paper multi-bahasa)
- MMR utilities + wrapper
- Simple multi-query expansion for dense retrieval
"""

from __future__ import annotations

import re
from typing import List

import numpy as np
import stopwordsiso as stopwords

from .config import EMBED_BATCH_BASE
from .models import encode_texts

# =====================================================
# Stopwords (multi-language via stopwordsiso)
# =====================================================

# Basic set: Indonesian + English (bisa ditambah kalau perlu)
STOPWORDS = set(stopwords.stopwords("id")) | set(stopwords.stopwords("en"))

# =====================================================
# Heading pattern (multi-language, thesis / academic)
# =====================================================

TA_HEADING_PAT = re.compile(
    r"""
    \b(
        # ---------- Indonesian ----------
        bab\s*[ivxlcdm0-9]+ |             # Bab 1, Bab II, Bab iv, dsb.
        pendahuluan |
        latar\s+belakang |
        tinjauan\s+pustaka |
        landasan\s+teori |
        metodologi |
        metode\s+penelitian |
        hasil\s+dan\s+pembahasan |
        hasil\s+penelitian |
        pembahasan |
        diskusi |
        kesimpulan |
        saran |
        ringkasan |
        abstrak |
        kata\s+pengantar |
        daftar\s+isi |
        daftar\s+pustaka |

        # ---------- English ----------
        abstract |
        introduction |
        background |
        related\s+work |
        literature\s+review |
        methodology |
        methods? |
        materials\s+and\s+methods |
        experimental\s+setup |
        results? |
        findings? |
        evaluation |
        analysis |
        discussion |
        limitations? |
        future\s+work |
        conclusions? |
        summary |
        acknowledg(e)?ments? |
        references? |
        bibliography
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# =====================================================
# BM25 tokenization + heading boost
# =====================================================


def tokenize(text: str) -> List[str]:
    """
    Generic tokenization + multilingual stopword filter.

    - Split alphanumeric tokens
    - Lowercase
    - Drop stopwords (ID + EN)
    """
    toks = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    return [t for t in toks if t not in STOPWORDS]


def heading_boost(text: str) -> float:
    """Small extra score untuk chunks yang kelihatan seperti heading skripsi/chapter."""
    return 0.15 if TA_HEADING_PAT.search(text or "") else 0.0


# =====================================================
# MMR utilities
# =====================================================


def mmr(
    query_vec: np.ndarray,
    cand_vecs: np.ndarray,
    top_k: int,
    lambda_mult: float = 0.5,
) -> list[int]:
    """Classic MMR selection (diversity-aware ranking)."""
    if len(cand_vecs) == 0:
        return []

    # query_vec diharapkan 1 x d (dipanggil via reshape(1, -1))
    sim_q = (cand_vecs @ query_vec.T).reshape(-1)
    selected = [int(np.argmax(sim_q))]
    remaining = set(range(len(cand_vecs))) - set(selected)

    while len(selected) < min(top_k, len(cand_vecs)) and remaining:
        # kemiripan kandidat ke dokumen yang sudah terpilih
        sims_to_sel = np.max(
            cand_vecs[list(remaining)] @ cand_vecs[selected].T,
            axis=1,
        )
        mmr_score = (
            lambda_mult * sim_q[list(remaining)] - (1 - lambda_mult) * sims_to_sel
        )
        choose = list(remaining)[int(np.argmax(mmr_score))]
        selected.append(choose)
        remaining.remove(choose)

    return selected


def apply_mmr_indices(
    query_vec: np.ndarray,
    pool_indices: np.ndarray,
    chunks: List[str],
    top_k: int,
) -> np.ndarray:
    """
    MMR wrapper yang dipakai oleh retrieval + inspect:

    - Ambil teks sesuai pool_indices
    - Encode lagi (dense)
    - Jalankan mmr() untuk pilih indeks akhir
    """
    if len(pool_indices) == 0:
        return pool_indices

    docs = [chunks[i] for i in pool_indices]
    doc_vecs = encode_texts(
        docs,
        batch_base=max(32, EMBED_BATCH_BASE // 2),
    )

    picks = mmr(
        query_vec.reshape(1, -1),
        doc_vecs,
        top_k=top_k,
        lambda_mult=0.5,
    )

    return pool_indices[np.array(picks, dtype="int32")]


# =====================================================
# Query expansion (dense multi-query)
# =====================================================


def expand_queries(query: str) -> List[str]:
    """
    Generate a few simple variants for multi-query dense retrieval.

    Contoh:
      "transfer learning" →
        ["transfer learning",
         "transfer learning summary",
         "explain transfer learning",
         "transfer learning definition"]
    """
    base = [query.strip()]
    variants = [
        f"{query} summary",
        f"explain {query}",
        f"{query} definition",
    ]

    seen: set[str] = set()
    out: List[str] = []

    for text in base + variants:
        text = text.strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)

    return out
