"""Intent detection and prompt builders for QA."""

from __future__ import annotations

from typing import Dict, List

import re
from typing import Literal

Intent = Literal["detailed", "example", "short", "balanced"]


def detect_intent(query: str) -> Intent:
    """Heuristic intent detection to adjust answer style (multi-language & advanced)."""
    if not query:
        return "balanced"

    q = query.strip()
    ql = q.lower()

    # --- 1) Basic features ---
    tokens = ql.split()
    num_tokens = len(tokens)
    is_question = q.endswith("?")

    # --- 2) Keyword-based rules (ID + EN) ---

    # Detailed / analytical style
    if re.search(
        r"\b("
        r"abstrak|ringkasan|hasil|kesimpulan|pembahasan|analisis|metodologi|tujuan|"
        r"latar belakang|penjelasan lengkap|uraikan|"
        r"abstract|summary|result|results|conclusion|conclusions|discussion|"
        r"analysis|analytical|methodology|objective|objectives|"
        r"background|in-depth|in depth|detailed explanation|elaborate"
        r")\b",
        ql,
    ):
        return "detailed"

    # Example-focused style
    if re.search(
        r"\b("
        r"contoh|ilustrasi|kasus|aplikasi|studi kasus|"
        r"misalnya|implementasi|"
        r"example|examples|illustration|case study|case studies|"
        r"use case|use-case|application"
        r")\b",
        ql,
    ):
        return "example"

    # Explicit “short / definition” hints
    if re.search(
        r"\b("
        r"apa itu|definisi singkat|jelaskan singkat|"
        r"what is|define|short definition|briefly explain"
        r")\b",
        ql,
    ):
        return "short"

    # WH-questions → usually short, factual answers
    if re.search(
        r"\b("
        r"siapa|kapan|dimana|di mana|sebutkan|berapa|"
        r"who|when|where|list|how many|how much"
        r")\b",
        ql,
    ):
        return "short"

    # --- 3) Structural heuristics (fallback) ---

    # Very short question → likely expecting a short answer
    if is_question and num_tokens <= 8:
        return "short"

    # Long question containing “explain/describe” → more detailed answer
    if (
        re.search(r"\b(jelaskan|uraikan|paparkan|explain|describe)\b", ql)
        and num_tokens >= 12
    ):
        return "detailed"

    # Multiple sentences and long text → tends to be detailed
    if q.count(".") + q.count("!") + q.count("?") >= 2 and num_tokens >= 20:
        return "detailed"

    # Comparative / pros-cons style questions → often require structured explanation
    if re.search(
        r"\b("
        r"bandingkan|perbedaan|persamaan|kelebihan|kekurangan|"
        r"compare|difference|similarities|advantages|disadvantages|pros|cons"
        r")\b",
        ql,
    ):
        return "detailed"

    # --- 4) Default ---
    return "balanced"


def prompt_with_ctx(query: str, contexts: List[Dict]) -> List[Dict[str, str]]:
    """Build chat messages for RAG answer with context."""
    intent = detect_intent(query)
    ctx = "\n\n---\n\n".join(c["chunk"] for c in contexts)
    sys_prompt = (
        "You are a retrieval-augmented assistant. Answer ONLY using the provided "
        "context. If the information is not present, say you don't know. "
        "Always respond in the same language as the user's question."
    )
    styles = {
        "detailed": (
            "Give a comprehensive and structured answer (3–6 paragraphs). "
            "Cover background, goals, methodology, findings, analysis, and "
            "limitations if present."
        ),
        "example": "Explain the concept with 1–2 relevant examples from the context.",
        "short": "Answer briefly and directly to the point.",
        "balanced": "Answer clearly and informatively with good structure.",
    }
    user = (
        f"Document context:\n{ctx}\n\n"
        f"Question: {query}\n\n{styles[intent]}\n"
        "Include [n]-style references that point to the source when relevant."
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]


def prompt_no_ctx(query: str) -> List[Dict[str, str]]:
    """Build chat messages for pure LLM answer (no retrieval)."""
    intent = detect_intent(query)
    styles = {
        "detailed": "Give a comprehensive and structured explanation.",
        "example": "Explain with one or two concrete examples.",
        "short": "Answer briefly and clearly.",
        "balanced": "Answer clearly and informatively.",
    }
    sys_prompt = (
        "You are a general AI assistant. If you are not sure, say that you are not sure. "
        "Always respond in the same language as the user's question."
    )
    user = f"Question: {query}\n{styles[intent]}"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]
