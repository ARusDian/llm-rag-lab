"""Intent detection and prompt builders for QA."""

from __future__ import annotations

from typing import Dict, List

import re


def detect_intent(query: str) -> str:
    """Heuristic intent detection to adjust answer style."""
    ql = (query or "").lower()
    if re.search(
        r"\b(abstrak|ringkasan|hasil|kesimpulan|pembahasan|analisis|metodologi|tujuan)\b",
        ql,
    ):
        return "detailed"
    if re.search(r"\b(contoh|ilustrasi|kasus|aplikasi|studi kasus)\b", ql):
        return "example"
    if re.search(r"\b(apa itu|siapa|kapan|dimana|di mana|sebutkan|berapa)\b", ql):
        return "short"
    return "balanced"


def prompt_with_ctx(query: str, contexts: List[Dict]) -> List[Dict[str, str]]:
    """Build chat messages for RAG answer with context."""
    intent = detect_intent(query)
    ctx = "\n\n---\n\n".join(c["chunk"] for c in contexts)
    sys_prompt = (
        "You are a retrieval-augmented assistant. Answer ONLY using the provided "
        "context. If the information is not present, say you don't know."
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
    sys_prompt = "You are a general AI assistant. If you are not sure, say that you are not sure."
    user = f"Question: {query}\n{styles[intent]}"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]
