"""Ollama HTTP client: synchronous and streaming chat helpers with environment-driven settings."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# Timeout for all HTTP calls (seconds)
TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT_SEC", "300"))


# ---------------------------------------------------------------------------
# Option utilities
# ---------------------------------------------------------------------------


def _base_opts() -> Dict[str, Any]:
    """
    Read generation options from environment variables.

    These are evaluated dynamically so external UI controls can override
    model behavior without restarting the server.
    """

    def _get_int(key: str, default: int) -> int:
        raw = os.getenv(key)
        if raw is None:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    def _get_float(key: str, default: float) -> float:
        raw = os.getenv(key)
        if raw is None:
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            return default

    return {
        "temperature": _get_float("OLLAMA_TEMPERATURE", 0.7),
        "top_p": _get_float("OLLAMA_TOP_P", 0.9),
        "top_k": _get_int("OLLAMA_TOP_K", 40),
        "repeat_penalty": _get_float("OLLAMA_REPEAT_PENALTY", 1.05),
        # performance / inference settings
        "num_ctx": _get_int("OLLAMA_NUM_CTX", 4096),
        "num_predict": _get_int("OLLAMA_NUM_PREDICT", 768),
        "num_thread": _get_int("OLLAMA_NUM_THREAD", 8),
        "num_gpu": _get_int("OLLAMA_NUM_GPU", 1),
        "num_batch": _get_int("OLLAMA_NUM_BATCH", 64),
    }


def _merge_opts(override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Merge environment options with user-provided overrides.

    - Values set to None are ignored.
    - num_predict is clamped so it never exceeds context length.
    - Types are normalized (ints → int, floats → float).
    """
    opts = _base_opts()

    if override:
        for key, value in override.items():
            if value is not None:
                opts[key] = value

    # clamp num_predict to avoid exceeding the model context window
    try:
        num_ctx = int(opts.get("num_ctx", 2048))
        num_pred = int(opts.get("num_predict", 512))
        max_pred = max(128, num_ctx - 64)
        if num_pred > max_pred:
            opts["num_predict"] = max_pred
    except (TypeError, ValueError):
        pass

    int_keys = ["top_k", "num_ctx", "num_predict", "num_thread", "num_gpu", "num_batch"]
    float_keys = ["temperature", "top_p", "repeat_penalty"]

    for key in int_keys:
        try:
            opts[key] = int(opts[key])
        except (TypeError, ValueError):
            pass

    for key in float_keys:
        try:
            opts[key] = float(opts[key])
        except (TypeError, ValueError):
            pass

    return opts


def _as_prompt_from_messages(messages: List[Dict[str, str]]) -> str:
    """
    Convert chat-style messages into a prompt suitable for /api/generate.

    Simple role-tagged format:

        [SYSTEM]
        ...
        [USER]
        ...
        [ASSISTANT]

    Returns:
        A single large string prompt.
    """
    parts: List[str] = []
    for msg in messages:
        role = (msg.get("role") or "user").upper()
        parts.append(f"[{role}]\n{msg.get('content', '')}")
    parts.append("[ASSISTANT]\n")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Synchronous chat API
# ---------------------------------------------------------------------------


def chat(
    messages: List[Dict[str, str]],
    *,
    options: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
) -> str:
    """
    Execute a synchronous chat request using Ollama's /api/chat endpoint.

    Falls back to /api/generate if the chat endpoint is unavailable.
    """
    opts = _merge_opts(options)

    if temperature is not None:
        opts["temperature"] = float(temperature)
    if max_tokens is not None:
        opts["num_predict"] = int(max_tokens)
        opts = _merge_opts(opts)

    use_model = model or MODEL

    try:
        response = requests.post(
            f"{BASE_URL}/api/chat",
            json={
                "model": use_model,
                "messages": messages,
                "stream": False,
                "options": opts,
            },
            timeout=TIMEOUT,
        )
        if response.status_code == 404:
            raise FileNotFoundError

        response.raise_for_status()
        data: Dict[str, Any] = response.json()
        return (data.get("message") or {}).get("content", "") or data.get(
            "response",
            "",
        )

    except (FileNotFoundError, requests.HTTPError):
        # fallback: prompt-based generation
        prompt = _as_prompt_from_messages(messages)
        gen_response = requests.post(
            f"{BASE_URL}/api/generate",
            json={
                "model": use_model,
                "prompt": prompt,
                "stream": False,
                "options": opts,
            },
            timeout=TIMEOUT,
        )
        gen_response.raise_for_status()
        gen_data: Dict[str, Any] = gen_response.json() or {}
        return gen_data.get("response", "")


# ---------------------------------------------------------------------------
# Streaming chat API
# ---------------------------------------------------------------------------


def chat_stream(
    messages: List[Dict[str, str]],
    *,
    options: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
) -> Iterator[str]:  # pylint: disable=too-many-branches
    """
    Stream token deltas from Ollama.

    Yields:
        Incremental text chunks as they arrive from the server.
    """
    opts = _merge_opts(options)

    if temperature is not None:
        opts["temperature"] = float(temperature)
    if max_tokens is not None:
        opts["num_predict"] = int(max_tokens)
        opts = _merge_opts(opts)

    use_model = model or MODEL

    # Attempt primary streaming endpoint
    try:
        with requests.post(
            f"{BASE_URL}/api/chat",
            json={
                "model": use_model,
                "messages": messages,
                "stream": True,
                "options": opts,
            },
            stream=True,
            timeout=TIMEOUT,
        ) as response:
            if response.status_code == 404:
                raise FileNotFoundError
            response.raise_for_status()

            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if obj.get("done"):
                    break

                delta = (obj.get("message") or {}).get("content", "")
                if delta:
                    yield delta

            return  # end early if chat endpoint worked

    except (FileNotFoundError, requests.HTTPError):
        pass  # try fallback mode

    # Fallback streaming: /api/generate
    prompt = _as_prompt_from_messages(messages)

    with requests.post(
        f"{BASE_URL}/api/generate",
        json={
            "model": use_model,
            "prompt": prompt,
            "stream": True,
            "options": opts,
        },
        stream=True,
        timeout=TIMEOUT,
    ) as gen_response:
        gen_response.raise_for_status()

        for line in gen_response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if obj.get("done"):
                break

            delta = obj.get("response", "")
            if delta:
                yield delta


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def current_ollama_options() -> Dict[str, Any]:
    """
    Return the options that would be used if chat() were called now.

    Useful for UI inspection, logging, or debugging.
    """
    return _base_opts()
