# src/core/llm/ollama.py
from __future__ import annotations
import os, json, requests
from typing import List, Dict, Any, Optional, Iterator
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


# baca opsi dasar dari env SETIAP KALI dipanggil (dinamis, sinkron dengan sidebar)
def _base_opts() -> Dict[str, Any]:
    def _get_int(key: str, default: int) -> int:
        try:
            return int(os.getenv(key, default))
        except Exception:
            return default

    def _get_float(key: str, default: float) -> float:
        try:
            return float(os.getenv(key, default))
        except Exception:
            return default

    return {
        "temperature": _get_float("OLLAMA_TEMPERATURE", 0.7),
        "top_p": _get_float("OLLAMA_TOP_P", 0.9),
        "top_k": _get_int("OLLAMA_TOP_K", 40),
        "repeat_penalty": _get_float("OLLAMA_REPEAT_PENALTY", 1.05),
        # perf / resource controls
        "num_ctx": _get_int("OLLAMA_NUM_CTX", 4096),
        "num_predict": _get_int("OLLAMA_NUM_PREDICT", 768),
        "num_thread": _get_int("OLLAMA_NUM_THREAD", 8),  # CPU workers
        "num_gpu": _get_int(
            "OLLAMA_NUM_GPU", 1
        ),  # 0=auto in some backends, but we pass explicit
        "num_batch": _get_int(
            "OLLAMA_NUM_BATCH", 64
        ),  # bigger -> faster GPU, watch VRAM
    }


TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT_SEC", 300))


def _merge_opts(override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    opts = _base_opts()
    if override:
        for k, v in override.items():
            if v is not None:
                opts[k] = v

    # clamp num_predict vs num_ctx agar tidak mepet limit context
    try:
        nc = int(opts.get("num_ctx", 2048))
        npred = int(opts.get("num_predict", 512))
        # sisakan margin kecil agar sampler tidak berhenti dini karena kehabisan konteks
        max_pred = max(128, nc - 64)
        if npred > max_pred:
            opts["num_predict"] = max_pred
    except Exception:
        pass

    # pastikan tipe data benar
    ints = ["top_k", "num_ctx", "num_predict", "num_thread", "num_gpu", "num_batch"]
    floats = ["temperature", "top_p", "repeat_penalty"]
    for k in ints:
        if k in opts:
            try:
                opts[k] = int(opts[k])
            except Exception:
                pass
    for k in floats:
        if k in opts:
            try:
                opts[k] = float(opts[k])
            except Exception:
                pass
    return opts


def _as_prompt_from_messages(messages: List[Dict[str, str]]) -> str:
    # Format fallback untuk /api/generate
    parts = []
    for m in messages:
        role = (m.get("role") or "user").upper()
        parts.append(f"[{role}]\n{m.get('content','')}")
    parts.append("[ASSISTANT]\n")
    return "\n\n".join(parts)


def chat(
    messages: List[Dict[str, str]],
    *,
    options: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
) -> str:
    opts = _merge_opts(options)
    if temperature is not None:
        opts["temperature"] = float(temperature)
    if max_tokens is not None:
        opts["num_predict"] = int(max_tokens)
        # clamp ulang setelah override
        _ = _merge_opts(opts)

    use_model = model or MODEL

    try:
        r = requests.post(
            f"{BASE_URL}/api/chat",
            json={
                "model": use_model,
                "messages": messages,
                "stream": False,
                "options": opts,
            },
            timeout=TIMEOUT,
        )
        if r.status_code == 404:
            raise FileNotFoundError
        r.raise_for_status()
        data = r.json()
        return (data.get("message") or {}).get("content", "") or data.get(
            "response", ""
        )
    except (FileNotFoundError, requests.HTTPError):
        # Fallback ke /api/generate (beberapa model hanya expose generate)
        prompt = _as_prompt_from_messages(messages)
        rg = requests.post(
            f"{BASE_URL}/api/generate",
            json={
                "model": use_model,
                "prompt": prompt,
                "stream": False,
                "options": opts,
            },
            timeout=TIMEOUT,
        )
        rg.raise_for_status()
        return (rg.json() or {}).get("response", "")


def chat_stream(
    messages: List[Dict[str, str]],
    *,
    options: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    model: Optional[str] = None,
) -> Iterator[str]:
    """
    Stream token-by-token dari Ollama. Yield delta string.
    """
    opts = _merge_opts(options)
    if temperature is not None:
        opts["temperature"] = float(temperature)
    if max_tokens is not None:
        opts["num_predict"] = int(max_tokens)
        _ = _merge_opts(opts)  # clamp lagi

    use_model = model or MODEL

    # Coba /api/chat (stream)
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
        ) as r:
            if r.status_code == 404:
                raise FileNotFoundError
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("done"):
                    break
                delta = (obj.get("message") or {}).get("content", "")
                if delta:
                    yield delta
            return
    except (FileNotFoundError, requests.HTTPError):
        pass

    # Fallback /api/generate (stream)
    prompt = _as_prompt_from_messages(messages)
    with requests.post(
        f"{BASE_URL}/api/generate",
        json={"model": use_model, "prompt": prompt, "stream": True, "options": opts},
        stream=True,
        timeout=TIMEOUT,
    ) as rg:
        rg.raise_for_status()
        for line in rg.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("done"):
                break
            delta = obj.get("response", "")
            if delta:
                yield delta


# Util untuk dipakai UI (menampilkan opsi runtime saat ini)
def current_ollama_options() -> Dict[str, Any]:
    """
    Kembalikan dict opsi yang akan dipakai kalau `chat()` dipanggil sekarang.
    Baca langsung dari env agar selalu sinkron dengan sidebar.
    """
    return _base_opts()
