"""Utilities for system health: GPU status, log summary, and performance dataframe."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import shlex
from typing import Dict, Any, Tuple, Optional

import pandas as pd


def gpu_health() -> dict:
    """
    Collect basic GPU / CUDA information.

    Includes:
      - torch availability and CUDA support
      - device count and per-device memory info
      - nvidia-smi summary (if available)
    """
    # pylint: disable=too-many-locals

    info: Dict[str, Any] = {
        "torch_available": False,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "nvidia_smi": None,
    }

    # ---- Torch / CUDA ----
    try:
        # Lazy import to avoid forcing torch as a hard dependency
        import torch  # type: ignore  # pylint: disable=import-outside-toplevel

        info["torch_available"] = True
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            device_count = torch.cuda.device_count()
            info["device_count"] = device_count
            devices = []
            for idx in range(device_count):
                try:
                    name = torch.cuda.get_device_name(idx)
                except (RuntimeError, OSError):
                    name = f"cuda:{idx}"

                dev_entry: Dict[str, Any] = {"id": idx, "name": name}
                try:
                    mem_free, mem_total = torch.cuda.mem_get_info(idx)
                    dev_entry["memory_total_mb"] = round(mem_total / (1024**2), 1)
                    dev_entry["memory_free_mb"] = round(mem_free / (1024**2), 1)
                    dev_entry["memory_used_mb"] = round(
                        (mem_total - mem_free) / (1024**2),
                        1,
                    )
                except (RuntimeError, OSError):
                    # Best-effort; memory info is not critical
                    pass
                devices.append(dev_entry)
            info["devices"] = devices
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # We want to keep the rest of the app running even if torch is broken
        info["torch_error"] = str(exc)

    # ---- nvidia-smi ----
    try:
        cmd = (
            "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free "
            "--format=csv,noheader,nounits"
        )
        output = (
            subprocess.check_output(
                shlex.split(cmd),
                stderr=subprocess.STDOUT,
            )
            .decode("utf-8")
            .strip()
        )
        lines = [ln for ln in output.splitlines() if ln.strip()]
        parsed = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                name, total, used, free = parts[:4]
                try:
                    parsed.append(
                        {
                            "name": name,
                            "memory_total_mb": int(total),
                            "memory_used_mb": int(used),
                            "memory_free_mb": int(free),
                        }
                    )
                except ValueError:
                    # If parsing fails, keep the raw line
                    parsed.append({"raw": line})
        info["nvidia_smi"] = parsed
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        info["nvidia_smi_error"] = str(exc)

    return info


def logs_health(log_file: Path) -> dict:
    """
    Summarize basic information about the RAG log file (rag_events.jsonl).

    Returns:
      - exists flag
      - path
      - file size
      - number of lines
      - tail (last ~20 non-empty lines)
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        return {
            "exists": False,
            "path": str(log_file),
            "size_kb": 0.0,
            "num_lines": 0,
            "tail": [],
        }

    try:
        text = log_file.read_text(encoding="utf-8", errors="ignore")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        tail = lines[-20:] if len(lines) > 20 else lines
        size_kb = round(log_file.stat().st_size / 1024.0, 1)
        return {
            "exists": True,
            "path": str(log_file),
            "size_kb": size_kb,
            "num_lines": len(lines),
            "tail": tail,
        }
    except OSError as exc:
        return {
            "exists": True,
            "path": str(log_file),
            "size_kb": 0.0,
            "num_lines": 0,
            "tail": [],
            "error": str(exc),
        }


def load_perf_df(
    log_file: Path,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Parse rag_events.jsonl into a pandas DataFrame for the Performance tab.

    Considers events:
      - "answer"
      - "answer_llm_only"

    Flattens timing/settings/index/result into columns.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        return None, "No log file yet. Ask some questions in the Chat tab first."

    rows = []
    try:
        with log_file.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # Skip malformed JSON lines
                    continue

                event = record.get("event")
                if event not in ("answer", "answer_llm_only"):
                    continue

                timing = record.get("timing_ms", {}) or {}
                settings = record.get("settings", {}) or {}
                index_info = record.get("index", {}) or {}
                result = record.get("result", {}) or {}

                rows.append(
                    {
                        "ts": record.get("ts"),
                        "event": event,
                        "query": record.get("query", ""),
                        "intent": record.get("intent", ""),
                        "total_ms": timing.get("total"),
                        "retrieve_ms": timing.get("retrieve"),
                        "rerank_ms": timing.get("rerank"),
                        "llm_ms": timing.get("llm"),
                        "llm_expand_ms": timing.get("llm_expand"),
                        "top_k": settings.get("top_k"),
                        "top_k_used": settings.get(
                            "top_k_used",
                            settings.get("top_k"),
                        ),
                        "use_reranker": settings.get("use_reranker"),
                        "use_hybrid": settings.get("use_hybrid"),
                        "use_mmr": settings.get("use_mmr"),
                        "index_type": index_info.get("type"),
                        "using_gpu_query": index_info.get("using_gpu_query"),
                        "faiss_use_gpu_query_env": index_info.get(
                            "faiss_use_gpu_query_env"
                        ),
                        "have_faiss": index_info.get("have_faiss"),
                        "no_index": index_info.get("no_index"),
                        "n_candidates": result.get("n_candidates"),
                        "n_finals": result.get("n_finals"),
                        "n_sources": result.get("n_sources"),
                        "answer_len_chars": result.get("answer_len_chars"),
                    }
                )
    except OSError as exc:
        return None, f"Failed to read log file: {exc}"

    if not rows:
        return None, "Log file exists but no 'answer' events were found yet."

    df = pd.DataFrame(rows)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        df = df.sort_values("ts")

    return df, None
