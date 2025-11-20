# src/app/utils/health_utils.py
from __future__ import annotations

from pathlib import Path
import json
import subprocess
import shlex
from typing import Dict, Any, Tuple, Optional

import pandas as pd


def gpu_health() -> dict:
    """
    Info singkat tentang GPU (Torch + nvidia-smi kalau ada).
    """
    info: Dict[str, Any] = {
        "torch_available": False,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "nvidia_smi": None,
    }

    # ---- Torch / CUDA ----
    try:
        import torch  # type: ignore

        info["torch_available"] = True
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            dc = torch.cuda.device_count()
            info["device_count"] = dc
            devs = []
            for i in range(dc):
                try:
                    name = torch.cuda.get_device_name(i)
                except Exception:
                    name = f"cuda:{i}"
                dev_entry: Dict[str, Any] = {"id": i, "name": name}
                try:
                    mem_free, mem_total = torch.cuda.mem_get_info(i)
                    dev_entry["memory_total_mb"] = round(mem_total / (1024**2), 1)
                    dev_entry["memory_free_mb"] = round(mem_free / (1024**2), 1)
                    dev_entry["memory_used_mb"] = round(
                        (mem_total - mem_free) / (1024**2), 1
                    )
                except Exception:
                    pass
                devs.append(dev_entry)
            info["devices"] = devs
    except Exception as e:
        info["torch_error"] = str(e)

    # ---- nvidia-smi ----
    try:
        cmd = "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits"
        out = (
            subprocess.check_output(shlex.split(cmd), stderr=subprocess.STDOUT)
            .decode("utf-8")
            .strip()
        )
        lines = [ln for ln in out.splitlines() if ln.strip()]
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
                except Exception:
                    parsed.append({"raw": line})
        info["nvidia_smi"] = parsed
    except Exception as e:
        info["nvidia_smi_error"] = str(e)

    return info


def logs_health(log_file: Path) -> dict:
    """
    Info dasar tentang file log RAG (rag_events.jsonl):
    - ada/tidak
    - size
    - jumlah baris
    - tail beberapa baris terakhir.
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
    except Exception as e:
        return {
            "exists": True,
            "path": str(log_file),
            "size_kb": 0.0,
            "num_lines": 0,
            "tail": [],
            "error": str(e),
        }


def load_perf_df(
    log_file: Path,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Parse rag_events.jsonl → DataFrame untuk Performance tab.

    Ambil event:
      - answer
      - answer_llm_only
    dan flatten timing/settings/index/result jadi kolom.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        return None, "No log file yet. Ask some questions in the Chat tab first."

    rows = []
    try:
        with log_file.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                event = rec.get("event")
                if event not in ("answer", "answer_llm_only"):
                    continue
                timing = rec.get("timing_ms", {}) or {}
                settings = rec.get("settings", {}) or {}
                index_info = rec.get("index", {}) or {}
                result = rec.get("result", {}) or {}

                rows.append(
                    {
                        "ts": rec.get("ts"),
                        "event": event,
                        "query": rec.get("query", ""),
                        "intent": rec.get("intent", ""),
                        "total_ms": timing.get("total"),
                        "retrieve_ms": timing.get("retrieve"),
                        "rerank_ms": timing.get("rerank"),
                        "llm_ms": timing.get("llm"),
                        "llm_expand_ms": timing.get("llm_expand"),
                        "top_k": settings.get("top_k"),
                        "top_k_used": settings.get("top_k_used", settings.get("top_k")),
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
    except Exception as e:
        return None, f"Failed to read log file: {e}"

    if not rows:
        return None, "Log file exists but no 'answer' events were found yet."

    df = pd.DataFrame(rows)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        df = df.sort_values("ts")
    return df, None
