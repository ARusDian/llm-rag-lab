# src/app/app.py
import sys, os, time, json, subprocess, shlex
from pathlib import Path
import streamlit as st
import requests
import pandas as pd

# ==== make sure 'core' can be imported (add src to sys.path) ====
SYS_SRC = Path(__file__).resolve().parents[1]  # .../src
if str(SYS_SRC) not in sys.path:
    sys.path.insert(0, str(SYS_SRC))

from core.rag_chain import answer, reload_index, inspect_retrieval
from core.ingest_pipeline import build_index, clear_cache

# ===== absolute base paths =====
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR") or (BASE_DIR / "data" / "raw"))
STORE_DIR = Path(os.getenv("STORE_DIR") or (BASE_DIR / "store"))
LOG_DIR = Path(os.getenv("LOG_DIR") or (BASE_DIR / "logs"))
LOG_FILE = LOG_DIR / "rag_events.jsonl"

DATA_DIR.mkdir(parents=True, exist_ok=True)
STORE_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Local Knowledge Chat", page_icon="🤖", layout="wide")
st.title("🤖 Local Knowledge Chat (RAG) — Performance Edition")


# ---------- Helpers ----------
def index_health(store_dir: Path) -> dict:
    out = {"chunks": 0, "dim": 0, "has_index": False, "params": None}
    meta_p = store_dir / "meta.pkl"
    params_p = store_dir / "faiss_params.json"
    if meta_p.exists():
        try:
            import pickle

            meta = pickle.load(open(meta_p, "rb"))
            out["chunks"] = int(len(meta.get("chunks", []) or []))
        except Exception:
            pass
    if (store_dir / "faiss.index").exists():
        out["has_index"] = True
    if params_p.exists():
        try:
            out["params"] = json.loads(params_p.read_text(encoding="utf-8"))
            out["dim"] = int(out["params"].get("dim", 0))
        except Exception:
            pass
    return out


def ollama_health():
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        r = requests.get(f"{base}/api/tags", timeout=3)
        r.raise_for_status()
        data = r.json()
        return {
            "ok": True,
            "base_url": base,
            "models": [m.get("name") for m in data.get("models", [])],
        }
    except Exception as e:
        return {"ok": False, "base_url": base, "error": str(e)}


def gpu_health():
    """
    Inspect torch + nvidia-smi if available.
    Best-effort only; never crash the app.
    """
    info = {
        "torch_available": False,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "nvidia_smi": None,
    }

    # torch / CUDA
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
                dev_entry = {"id": i, "name": name}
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

    # nvidia-smi (if present)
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


def logs_health():
    """
    Inspect JSONL logs produced by core.rag_chain (rag_events.jsonl).
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        return {
            "exists": False,
            "path": str(LOG_FILE),
            "size_kb": 0.0,
            "num_lines": 0,
            "tail": [],
        }

    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="ignore")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        tail = lines[-20:] if len(lines) > 20 else lines
        size_kb = round(LOG_FILE.stat().st_size / 1024.0, 1)
        return {
            "exists": True,
            "path": str(LOG_FILE),
            "size_kb": size_kb,
            "num_lines": len(lines),
            "tail": tail,
        }
    except Exception as e:
        return {
            "exists": True,
            "path": str(LOG_FILE),
            "size_kb": 0.0,
            "num_lines": 0,
            "tail": [],
            "error": str(e),
        }


def load_perf_df():
    """
    Load rag_events.jsonl into a pandas DataFrame for performance profiling.
    Only keeps events emitted by rag_chain.answer*.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_FILE.exists():
        return None, "No log file yet. Ask some questions in the Chat tab first."

    rows = []
    try:
        with LOG_FILE.open("r", encoding="utf-8", errors="ignore") as f:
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


def set_embed_env(emb_device, emb_dtype, emb_batch, torch_threads):
    # keep in sync with ingest_pipeline (EMBED_BATCH_BASE) and legacy EMBED_BATCH
    os.environ["EMBED_DEVICE"] = str(emb_device)
    os.environ["EMBED_DTYPE"] = str(emb_dtype)
    os.environ["EMBED_BATCH_BASE"] = str(int(emb_batch))
    os.environ["EMBED_BATCH"] = str(int(emb_batch))
    os.environ["TORCH_NUM_THREADS"] = str(int(torch_threads))


def build_faiss_overrides(
    faiss_type,
    use_gpu_build,
    gpu_id,
    hnsw_m,
    hnsw_efc,
    hnsw_efs,
    nlist_ui,
    nprobe_ui,
    pq_m,
    pq_bits,
    pq_min_chunks,
    force_type: bool,
    n_chunks: int,
):
    """
    Auto clamp IVF/IVFPQ params to avoid 'nx >= k' and similar FAISS training issues.
    nlist_eff = min(nlist_ui, n_chunks, floor(n_chunks/39)) for small datasets.
    nprobe is clamped to [1, nlist_eff].
    """
    overrides = {
        "FAISS_TYPE": faiss_type,
        "FAISS_USE_GPU": 1 if use_gpu_build else 0,
        "FAISS_DEVICE": int(gpu_id),
        "HNSW_M": int(hnsw_m),
        "HNSW_EFCONSTRUCT": int(hnsw_efc),
        "HNSW_EFSEARCH": int(hnsw_efs),
        "FAISS_FORCE_TYPE": "1" if force_type else "0",
        "PQ_MIN_CHUNKS": str(int(pq_min_chunks)),
    }

    def clamp_nlist(desired, n):
        if n <= 0:
            return max(1, int(desired))
        hard = min(int(desired), int(n))
        soft = max(1, int(n // 39))
        # small datasets: use soft clamp so we don’t over-cluster
        return max(1, min(hard, soft)) if n < 200_000 else hard

    if faiss_type in ("ivf", "ivf_pq", "auto"):
        n_eff = clamp_nlist(nlist_ui, n_chunks)
        if faiss_type in ("ivf", "auto"):
            overrides["IVF_NLIST"] = int(n_eff)
            overrides["IVF_NPROBE"] = int(min(max(1, nprobe_ui), n_eff))
        if faiss_type in ("ivf_pq", "auto"):
            overrides["IVFPQ_NLIST"] = int(n_eff)
            overrides["IVFPQ_NPROBE"] = int(min(max(1, nprobe_ui), n_eff))
            overrides["IVFPQ_M"] = int(pq_m)
            overrides["IVFPQ_BITS"] = int(pq_bits)

    return overrides


def do_rebuild(incremental: bool, overrides: dict):
    prog = st.progress(0, text="Preparing ...")
    log_box = st.empty()
    last_toast = [0.0]

    def progress_cb(step, total, info):
        pct = int(step / max(total, 1) * 100)
        action = info.get("action") or "processing"
        path = info.get("path") or "-"
        prog.progress(pct, text=f"[{step}/{total}] {action} — {path}")
        log_box.write(f"**{action}** — `{path}`")
        now = time.time()
        if now - last_toast[0] > 0.25:
            st.toast(f"{action}: {path}")
            last_toast[0] = now

    with st.spinner("Rebuilding index..."):
        stats = build_index(
            incremental=incremental, progress_cb=progress_cb, faiss_overrides=overrides
        )
    prog.progress(100, text="Done ✅")

    # hot-reload RAG
    reload_index()

    # Summary
    if stats.get("cleared"):
        st.info("Index is empty (no documents in data/raw).")
    else:
        reused = len(stats.get("reused", []))
        reemb = len(stats.get("reembedded", []))
        dedup = int(stats.get("dedup_skipped_total", 0))
        st.success(
            f"✅ Index rebuilt — docs: {stats['n_docs']} | chunks: {stats['n_chunks']} | dim: {stats['dim']} "
            f"(reused: {reused}, re-embedded: {reemb}, dedup skipped: {dedup})"
        )

    st.markdown("**Per-file details**")
    pf = stats.get("per_file", [])
    lines = []
    for i, it in enumerate(pf):
        extra = ""
        if "dedup_skipped" in it and it["dedup_skipped"]:
            extra = f" (dedup_skipped={it['dedup_skipped']})"
        lines.append(f"{i+1:>3}. {it['action']:<12} {it['path']}{extra}")
    st.code("\n".join(lines) or "(none)")

    st.session_state["last_build_stats"] = stats


# ---------- Sidebar: retrieval-only controls ----------
with st.sidebar:
    st.markdown("### Retrieval Settings")
    top_k = st.slider(
        "Top-K contexts",
        1,
        30,
        8,
        help="How many text chunks to retrieve as context. "
        "Higher = potentially more complete answers, but a bit slower.",
    )
    use_reranker = st.checkbox(
        "Reranker (Cross-Encoder)",
        True,
        help="Second-stage model that reorders retrieved contexts so the most relevant ones go to the top. "
        "Improves accuracy at the cost of extra compute.",
    )
    use_hybrid = st.checkbox(
        "Hybrid (Dense + BM25)",
        True,
        help="Combine dense (embedding) search with BM25 keyword search. "
        "Often more robust on mixed-language or very technical documents.",
    )
    use_mmr = st.checkbox(
        "MMR diversification",
        True,
        help="MMR = Maximal Marginal Relevance. Reduces redundancy between contexts so you get more diverse information.",
    )
    st.caption("Tip: for speed, reduce Top-K or disable the reranker.")
    st.markdown("---")
    st.markdown(f"**Data folder**: `{DATA_DIR}`  \n**Index folder**: `{STORE_DIR}`")

    hc_sidebar = index_health(STORE_DIR)
    ready_badge = "🟢" if hc_sidebar["has_index"] else "🟡"
    st.caption(
        f"{ready_badge} Index: chunks={hc_sidebar['chunks']} • dim={hc_sidebar['dim']} • ready={hc_sidebar['has_index']}"
    )

# ---------- Tabs ----------
tab_chat, tab_docs, tab_inspect, tab_perf, tab_health, tab_explore, tab_model = st.tabs(
    [
        "💬 Chat",
        "📄 Documents",
        "🔍 Inspect",
        "⚡ Performance",
        "🩺 Health",
        "📑 Explorer",
        "🧠 Model Playground",
    ]
)


# ========= DOCS TAB =========
with tab_docs:
    st.subheader("Upload & Manage Documents")
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        files = st.file_uploader(
            "Upload documents (PDF, DOCX, TXT, MD, ...)",
            type=["pdf", "docx", "txt", "md", "csv", "log", "rst"],
            accept_multiple_files=True,
        )
    with col_u2:
        overwrite = st.checkbox(
            "Overwrite if filename exists",
            True,
            help="If checked: files with the same name will be overwritten. "
            "If unchecked, a unique suffix will be added to the new file.",
        )
        auto_rebuild = st.checkbox(
            "Rebuild index after upload",
            False,
            help="If checked, the index will be rebuilt automatically after uploading files.",
        )
        incremental_up = st.checkbox(
            "Incremental rebuild (auto)",
            True,
            help="During auto rebuild: only new/changed files are re-embedded. "
            "Unchanged files reuse cached embeddings.",
        )

    uploaded = []
    if files:
        for f in files:
            dest = DATA_DIR / f.name
            if dest.exists() and not overwrite:
                dest = DATA_DIR / f"{dest.stem}__dup{os.urandom(2).hex()}{dest.suffix}"
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
            uploaded.append(dest.name)
        st.success("Uploaded: " + (", ".join(uploaded) if uploaded else "(none)"))

    # ------- Index basic controls -------
    st.markdown("---")
    st.subheader("Index")
    colA, colB, colC = st.columns([1, 1, 2])
    with colA:
        incremental = st.checkbox(
            "Incremental rebuild (basic)",
            True,
            help="If enabled, only new/changed documents are re-embedded on rebuild. "
            "Unchanged documents reuse cached embeddings.",
        )
        if st.button(
            "🔁 Rebuild Index (basic)",
            type="primary",
            help="Rebuild the index with default / last-used advanced configuration.",
        ):
            do_rebuild(incremental=incremental, overrides={})

    with colB:
        if st.button(
            "🧹 Clear Cache",
            help="Delete per-file embedding cache. Manifest is kept. "
            "Next rebuild will re-embed from scratch but still knows file history.",
        ):
            info = clear_cache(remove_manifest=False)
            st.success(f"Cache cleared. Removed cached files: {info['removed_files']}")

    with colC:
        if st.button(
            "🧼 Clear Cache + Manifest",
            help="Delete all embedding cache and the manifest. "
            "Next rebuild behaves like the first run (full re-embed of all files).",
        ):
            info = clear_cache(remove_manifest=True)
            st.success(
                f"Cache & manifest cleared (cache files: {info['removed_files']}, "
                f"manifest removed: {info['manifest_removed']}). "
                f"Next rebuild will be a full re-embed."
            )

    # auto rebuild after upload (if requested)
    if files and auto_rebuild and uploaded:
        st.info("Auto rebuild after upload (basic settings).")
        do_rebuild(incremental=incremental_up, overrides={})

    # ------- Advanced tuning -------
    st.markdown("---")
    with st.expander("⚙️ Advanced: performance & index tuning"):
        hc_adv = index_health(STORE_DIR)
        st.caption(
            f"Index info: chunks={hc_adv['chunks']} • dim={hc_adv['dim']} • has_index={hc_adv['has_index']}"
        )
        if hc_adv.get("params"):
            st.code(
                json.dumps(hc_adv["params"], indent=2, ensure_ascii=False),
                language="json",
            )

        st.markdown("#### Embedding Performance")
        emb_device = st.selectbox(
            "EMBED_DEVICE",
            ["auto", "cuda", "cpu"],
            index=0,
            help="Device used for embeddings:\n"
            "- auto: use GPU if available, otherwise CPU\n"
            "- cuda: force GPU (if available)\n"
            "- cpu: always use CPU",
        )
        emb_dtype = st.selectbox(
            "EMBED_DTYPE",
            ["fp16", "fp32"],
            index=0,
            help="Numeric precision for the embedding model:\n"
            "- fp16: half precision, faster and more memory efficient on GPU\n"
            "- fp32: full precision, heavier but safest/most stable",
        )
        emb_batch = st.slider(
            "EMBED_BATCH (auto OOM backoff)",
            8,
            512,
            128,
            step=8,
            help="Batch size when encoding embeddings. Larger is faster but may hit Out Of Memory.\n"
            "If OOM occurs, the pipeline automatically backs off to a smaller batch.",
        )
        torch_thr = st.slider(
            "TORCH_NUM_THREADS (CPU)",
            1,
            32,
            8,
            help="Number of CPU threads used by Torch when device=cpu. "
            "On multi-core machines you can increase this; on small laptops 4–8 is usually enough.",
        )

        st.markdown("#### FAISS Index Tuning")
        faiss_type = st.selectbox(
            "FAISS_TYPE",
            ["auto", "flat", "hnsw", "ivf", "ivf_pq"],
            index=0,
            help=(
                "FAISS index type:\n"
                "- auto: choose automatically based on number of chunks\n"
                "- flat: exact search, most accurate but slower for very large datasets\n"
                "- hnsw: graph-based ANN, good for medium-sized data\n"
                "- ivf: inverted file (clustering-based ANN)\n"
                "- ivf_pq: IVF + product quantization (memory efficient, good for millions of vectors)"
            ),
        )

        force_type = st.checkbox(
            "Force chosen FAISS_TYPE (skip soft quality heuristics)",
            value=False,
            help="If enabled, the builder will try to use the selected index type even on small datasets.\n"
            "If FAISS throws an error, there is still a hard fallback to FLAT.",
        )

        use_gpu_build = st.checkbox(
            "Build index on GPU (FAISS_USE_GPU)",
            value=(hc_adv["chunks"] > 50000),
            help="If enabled and FAISS GPU is available, index training/build (IVF/IVFPQ) runs on GPU.",
        )
        use_gpu_query = st.checkbox(
            "Query on GPU (FAISS_USE_GPU_QUERY)",
            value=(hc_adv["chunks"] > 5000),
            help="If enabled and GPU is available, FAISS search queries run on GPU (faster for many queries).",
        )
        os.environ["FAISS_USE_GPU_QUERY"] = "1" if use_gpu_query else "0"

        gpu_id = st.number_input(
            "FAISS_DEVICE (GPU id)",
            min_value=0,
            max_value=7,
            value=int(os.getenv("FAISS_DEVICE", "0")),
            help="GPU device ID used by FAISS (if you have multiple GPUs). Usually 0.",
        )

        hnsw_m = st.slider(
            "HNSW_M",
            8,
            64,
            int(os.getenv("HNSW_M", 32)),
            help="HNSW M: number of neighbors per node. Higher = more accurate, more memory.",
        )
        hnsw_efc = st.slider(
            "HNSW_EFCONSTRUCT",
            50,
            400,
            int(os.getenv("HNSW_EFCONSTRUCT", 200)),
            help="efConstruction for HNSW: effort spent when building the graph. Higher = slower build but better index.",
        )
        hnsw_efs = st.slider(
            "HNSW_EFSEARCH (query)",
            8,
            512,
            int(os.getenv("HNSW_EFSEARCH", 64)),
            help="efSearch for HNSW: effort per search. Higher = more accurate but slower queries.",
        )

        import math

        def suggest_nlist(n):
            if n <= 0:
                return 16
            s = max(16, int(math.sqrt(n)))
            p = 1
            while p < s:
                p <<= 1
            return min(p, max(16, n))

        n_suggest = suggest_nlist(hc_adv["chunks"])
        nlist_ivf = st.select_slider(
            "IVF/IVFPQ_NLIST",
            options=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
            value=min(max(16, n_suggest), 1024),
            help="Number of clusters (centroids) for IVF/IVFPQ. "
            "More clusters → faster search but requires more data and training.",
        )
        nprobe_ivf = st.select_slider(
            "IVF/IVFPQ_NPROBE (query)",
            options=[1, 2, 4, 8, 16, 32, 64, 128],
            value=min(8, nlist_ivf),
            help="How many clusters are probed during search. "
            "Small nprobe = fast but less accurate; large nprobe = more accurate but slower.",
        )
        pq_m = st.select_slider(
            "IVFPQ_M",
            options=[8, 16, 24, 32, 48, 64, 96, 128],
            value=16,
            help="Number of sub-vectors for Product Quantization. "
            "Higher values → more detailed representation (better accuracy) but larger index.",
        )
        pq_bits = st.select_slider(
            "IVFPQ_BITS",
            options=[4, 5, 6, 7, 8],
            value=7,
            help="Bits per codebook in PQ. More bits → higher accuracy, but larger memory footprint.",
        )

        pq_min_chunks = st.select_slider(
            "PQ_MIN_CHUNKS (quality gate)",
            options=[1, 100, 1000, 4000, 8000, 16000],
            value=int(os.getenv("PQ_MIN_CHUNKS", 8000)),
            help="Minimum number of chunks before IVFPQ is considered reasonable. "
            "For small collections, FLAT/HNSW/IVF are usually enough.",
        )

        st.markdown("#### Ollama Performance")
        os.environ["OLLAMA_NUM_GPU"] = str(
            int(
                st.number_input(
                    "num_gpu",
                    0,
                    8,
                    int(os.getenv("OLLAMA_NUM_GPU", 1)),
                    help="Number of GPUs used by Ollama (if the model supports multi-GPU).",
                )
            )
        )
        os.environ["OLLAMA_NUM_THREAD"] = str(
            int(
                st.number_input(
                    "num_thread",
                    1,
                    64,
                    int(os.getenv("OLLAMA_NUM_THREAD", 8)),
                    help="Number of CPU threads per Ollama request. "
                    "If you mainly use GPU, 4–8 is usually enough.",
                )
            )
        )
        os.environ["OLLAMA_NUM_CTX"] = str(
            int(
                st.number_input(
                    "num_ctx",
                    512,
                    8192,
                    int(os.getenv("OLLAMA_NUM_CTX", 4096)),
                    help="Maximum context length (tokens) the model can see. "
                    "Larger values handle longer documents but cost more memory and latency.",
                )
            )
        )
        os.environ["OLLAMA_NUM_PREDICT"] = str(
            int(
                st.number_input(
                    "num_predict",
                    128,
                    4096,
                    int(os.getenv("OLLAMA_NUM_PREDICT", 768)),
                    help="Maximum number of tokens generated per answer. "
                    "Increase this if you want longer answers.",
                )
            )
        )
        os.environ["OLLAMA_NUM_BATCH"] = str(
            int(
                st.number_input(
                    "num_batch",
                    1,
                    1024,
                    int(os.getenv("OLLAMA_NUM_BATCH", 64)),
                    help="Internal batch size in Ollama. "
                    "Higher can improve throughput but may cause OOM on small GPUs.",
                )
            )
        )

        if st.button("🔁 Rebuild Index (advanced settings)"):
            set_embed_env(emb_device, emb_dtype, emb_batch, torch_thr)
            overrides = build_faiss_overrides(
                faiss_type=faiss_type,
                use_gpu_build=use_gpu_build,
                gpu_id=gpu_id,
                hnsw_m=hnsw_m,
                hnsw_efc=hnsw_efc,
                hnsw_efs=hnsw_efs,
                nlist_ui=nlist_ivf,
                nprobe_ui=nprobe_ivf,
                pq_m=pq_m,
                pq_bits=pq_bits,
                pq_min_chunks=pq_min_chunks,
                force_type=force_type,
                n_chunks=index_health(STORE_DIR)["chunks"],
            )
            do_rebuild(incremental=True, overrides=overrides)

        # Cheat sheet
        st.markdown("---")
        st.markdown("##### Parameter cheat sheet")
        st.markdown(
            """
- **EMBED_DEVICE**: where embeddings are computed (GPU or CPU).
- **EMBED_DTYPE**: numeric precision for embeddings (fp16 is faster/cheaper on GPU).
- **EMBED_BATCH**: embedding batch size (bigger = faster, but higher OOM risk).
- **FAISS_TYPE**: vector index type (flat / hnsw / ivf / ivf_pq).
- **IVF/IVFPQ_NLIST**: number of clusters for IVF/IVFPQ.
- **IVF/IVFPQ_NPROBE**: number of clusters scanned per query.
- **IVFPQ_M / IVFPQ_BITS**: control quality & size of the PQ index.
- **PQ_MIN_CHUNKS**: minimum dataset size before IVFPQ is taken seriously.
- **HNSW_M / HNSW_EFCONSTRUCT / HNSW_EFSEARCH**: control HNSW quality vs speed.
- **num_ctx / num_predict (Ollama)**: max context length & answer length for the LLM.
"""
        )

    # ------- Document list -------
    st.markdown("---")
    st.subheader("Document List")
    doc_paths = sorted([p for p in DATA_DIR.rglob("*") if p.is_file()])
    if not doc_paths:
        st.info("No documents yet. Upload some files above.")
    else:
        for p in doc_paths:
            c1, c2, c3 = st.columns([6, 2, 1])
            with c1:
                st.write(p.relative_to(DATA_DIR))
            with c2:
                st.caption(f"{p.stat().st_size/1024:.1f} KB")
            with c3:
                if st.button("🗑️ Delete", key=f"del_{p.as_posix()}"):
                    try:
                        p.unlink()
                        st.toast(f"Deleted: {p.name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete file: {e}")

    # ------- Last rebuild summary -------
    last_stats = st.session_state.get("last_build_stats")
    if last_stats and not last_stats.get("cleared"):
        with st.expander("Last rebuild details"):
            st.write("**Reused from cache:**")
            st.code("\n".join(last_stats.get("reused", []) or ["(none)"]))
            st.write("**Re-embedded:**")
            st.code("\n".join(last_stats.get("reembedded", []) or ["(none)"]))
            if "dedup_skipped_total" in last_stats:
                st.write(
                    f"**Dedup skipped total:** {last_stats['dedup_skipped_total']}"
                )
                dm = last_stats.get("dedup_skipped_by_file") or {}
                st.write("**Dedup per file:**")
                st.code(json.dumps(dm, indent=2, ensure_ascii=False), language="json")

# ========= CHAT TAB =========
with tab_chat:
    st.subheader("Chat")

    # streaming state
    if "stop_stream" not in st.session_state:
        st.session_state["stop_stream"] = False
    if "streaming" not in st.session_state:
        st.session_state["streaming"] = False
    if "stream_text" not in st.session_state:
        st.session_state["stream_text"] = ""

    def _set_stop():
        st.session_state["stop_stream"] = True

    q = st.text_input(
        "Ask something about your documents:",
        "What is the main summary of the documents?",
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        ask_click = st.button("Ask", type="primary")
    with c2:
        ask_stream = st.button("Ask (streaming)")

    meta_file = STORE_DIR / "meta.pkl"
    if (ask_click or ask_stream) and (not meta_file.exists()):
        st.info(
            "No `meta.pkl` found. Go to **Documents** → **Rebuild Index** after uploading documents. "
            "Without an index, LLM-only mode can still answer but without grounded sources."
        )

    if ask_click:
        with st.spinner("Generating answer..."):
            res = answer(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                use_hybrid=use_hybrid,
                use_mmr=use_mmr,
            )
            if isinstance(res, tuple) and len(res) >= 3:
                output, sources, _ = res
            elif isinstance(res, tuple) and len(res) == 2:
                output, sources = res
            else:
                output, sources = str(res), []

        st.markdown("### Answer")
        st.write(output)
        st.markdown("### Sources")
        if not sources:
            st.info("No relevant sources (likely LLM-only answer).")
        else:
            for i, s in enumerate(sources):
                badge_parts = []
                dt = s.get("doc_type")
                if dt:
                    badge_parts.append(str(dt))
                stitle = s.get("section_title")
                if stitle:
                    badge_parts.append(str(stitle))
                badge = f"  [{' | '.join(badge_parts)}]" if badge_parts else ""

                st.markdown(
                    f"- **{s.get('source','')}**{badge}  \n"
                    f"  *score={s.get('score',0.0):.3f}*"
                )
                if st.button(
                    "🔍 Open in Explorer",
                    key=f"chat_open_explorer_{i}",
                    help="Open this source in the Explorer tab with filters pre-set.",
                ):
                    # prefer raw file if present
                    raw_file = s.get("file") or (s.get("source", "").split(":")[0])
                    st.session_state["explorer_source"] = raw_file
                    st.session_state["explorer_char_start"] = s.get("char_start")
                    st.session_state["explorer_char_end"] = s.get("char_end")
                    st.toast(
                        "Explorer filters updated for this source. Switch to the Explorer tab."
                    )

    if ask_stream:
        st.session_state["stop_stream"] = False
        st.session_state["streaming"] = True
        st.session_state["stream_text"] = ""

    if st.session_state.get("streaming"):
        out_box = st.empty()
        stop_col1, _ = st.columns([1, 4])
        with stop_col1:
            st.button("⏹ Stop", on_click=_set_stop)

        from core.rag_chain import _prompt_with_ctx, _prompt_no_ctx
        from core.rag_chain import answer as rag_answer
        from core.llm.ollama import chat_stream

        with st.spinner("Streaming answer..."):
            res = rag_answer(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                use_hybrid=use_hybrid,
                use_mmr=use_mmr,
            )
            if isinstance(res, tuple) and len(res) >= 3:
                _, sources, finals = res
            else:
                sources, finals = [], []

            msgs = _prompt_with_ctx(q, finals) if finals else _prompt_no_ctx(q)

            try:
                for delta in chat_stream(msgs):
                    if st.session_state.get("stop_stream"):
                        break
                    st.session_state["stream_text"] += delta
                    out_box.markdown(st.session_state["stream_text"])
            finally:
                st.session_state["streaming"] = False

        st.markdown("### Sources")
        if not sources:
            st.info("No relevant sources (likely LLM-only answer).")
        else:
            for i, s in enumerate(sources):
                badge_parts = []
                dt = s.get("doc_type")
                if dt:
                    badge_parts.append(str(dt))
                stitle = s.get("section_title")
                if stitle:
                    badge_parts.append(str(stitle))
                badge = f"  [{' | '.join(badge_parts)}]" if badge_parts else ""

                st.markdown(
                    f"- **{s.get('source','')}**{badge}  \n"
                    f"  *score={s.get('score',0.0):.3f}*"
                )
                if st.button(
                    "🔍 Open in Explorer",
                    key=f"chat_stream_open_explorer_{i}",
                    help="Open this source in the Explorer tab with filters pre-set.",
                ):
                    raw_file = s.get("file") or (s.get("source", "").split(":")[0])
                    st.session_state["explorer_source"] = raw_file
                    st.session_state["explorer_char_start"] = s.get("char_start")
                    st.session_state["explorer_char_end"] = s.get("char_end")
                    st.toast(
                        "Explorer filters updated for this source. Switch to the Explorer tab."
                    )

# ========= INSPECT TAB =========
with tab_inspect:
    st.subheader("🔍 Inspect Retrieval")

    hc_ins = index_health(STORE_DIR)
    if not hc_ins["has_index"]:
        st.info(
            "No FAISS index / meta found. Build the index in the **Documents** tab first."
        )
    else:
        colL, colR = st.columns([2, 1])
        with colL:
            q_inspect = st.text_input(
                "Inspection query",
                value="What is the main topic of the document?",
                key="inspect_query",
            )
            top_k_inspect = st.slider(
                "Top-K to inspect", 1, 50, 10, key="inspect_top_k"
            )
            mode_label = st.radio(
                "Retrieval mode",
                ["Hybrid (dense + BM25)", "Dense only", "BM25 only"],
                index=0,
                key="inspect_mode",
            )
            if mode_label.startswith("Hybrid"):
                mode = "hybrid"
            elif mode_label.startswith("Dense"):
                mode = "dense"
            else:
                mode = "bm25"

            use_mmr_inspect = st.checkbox(
                "Use MMR diversification", True, key="inspect_mmr"
            )
            use_reranker_inspect = st.checkbox(
                "Compute reranker scores", True, key="inspect_rerank"
            )
            run_inspect = st.button("Run inspection", key="inspect_run")

        with colR:
            st.markdown("**Current index params**")
            p = hc_ins.get("params") or {}
            idx_type = (
                p.get("type_final") or p.get("type") or p.get("type_requested") or "?"
            )
            st.markdown(f"- Type: **{idx_type}**")
            st.markdown(f"- Chunks: **{hc_ins['chunks']}**")
            st.markdown(f"- Dim: **{hc_ins['dim']}**")
            if "nlist" in p:
                st.markdown(f"- nlist: **{p['nlist']}**")
            if "nprobe" in p:
                st.markdown(f"- nprobe: **{p['nprobe']}**")

        if run_inspect and q_inspect.strip():
            with st.spinner("Running retrieval inspection..."):
                res = inspect_retrieval(
                    q_inspect,
                    top_k=top_k_inspect,
                    mode=mode,
                    use_mmr=use_mmr_inspect,
                    use_reranker=use_reranker_inspect,
                )

            rows = res.get("rows") or []
            err = res.get("error")
            if err:
                st.error(err)
            if not rows:
                st.warning("No rows returned from inspect_retrieval.")
            else:
                # ---- Filters by doc_type / section_title ----
                doc_types = sorted(
                    {
                        (r.get("meta") or {}).get("doc_type", "")
                        for r in rows
                        if (r.get("meta") or {}).get("doc_type")
                    }
                )
                sec_titles = sorted(
                    {
                        (r.get("meta") or {}).get("section_title", "")
                        for r in rows
                        if (r.get("meta") or {}).get("section_title")
                    }
                )
                dt_filter = []
                st_filter = []

                if doc_types or sec_titles:
                    st.markdown("#### Row filters")
                    cf1, cf2 = st.columns(2)
                    with cf1:
                        dt_filter = st.multiselect(
                            "Filter by doc_type",
                            options=doc_types,
                            default=doc_types,
                        )
                    with cf2:
                        st_filter = st.multiselect(
                            "Filter by section title",
                            options=sec_titles,
                            default=sec_titles,
                        )

                def _match_row(r):
                    m = r.get("meta") or {}
                    if dt_filter and m.get("doc_type") not in dt_filter:
                        return False
                    if st_filter and m.get("section_title") not in st_filter:
                        return False
                    return True

                rows_f = [r for r in rows if _match_row(r)]

                st.markdown("#### Timing (ms)")
                st.json(res.get("timing_ms", {}))

                st.markdown("#### Settings")
                st.json(res.get("settings", {}))

                st.markdown("#### Index info")
                st.json(res.get("index", {}))

                if not rows_f:
                    st.warning("No rows match the current doc_type/section filters.")
                else:
                    # table view
                    table = []
                    for r in rows_f:
                        m = r.get("meta", {}) or {}
                        table.append(
                            {
                                "rank": r.get("rank"),
                                "idx": r.get("idx"),
                                "source": m.get("source", ""),
                                "page": m.get("page"),
                                "doc_type": m.get("doc_type", ""),
                                "section_title": m.get("section_title", ""),
                                "char_start": m.get("char_start"),
                                "char_end": m.get("char_end"),
                                "faiss_raw": r.get("faiss_raw"),
                                "bm25_raw": r.get("bm25_raw"),
                                "dense_norm": r.get("dense_norm"),
                                "bm25_norm": r.get("bm25_norm"),
                                "hybrid": r.get("hybrid_score"),
                                "rerank": r.get("rerank_score"),
                            }
                        )

                    df = pd.DataFrame(table)
                    st.markdown("#### Top-k candidate scores")
                    st.dataframe(df, use_container_width=True)

                    # chunk previews
                    st.markdown("#### Chunk previews")
                    MAX_PREVIEW_CHARS = 3000
                    for r in rows_f:
                        m = r.get("meta", {}) or {}
                        src = m.get("source", "")
                        page = m.get("page")
                        page_display = "–" if page in (None, "", 0) else str(page)
                        label = f"{r.get('rank')}. {src}"
                        if page_display != "–":
                            label += f" (page {page_display})"

                        badge_parts = []
                        dt = m.get("doc_type")
                        if dt:
                            badge_parts.append(str(dt))
                        stitle = m.get("section_title")
                        if stitle:
                            badge_parts.append(str(stitle))
                        if badge_parts:
                            label += "  [" + " | ".join(badge_parts) + "]"

                        cs = m.get("char_start")
                        ce = m.get("char_end")
                        if cs is None or ce is None:
                            range_display = "–"
                        else:
                            range_display = f"{cs}–{ce}"

                        with st.expander(label):
                            st.markdown("**Scores**")
                            st.markdown(
                                f"- FAISS raw: `{r.get('faiss_raw')}`  \n"
                                f"- BM25 raw: `{r.get('bm25_raw')}`  \n"
                                f"- dense_norm: `{r.get('dense_norm')}`  \n"
                                f"- bm25_norm: `{r.get('bm25_norm')}`  \n"
                                f"- hybrid_score: `{r.get('hybrid_score')}`  \n"
                                f"- rerank_score: `{r.get('rerank_score')}`"
                            )
                            st.markdown("**Meta**")
                            st.markdown(
                                f"- idx: `{r.get('idx')}`  \n"
                                f"- page: `{page_display}`  \n"
                                f"- char range: `{range_display}`  \n"
                                f"- doc_type: `{m.get('doc_type')}`  \n"
                                f"- section_title: `{m.get('section_title')}`  \n"
                                f"- section_level: `{m.get('section_level')}`  \n"
                                f"- chunk_in_section: `{m.get('chunk_in_section')}`"
                            )
                            if st.button(
                                "🔍 Open in Explorer",
                                key=f"inspect_open_explorer_{r.get('idx')}_{r.get('rank')}",
                                help="Open this chunk in the Explorer tab (pre-filtered).",
                            ):
                                st.session_state["explorer_source"] = src
                                st.session_state["explorer_char_start"] = cs
                                st.session_state["explorer_char_end"] = ce
                                st.toast(
                                    "Explorer filters updated for this chunk. Switch to the Explorer tab."
                                )
                            st.markdown("---")
                            chunk = r.get("chunk", "") or ""
                            if len(chunk) > MAX_PREVIEW_CHARS:
                                preview = (
                                    chunk[:MAX_PREVIEW_CHARS]
                                    + "\n\n… [truncated in UI only]"
                                )
                            else:
                                preview = chunk
                            st.markdown(preview)


# ========= PERFORMANCE TAB =========
with tab_perf:
    st.subheader("⚡ Performance Profiler")

    df_perf, err_perf = load_perf_df()
    if err_perf:
        st.info(err_perf)
    elif df_perf is None or df_perf.empty:
        st.info("No performance logs yet. Ask something in the Chat tab first.")
    else:
        n_rows = len(df_perf)

        # Safe slider bounds, even when n_rows < 10
        if n_rows <= 10:
            min_v = 1
            max_v = n_rows
            default_v = n_rows
        else:
            min_v = 10
            max_v = min(500, n_rows)
            default_v = min(100, n_rows)

        # Controls
        col_ctrl1, col_ctrl2 = st.columns([2, 1])
        with col_ctrl1:
            # Safe slider & fallback
            if n_rows <= 1:
                last_n = 1
                st.caption("Only one performance event logged so far.")
            else:
                last_n = st.slider(
                    "Number of recent events to analyze",
                    min_value=min_v,
                    max_value=max_v,
                    value=default_v,
                )
            event_filter = st.multiselect(
                "Event types",
                options=sorted(df_perf["event"].unique().tolist()),
                default=sorted(df_perf["event"].unique().tolist()),
            )
        with col_ctrl2:
            show_llm_only = st.checkbox(
                "Hide LLM-only events (no index)",
                value=False,
                help="Filter out answer_llm_only events to focus on RAG performance.",
            )
            show_raw_table = st.checkbox(
                "Show full raw table",
                value=False,
                help="Show all columns in a raw table.",
            )

        df_view = df_perf.copy()
        if event_filter:
            df_view = df_view[df_view["event"].isin(event_filter)]
        if show_llm_only:
            df_view = df_view[df_view["event"] != "answer_llm_only"]

        df_view = df_view.tail(last_n)
        if df_view.empty:
            st.warning("No events match the current filters.")
        else:
            # Summary metrics
            st.markdown("### Latency Summary (ms)")
            lat = df_view["total_ms"].dropna()
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric(
                    "Average total",
                    f"{lat.mean():.1f}" if not lat.empty else "–",
                )
            with col_m2:
                st.metric(
                    "Median total (p50)",
                    f"{lat.median():.1f}" if not lat.empty else "–",
                )
            with col_m3:
                st.metric(
                    "p90 total",
                    f"{lat.quantile(0.9):.1f}" if not lat.empty else "–",
                )
            with col_m4:
                st.metric("Events", f"{len(df_view)}")

            st.markdown("#### Stage Breakdown (averages)")
            stage_cols = [
                "retrieve_ms",
                "rerank_ms",
                "llm_ms",
                "llm_expand_ms",
            ]
            avg_stage = (
                df_view[stage_cols].mean().rename("avg_ms").to_frame()
                if not df_view.empty
                else None
            )
            if avg_stage is not None:
                st.bar_chart(avg_stage)

            # Time series
            st.markdown("#### Total latency over time")
            ts_df = df_view.dropna(subset=["ts", "total_ms"]).set_index("ts")[
                ["total_ms"]
            ]
            if not ts_df.empty:
                st.line_chart(ts_df)
            else:
                st.caption("Not enough timestamps to plot a time series.")

            # Light table
            st.markdown("#### Recent events")
            cols_basic = [
                "ts",
                "event",
                "intent",
                "total_ms",
                "retrieve_ms",
                "rerank_ms",
                "llm_ms",
                "top_k_used",
                "use_reranker",
                "use_hybrid",
                "use_mmr",
                "index_type",
                "using_gpu_query",
                "n_candidates",
                "n_sources",
                "answer_len_chars",
            ]
            df_small = df_view[cols_basic]
            st.dataframe(df_small, use_container_width=True)

            # Optional raw table
            if show_raw_table:
                st.markdown("#### Full raw DataFrame")
                st.dataframe(df_view, use_container_width=True)

            # Tail of raw JSON for debugging
            with st.expander("Show raw JSONL tail"):
                lh = logs_health()
                if lh.get("tail"):
                    st.code("\n".join(lh["tail"]), language="json")
                else:
                    st.caption("No tail available yet.")

# ========= HEALTH TAB =========
with tab_health:
    st.subheader("System & Runtime Health")

    col1, col2, col3 = st.columns(3)

    # Index / FAISS
    with col1:
        st.markdown("#### Index / FAISS")
        ih = index_health(STORE_DIR)
        idx_badge = "🟢 Ready" if ih["has_index"] else "🔴 No index"
        st.markdown(f"**Status:** {idx_badge}")
        st.markdown(
            f"- Chunks: **{ih['chunks']}**  \n"
            f"- Dimensionality: **{ih['dim']}**  \n"
            f"- Index file present: **{ih['has_index']}**"
        )
        if ih.get("params"):
            p = ih["params"]
            idx_type = (
                p.get("type_final")
                or p.get("type")
                or p.get("type_requested")
                or "unknown"
            )
            gpu_build = p.get("gpu_build")
            st.markdown(
                f"- Type: **{idx_type}**  \n"
                f"- Built on GPU: **{bool(gpu_build)}**  \n"
                f"- n_total: **{p.get('n_total', '?')}**"
            )
            if "nlist" in p:
                st.markdown(f"- nlist: **{p['nlist']}**")
            if "nprobe" in p:
                st.markdown(f"- nprobe: **{p['nprobe']}**")
            st.markdown("**Raw FAISS params:**")
            st.code(json.dumps(p, indent=2, ensure_ascii=False), language="json")
        else:
            st.info("No `faiss_params.json` found yet.")

    # GPU / CUDA
    with col2:
        st.markdown("#### GPU / CUDA")
        gh = gpu_health()
        torch_badge = "🟢 torch" if gh.get("torch_available") else "🔴 torch not found"
        cuda_badge = (
            "🟢 CUDA available" if gh.get("cuda_available") else "🔴 CUDA not available"
        )
        st.markdown(f"{torch_badge}  \n{cuda_badge}")
        st.markdown(f"- Device count: **{gh.get('device_count', 0)}**")
        devs = gh.get("devices") or []
        if devs:
            for d in devs:
                st.markdown(
                    f"- `cuda:{d['id']}` — **{d.get('name','?')}**  \n"
                    f"  total: {d.get('memory_total_mb','?')} MB, "
                    f"used: {d.get('memory_used_mb','?')} MB, "
                    f"free: {d.get('memory_free_mb','?')} MB"
                )
        if gh.get("nvidia_smi"):
            st.markdown("**nvidia-smi summary:**")
            st.code(json.dumps(gh["nvidia_smi"], indent=2, ensure_ascii=False), "json")
        if gh.get("torch_error") or gh.get("nvidia_smi_error"):
            st.caption(
                f"torch error: {gh.get('torch_error','-')}  \n"
                f"nvidia-smi error: {gh.get('nvidia_smi_error','-')}"
            )

    # Ollama + logs
    with col3:
        st.markdown("#### Ollama")
        oh = ollama_health()
        if oh.get("ok"):
            st.markdown(f"🟢 Connected to **{oh['base_url']}**")
            st.markdown(f"Available models: `{', '.join(oh.get('models') or [])}`")
        else:
            st.markdown("🔴 Ollama not reachable")
            st.caption(f"Base URL: {oh.get('base_url')}  \nError: {oh.get('error')}")

        st.markdown("---")
        st.markdown("#### RAG JSONL Logs")
        lh = logs_health()
        if not lh["exists"]:
            st.info(
                f"No log file yet. It will be created automatically at:\n`{lh['path']}`\n"
                "once you start asking questions in the Chat tab."
            )
        else:
            st.markdown(
                f"- Path: `{lh['path']}`  \n"
                f"- Size: **{lh['size_kb']} KB**  \n"
                f"- Lines: **{lh['num_lines']}**"
            )
            if lh.get("error"):
                st.caption(f"Error reading file: {lh['error']}")
            if lh.get("tail"):
                st.markdown("**Last events (tail):**")
                st.code("\n".join(lh["tail"]), language="json")


# ========= EXPLORER TAB =========
with tab_explore:
    st.subheader("📑 Document Explorer")

    meta_p = STORE_DIR / "meta.pkl"
    if not meta_p.exists():
        st.info("No index yet. Rebuild in the Documents tab.")
    else:
        import pickle

        meta = pickle.load(open(meta_p, "rb"))
        metas = meta.get("metas") or []
        chunks = meta.get("chunks") or []

        if not metas or not chunks or len(metas) != len(chunks):
            st.error(
                "meta.pkl is in an unexpected format (metas/chunks length mismatch). "
                "Try clearing cache + manifest and rebuilding the index."
            )
        else:
            rows = []
            for i, (m, chunk_text) in enumerate(zip(metas, chunks)):
                txt = chunk_text or ""
                rows.append(
                    {
                        "idx": i,
                        "source": m.get("source", ""),
                        "page": m.get("page"),
                        "char_start": m.get("char_start"),
                        "char_end": m.get("char_end"),
                        "len": len(txt),
                        "text": txt,
                        "doc_type": m.get("doc_type", ""),
                        "section_title": m.get("section_title", ""),
                        "section_level": m.get("section_level"),
                        "chunk_in_section": m.get("chunk_in_section"),
                    }
                )

            df_ce = pd.DataFrame(rows)

            # --- Filters & options ---
            colA, colB, colC = st.columns([2, 2, 1])

            # default source from session_state (set by Chat / Inspect)
            source_options = ["(all)"] + sorted(df_ce["source"].unique().tolist())
            default_source = st.session_state.get("explorer_source")
            if default_source and default_source in source_options:
                default_source_value = default_source
            else:
                default_source_value = "(all)"

            with colA:
                file_filter = st.selectbox(
                    "Filter by source file",
                    options=source_options,
                    index=source_options.index(default_source_value),
                )

            default_query = st.session_state.get("inspect_query", "")

            with colB:
                use_inspect_q = st.checkbox(
                    "Use Inspect tab query (if any)",
                    value=bool(default_query),
                    help="When enabled, the search box is prefilled with the query from the Inspect tab.",
                )
                q_local = st.text_input(
                    "Local search (substring / regex)",
                    value=default_query if use_inspect_q else "",
                    placeholder="Search inside chunk text...",
                    key="doc_explorer_query",
                )

            with colC:
                only_with_term = st.checkbox(
                    "Only chunks with term",
                    value=bool(default_query),
                    help="Show only chunks that contain the search term.",
                )
                expand_all = st.checkbox(
                    "Expand all",
                    value=False,
                    help="Show full text for all chunks without collapsing.",
                )

            df_view = df_ce.copy()

            if file_filter != "(all)":
                df_view = df_view[df_view["source"] == file_filter]

            # filter by query (substring/regex)
            if q_local.strip():
                pattern = q_local.strip()
                try:
                    df_view = df_view[
                        df_view["text"]
                        .astype(str)  # <── tambahin ini
                        .str.contains(pattern, case=False, regex=True)
                    ]
                except Exception:
                    # fallback: simple substring search
                    df_view = df_view[
                        df_view["text"]
                        .astype(str)  # <── dan ini
                        .str.lower()
                        .str.contains(pattern.lower(), na=False)
                    ]

            elif only_with_term:
                # if user checked this but no query, do nothing special
                pass

            st.caption(f"Chunks after filter: {len(df_view)}")

            # compact table
            st.dataframe(
                df_view[["idx", "source", "page", "len"]],
                use_container_width=True,
            )

            # detailed chunk view
            for _, r in df_view.iterrows():
                page = r.get("page")
                label = f"{int(r['idx'])}. {r['source']}"
                if page is not None and str(page) != "nan":
                    try:
                        label += f" (page {int(page)})"
                    except Exception:
                        label += f" (page {page})"

                with st.expander(label, expanded=expand_all):
                    st.markdown("**Meta**")
                    st.markdown(
                        f"- idx: `{r['idx']}`  \n"
                        f"- page: `{page}`  \n"
                        f"- char range: `{r.get('char_start')}–{r.get('char_end')}`  \n"
                        f"- length: `{r['len']}` chars  \n"
                        f"- source: `{r['source']}`  \n"
                        f"- doc_type: `{r.get('doc_type')}`  \n"
                        f"- section_title: `{r.get('section_title')}`  \n"
                        f"- section_level: `{r.get('section_level')}`  \n"
                        f"- chunk_in_section: `{r.get('chunk_in_section')}`"
                    )
                    st.markdown("---")
                    st.markdown(r["text"])

            # export filtered view
            if st.button("⬇ Export filtered chunks to JSON"):
                st.download_button(
                    "Download JSON",
                    data=df_view.to_json(orient="records", force_ascii=False, indent=2),
                    file_name="chunks_filtered.json",
                    mime="application/json",
                )

# ========= MODEL PLAYGROUND =========
with tab_model:
    st.subheader("🧠 Model Playground (LLM-only)")

    from core.llm.ollama import chat, chat_stream

    sys_prompt = st.text_area(
        "System prompt", value="You are a helpful AI assistant.", height=120
    )
    user_prompt = st.text_area(
        "User message",
        value="Explain large language models in simple words.",
        height=180,
    )

    colM1, colM2, colM3 = st.columns(3)
    with colM1:
        temp = st.slider("temperature", 0.0, 2.0, 0.7, step=0.05)
    with colM2:
        max_tokens = st.slider("max_tokens", 64, 4096, 768, step=16)
    with colM3:
        streaming = st.checkbox("Streaming mode", True)

    run_btn = st.button("Run model", type="primary")

    if run_btn and user_prompt.strip():
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if not streaming:
            with st.spinner("Running..."):
                out = chat(msgs, temperature=temp, max_tokens=max_tokens)
            st.markdown("### Output")
            st.write(out)
        else:
            st.session_state["play_text"] = ""
            box = st.empty()
            stop = st.button("Stop")

            with st.spinner("Streaming..."):
                for delta in chat_stream(msgs, temperature=temp, max_tokens=max_tokens):
                    if stop:
                        break
                    st.session_state["play_text"] += delta
                    box.markdown(st.session_state["play_text"])
