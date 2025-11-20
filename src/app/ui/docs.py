# src/app/ui/docs.py
from __future__ import annotations

from pathlib import Path
import os
import json
import time

import streamlit as st

from core.ingest_pipeline import (
    build_index,
    clear_cache,
    _load_manifest,
    _save_manifest,
    _rel,
)
from core.rag_chain import reload_index
from utils.index_utils import (
    index_health,
    set_embed_env,
    build_faiss_overrides,
)


def _mark_file_for_rebuild(path: Path):
    """
    Hapus entry file ini dari manifest.json supaya build_index()
    menganggapnya NEW dan re-embed file ini saja (yang lain reuse cache).
    """
    manifest = _load_manifest()
    files = manifest.get("files") or {}
    relp = _rel(path)

    if relp in files:
        files.pop(relp, None)
        manifest["files"] = files
        _save_manifest(manifest)
        print(f"[docs] mark_for_rebuild: {relp}")
    else:
        print(f"[docs] mark_for_rebuild: {relp} not in manifest (already new?)")


def do_rebuild(incremental: bool, overrides: dict):
    """
    Helper untuk rebuild index + update UI progress bar.
    """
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
            incremental=incremental,
            progress_cb=progress_cb,
            faiss_overrides=overrides,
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


def render_docs_tab(DATA_DIR: Path, STORE_DIR: Path):
    """
    Isi tab Documents: upload, index controls, advanced settings,
    daftar dokumen (CRUD + rebuild per-file), dan last rebuild details.
    """

    # 🔹 1) Upload section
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
            help=(
                "If checked: files with the same name will be overwritten. "
                "If unchecked, a unique suffix will be added to the new file."
            ),
        )
        auto_rebuild = st.checkbox(
            "Auto rebuild after upload (basic settings)",
            True,
            help="After upload finishes, automatically trigger a basic incremental rebuild.",
        )

    uploaded = False
    if files:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = DATA_DIR / f.name
            if dst.exists() and not overwrite:
                stem = dst.stem
                ext = dst.suffix
                k = 1
                while True:
                    cand = dst.with_name(f"{stem}_{k}{ext}")
                    if not cand.exists():
                        dst = cand
                        break
                    k += 1
            with open(dst, "wb") as out_f:
                out_f.write(f.read())
        st.success(f"Uploaded {len(files)} file(s) into the document store.")
        uploaded = True

    # 🔹 2) Basic Index controls (Rebuild, Clear cache)
    st.markdown("---")
    st.subheader("Index")

    colA, colB, colC = st.columns([1, 1, 2])
    with colA:
        incremental = st.checkbox(
            "Incremental rebuild (basic)",
            True,
            help=(
                "If enabled, only new/changed documents are re-embedded on rebuild. "
                "Unchanged documents reuse cached embeddings."
            ),
        )
        if st.button(
            "🔁 Rebuild Index (basic)",
            help="Rebuild FAISS index using basic settings (no advanced FAISS tuning).",
        ):
            do_rebuild(incremental=incremental, overrides={})

    with colB:
        st.markdown("Cache / manifest")
        colB1, colB2 = st.columns(2)
        with colB1:
            if st.button(
                "🧼 Clear Cache",
                help=(
                    "Delete all embedding cache. "
                    "Next rebuild will re-embed all files, but keep manifest."
                ),
            ):
                info = clear_cache(remove_manifest=False)
                st.success(
                    f"Cache cleared. Removed cached files: {info['removed_files']}"
                )
        with colB2:
            if st.button(
                "🧼 Clear Cache + Manifest",
                help=(
                    "Delete all embedding cache and the manifest. "
                    "Next rebuild behaves like the first run (full re-embed of all files)."
                ),
            ):
                info = clear_cache(remove_manifest=True)
                st.success(
                    f"Cache & manifest cleared (cache files: {info['removed_files']}, "
                    f"manifest removed: {info['manifest_removed']}). "
                    f"Next rebuild will be a full re-embed."
                )

    # Auto rebuild setelah upload (kalau diminta)
    if files and auto_rebuild and uploaded:
        st.info("Auto rebuild after upload (basic settings).")
        do_rebuild(incremental=incremental, overrides={})

    # 🔹 3) Advanced settings (embedding & FAISS)
    st.markdown("---")
    with st.expander("Advanced: Embedding & FAISS settings"):
        st.markdown("#### Current index")
        hc_adv = index_health(STORE_DIR)
        st.write(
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
            help="Device used for embeddings:\n- auto: use CUDA if available\n- cuda: force GPU\n- cpu: CPU only.",
        )
        emb_dtype = st.selectbox(
            "EMBED_DTYPE",
            ["fp16", "fp32"],
            index=0,
            help="Embedding dtype: fp16 (faster, less memory, GPU only) or fp32.",
        )
        emb_batch = st.slider(
            "EMBED_BATCH_BASE",
            8,
            512,
            int(os.getenv("EMBED_BATCH_BASE", "128")),
            help="Base batch size for embedding. Higher = faster but may risk OOM.",
        )
        torch_threads = st.slider(
            "TORCH_NUM_THREADS",
            1,
            32,
            int(os.getenv("TORCH_NUM_THREADS", "8")),
            help="Number of CPU threads used when on CPU. Has no effect on GPU.",
        )

        st.markdown("#### FAISS settings")
        faiss_type = st.selectbox(
            "FAISS_TYPE",
            ["auto", "flat", "ivf", "ivf_pq", "hnsw"],
            index=0,
            help=(
                "Index type:\n"
                "- auto: choose based on #chunks\n"
                "- flat: exact search\n"
                "- ivf: inverted index\n"
                "- ivf_pq: IVF + product quantization\n"
                "- hnsw: HNSW graph"
            ),
        )

        use_gpu_build = st.checkbox(
            "Build index on GPU (if available)",
            value=True,
            help="If checked and GPU is available, FAISS index will be built on GPU.",
        )
        gpu_id = st.number_input(
            "FAISS_DEVICE (GPU id)",
            0,
            7,
            int(os.getenv("FAISS_DEVICE", "0")),
            help="GPU device id to use for FAISS build (if GPU build is enabled).",
        )

        st.markdown("##### HNSW params")
        hnsw_m = st.number_input(
            "HNSW_M",
            4,
            128,
            int(os.getenv("HNSW_M", "32")),
            help="Number of neighbors in HNSW graph.",
        )
        hnsw_efc = st.number_input(
            "HNSW_EFCONSTRUCT",
            8,
            1024,
            int(os.getenv("HNSW_EFCONSTRUCT", "200")),
            help="HNSW efConstruction: build-time accuracy vs speed.",
        )
        hnsw_efs = st.number_input(
            "HNSW_EFSEARCH",
            8,
            1024,
            int(os.getenv("HNSW_EFSEARCH", "64")),
            help="HNSW efSearch: search-time accuracy vs speed.",
        )

        st.markdown("##### IVF / IVFPQ params")
        nlist_ui = st.number_input(
            "IVF/IVFPQ nlist (desired)",
            16,
            65536,
            int(os.getenv("IVF_NLIST", os.getenv("IVFPQ_NLIST", "4096"))),
            help="Desired number of Voronoi cells (clusters). Will be clamped based on dataset size.",
        )
        nprobe_ui = st.number_input(
            "IVF/IVFPQ nprobe",
            1,
            1024,
            int(os.getenv("IVF_NPROBE", os.getenv("IVFPQ_NPROBE", "32"))),
            help="How many clusters to probe at query time. Higher = more accurate, slower.",
        )
        pq_m = st.number_input(
            "IVFPQ_M (subvectors)",
            4,
            128,
            int(os.getenv("IVFPQ_M", "64")),
            help="Number of sub-vectors for product quantization.",
        )
        pq_bits = st.number_input(
            "IVFPQ_BITS",
            4,
            16,
            int(os.getenv("IVFPQ_BITS", "8")),
            help="Bits per sub-vector for product quantization.",
        )
        pq_min_chunks = st.number_input(
            "FAISS_PQ_MIN_CHUNKS",
            0,
            1_000_000,
            int(os.getenv("FAISS_PQ_MIN_CHUNKS", "8000")),
            help="Minimum #chunks to use IVFPQ, otherwise fallback to FLAT/IVF.",
        )

        force_type = st.checkbox(
            "FAISS_FORCE_TYPE",
            value=os.getenv("FAISS_FORCE_TYPE", "0") == "1",
            help="Force FAISS_TYPE even if dataset small (skip auto fallback).",
        )

        if st.button("🔁 Rebuild Index (advanced settings)"):
            # Apply embedding env
            set_embed_env(emb_device, emb_dtype, emb_batch, torch_threads)

            overrides = build_faiss_overrides(
                faiss_type=faiss_type,
                use_gpu_build=use_gpu_build,
                gpu_id=gpu_id,
                hnsw_m=hnsw_m,
                hnsw_efc=hnsw_efc,
                hnsw_efs=hnsw_efs,
                nlist_ui=nlist_ui,
                nprobe_ui=nprobe_ui,
                pq_m=pq_m,
                pq_bits=pq_bits,
                pq_min_chunks=pq_min_chunks,
                force_type=force_type,
                n_chunks=index_health(STORE_DIR)["chunks"],
            )
            do_rebuild(incremental=True, overrides=overrides)

    # 🔹 4) Current documents (CRUD + per-file rebuild + open in Explorer)
    st.markdown("---")
    st.markdown("### Documents in library")

    if not DATA_DIR.exists():
        st.info("Data folder does not exist yet. Upload some documents to create it.")
        return

    files = sorted(
        [p for p in DATA_DIR.iterdir() if p.is_file()],
        key=lambda p: p.name.lower(),
    )

    if not files:
        st.info("No documents in data folder yet. Upload some files above.")
    else:
        import pandas as pd
        import datetime as dt

        rows = []
        for p in files:
            stat = p.stat()
            rows.append(
                {
                    "name": p.name,
                    "size_kb": round(stat.st_size / 1024.0, 1),
                    "modified": stat.st_mtime,
                    "path": str(p),
                }
            )

        df_files = pd.DataFrame(rows)
        df_files["modified"] = df_files["modified"].apply(
            lambda ts: dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        )

        st.dataframe(
            df_files[["name", "size_kb", "modified"]],
            use_container_width=True,
        )

        st.markdown("### File actions")

        for p in files:
            col1, col2, col3, col4 = st.columns([4, 2, 2, 2])

            with col1:
                st.write(f"**{p.name}**  \n`{p}`")

            # Delete + Explorer
            with col2:
                if st.button(
                    "🗑 Delete",
                    key=f"del_{p.name}",
                    help="Delete this file from data folder.",
                ):
                    try:
                        p.unlink()
                        st.success(f"Deleted: {p.name}")
                        st.experimental_rerun()
                    except Exception as e:
                        st.error(f"Failed to delete {p.name}: {e}")

                if st.button(
                    "🔍 Explorer",
                    key=f"expl_{p.name}",
                    help="Open this document in the Explorer tab.",
                ):
                    st.session_state["explorer_source"] = p.name
                    st.toast(
                        f"Explorer source set to `{p.name}`. Switch to the Explorer tab."
                    )

            # Per-file rebuild (basic + advanced)
            with col3:
                if st.button(
                    "♻ Rebuild (basic)",
                    key=f"rebuild_basic_{p.name}",
                    help="Rebuild index but force re-embed ONLY this document (others reuse cache).",
                ):
                    _mark_file_for_rebuild(p)
                    st.info(f"Marked `{p.name}` for re-embed. Running basic rebuild...")
                    do_rebuild(incremental=True, overrides={})

                if st.button(
                    "⚙ Rebuild (advanced)",
                    key=f"rebuild_adv_{p.name}",
                    help="Use current advanced embedding/FAISS settings, but re-embed ONLY this document.",
                ):
                    _mark_file_for_rebuild(p)
                    st.info(
                        f"Marked `{p.name}` for re-embed. Running advanced rebuild..."
                    )
                    set_embed_env(emb_device, emb_dtype, emb_batch, torch_threads)
                    overrides = build_faiss_overrides(
                        faiss_type=faiss_type,
                        use_gpu_build=use_gpu_build,
                        gpu_id=gpu_id,
                        hnsw_m=hnsw_m,
                        hnsw_efc=hnsw_efc,
                        hnsw_efs=hnsw_efs,
                        nlist_ui=nlist_ui,
                        nprobe_ui=nprobe_ui,
                        pq_m=pq_m,
                        pq_bits=pq_bits,
                        pq_min_chunks=pq_min_chunks,
                        force_type=force_type,
                        n_chunks=index_health(STORE_DIR)["chunks"],
                    )
                    do_rebuild(incremental=True, overrides=overrides)

            # Rename
            with col4:
                new_name = st.text_input(
                    "Rename to",
                    value=p.name,
                    key=f"rename_{p.name}",
                    label_visibility="collapsed",
                )
                if st.button(
                    "✏️ Rename",
                    key=f"btn_rename_{p.name}",
                    help="Rename this file.",
                ):
                    try:
                        target = p.with_name(new_name)
                        if target.exists():
                            st.error(f"Target name already exists: {new_name}")
                        else:
                            p.rename(target)
                            st.success(f"Renamed to: {new_name}")
                            st.experimental_rerun()
                    except Exception as e:
                        st.error(f"Failed to rename {p.name}: {e}")

    # 🔹 5) Last rebuild details
    st.markdown("---")
    st.markdown("#### Last rebuild details")
    last_stats = st.session_state.get("last_build_stats")
    if not last_stats:
        st.info("No rebuild has been run in this session yet.")
    else:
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
