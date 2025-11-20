# src/app/ui/inspect_tab.py
from __future__ import annotations

from pathlib import Path
from typing import Literal

import streamlit as st

from core.rag_chain import inspect_retrieval
from utils.index_utils import index_health


def render_inspect_tab(store_dir: Path) -> None:
    """
    Tab untuk meng-inspect proses retrieval:
    - lihat kandidat chunk
    - lihat score FAISS / BM25 / hybrid
    - lihat timing & info index.
    """
    st.subheader("Inspect Retrieval")

    # ===== Info singkat tentang index sekarang =====
    hc = index_health(store_dir)
    col_i1, col_i2 = st.columns([2, 3])
    with col_i1:
        st.markdown("**Index status**")
        st.write(
            f"- Chunks: `{hc['chunks']}`  \n"
            f"- Dim: `{hc['dim']}`  \n"
            f"- Has index: `{hc['has_index']}`"
        )
    with col_i2:
        if hc.get("params"):
            with st.expander("Show faiss_params.json"):
                st.code(
                    __safe_json(hc["params"]),
                    language="json",
                )

    st.markdown("---")

    # ===== Input query & mode =====
    st.markdown("### Query & Mode")

    q = st.text_input(
        "Query to inspect",
        value="apa kesimpulan utama penelitian?",
        help="Masukkan query yang ingin kamu cek retriealnya.",
    )

    col_q1, col_q2, col_q3 = st.columns([2, 1, 1])
    with col_q1:
        mode: Literal["hybrid", "dense", "bm25"] = st.selectbox(
            "Retrieval mode",
            ["hybrid", "dense", "bm25"],
            index=0,
            help=(
                "- **hybrid**: FAISS + BM25 + heading boost\n"
                "- **dense**: FAISS saja\n"
                "- **bm25**: BM25 saja (tanpa FAISS)"
            ),
        )
    with col_q2:
        top_k = st.slider(
            "Top-K to inspect",
            min_value=1,
            max_value=30,
            value=10,
            help="Berapa banyak hasil akhir yang mau ditampilkan.",
        )
    with col_q3:
        use_mmr = st.checkbox(
            "Use MMR",
            value=True,
            help="Gunakan MMR diversification di candidate pool.",
        )

    col_flags1, col_flags2 = st.columns([1, 1])
    with col_flags1:
        use_reranker = st.checkbox(
            "Use reranker (Cross-Encoder)",
            value=True,
            help="Kalau aktif, akan dihitung juga skor reranker (tanpa mengubah urutan).",
        )
    with col_flags2:
        show_raw_dense = st.checkbox(
            "Show raw dense scores (debug)",
            value=False,
            help="Kalau diaktifkan, tampilkan juga FAISS raw score untuk semua dokumen.",
        )

    run_btn = st.button("🔍 Run inspection", type="primary")

    st.markdown("---")

    if not run_btn:
        st.info(
            "Masukkan query lalu klik **Run inspection** untuk melihat detail retrieval."
        )
        return

    if not q.strip():
        st.warning("Query kosong. Isi query dulu.")
        return

    # ===== Panggil inspect_retrieval dari core.rag_chain =====
    with st.spinner("Running retrieval + analysis..."):
        result = inspect_retrieval(
            q,
            top_k=top_k,
            mode=mode,
            use_mmr=use_mmr,
            use_reranker=use_reranker,
        )

    rows = result.get("rows", []) or []
    timing = result.get("timing_ms", {}) or {}
    idx_info = result.get("index", {}) or {}
    settings = result.get("settings", {}) or {}
    err = result.get("error")

    if err:
        st.error(err)
        return

    # ===== Timing dan info index =====
    col_t1, col_t2 = st.columns([2, 3])
    with col_t1:
        st.markdown("#### Timing")
        if timing:
            st.write(
                "\n".join(
                    f"- **{k}**: `{v:.2f} ms`"
                    for k, v in timing.items()
                    if v is not None
                )
            )
        else:
            st.write("(no timing data)")

    with col_t2:
        st.markdown("#### Index info (from inspect)")
        lines = []
        for k in [
            "have_faiss",
            "no_index",
            "type",
            "nlist",
            "nprobe",
            "using_gpu_query",
            "faiss_use_gpu_query_env",
            "n_docs",
        ]:
            if k in idx_info:
                lines.append(f"- **{k}**: `{idx_info[k]}`")
        st.write("\n".join(lines) or "(no index info)")

    st.markdown("#### Retrieval settings (effective)")
    st.write(
        f"- mode: `{settings.get('mode')}`  \n"
        f"- top_k: `{settings.get('top_k')}`  \n"
        f"- use_mmr: `{settings.get('use_mmr')}`  \n"
        f"- use_reranker: `{settings.get('use_reranker')}`"
    )

    st.markdown("---")

    # ===== Tabel hasil top_k =====
    if not rows:
        st.warning(
            "Tidak ada hasil retrieval (rows kosong). Coba query lain atau cek index."
        )
        return

    st.markdown("### Top results")

    # ringkas untuk tabel
    table_data = []
    for r in rows:
        m = r.get("meta") or {}
        table_data.append(
            {
                "rank": r.get("rank"),
                "idx": r.get("idx"),
                "source": m.get("source"),
                "page": m.get("page"),
                "section": m.get("section_title") or m.get("section"),
                "faiss_raw": round(r.get("faiss_raw", 0.0), 4),
                "bm25_raw": round(r.get("bm25_raw", 0.0), 4),
                "heading_boost": round(r.get("heading", 0.0), 4),
                "dense_norm": round(r.get("dense_norm", 0.0), 4),
                "bm25_norm": round(r.get("bm25_norm", 0.0), 4),
                "hybrid_score": round(r.get("hybrid_score", 0.0), 4),
                "rerank_score": (
                    round(r.get("rerank_score", 0.0), 4)
                    if "rerank_score" in r
                    else None
                ),
            }
        )

    st.dataframe(table_data, use_container_width=True)

    # ===== Detail per row (lihat chunk + meta lengkap) =====
    # ===== Result details =====
    st.markdown("---")
    st.markdown("### Result details")

    for r in rows:
        meta = r.get("meta") or {}
        rank = r.get("rank")
        idx = r.get("idx")
        header = f"#{rank} — idx={idx} — {meta.get('source','(no source)')}"
        with st.expander(header):
            col_s1, col_s2 = st.columns([2, 1])
            with col_s1:
                st.markdown("**Chunk text**")
                st.write(r.get("chunk") or "(empty)")

            with col_s2:
                st.markdown("**Scores**")
                st.write(
                    f"- faiss_raw: `{r.get('faiss_raw', 0.0):.4f}`  \n"
                    f"- bm25_raw: `{r.get('bm25_raw', 0.0):.4f}`  \n"
                    f"- heading_boost: `{r.get('heading', 0.0):.4f}`  \n"
                    f"- dense_norm: `{r.get('dense_norm', 0.0):.4f}`  \n"
                    f"- bm25_norm: `{r.get('bm25_norm', 0.0):.4f}`  \n"
                    f"- hybrid_score: `{r.get('hybrid_score', 0.0):.4f}`"
                )
                if "rerank_score" in r:
                    st.write(f"- rerank_score: `{r.get('rerank_score', 0.0):.4f}`")

                st.markdown("**Meta**")
                st.code(__safe_json(meta), language="json")

                # 🔍 Open in Explorer
                if st.button(
                    "🔍 Open in Explorer",
                    key=f"inspect_expl_{rank}_{idx}",
                    help="Open this chunk in the Explorer tab (source + char range).",
                ):
                    raw_file = (
                        meta.get("file")
                        or meta.get("source")
                        or (meta.get("source", "").split(":")[0])
                    )
                    st.session_state["explorer_source"] = raw_file
                    st.session_state["explorer_char_start"] = meta.get("char_start")
                    st.session_state["explorer_char_end"] = meta.get("char_end")
                    st.toast(
                        "Explorer focus updated for this chunk. Switch to the Explorer tab."
                    )

    # ===== (Opsional) debug raw FAISS over all docs =====
    if show_raw_dense:
        with st.expander("Debug: raw dense scores (all docs)"):
            st.write(
                "Untuk saat ini, raw dense untuk **semua dokumen** tidak diekspos "
                "langsung dari `inspect_retrieval`. "
                "Kalau mau, fungsi di `rag_chain.inspect_retrieval` bisa di-extend dan ditampilkan di sini."
            )


def __safe_json(obj) -> str:
    """Utility kecil untuk pretty-print JSON tanpa error."""
    try:
        return __import__("json").dumps(obj, indent=2, ensure_ascii=False)
    except Exception:
        return str(obj)
