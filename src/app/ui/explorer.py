# src/app/ui/explorer.py
from __future__ import annotations

from pathlib import Path
import pickle
import json

import pandas as pd
import streamlit as st


def _resolve_file_path(raw_source: str, data_dir: Path) -> Path | None:
    """
    Coba tebak lokasi file asli dari metadata `source`.
    """
    if not raw_source:
        return None

    p = Path(raw_source)

    # 1) absolute path
    if p.is_absolute() and p.exists():
        return p

    # 2) relatif terhadap data_dir
    cand = data_dir / p
    if cand.exists():
        return cand

    # 3) hanya nama file saja
    cand2 = data_dir / p.name
    if cand2.exists():
        return cand2

    return None


def render_explorer_tab(store_dir: Path, data_dir: Path) -> None:
    """
    Document Explorer (ringan):
    - Telusuri semua chunk dari meta.pkl
    - Filter by file (source)
    - Cari substring / regex
    - Fokus chunk berdasarkan explorer_source + char_start/end
    - Untuk file asli: hanya sediakan tombol Download, tanpa preview.
    """

    st.subheader("📑 Document Explorer")

    meta_p = store_dir / "meta.pkl"
    if not meta_p.exists():
        st.info("No index yet. Rebuild index in the Documents tab.")
        return

    # ==== Load meta ====
    try:
        meta = pickle.load(open(meta_p, "rb"))
    except Exception as e:
        st.error(f"Failed to read meta.pkl: {e}")
        return

    metas = meta.get("metas") or []
    chunks = meta.get("chunks") or []

    if not metas or not chunks or len(metas) != len(chunks):
        st.error(
            "Invalid meta.pkl — metas/chunks length mismatch.\n"
            "Coba clear cache + manifest, lalu rebuild index."
        )
        return

    # ==== Build DataFrame: 1 baris per chunk ====
    rows = []
    for i, (m, text) in enumerate(zip(metas, chunks)):
        rows.append(
            {
                "idx": i,
                "source": m.get("source", ""),
                "page": m.get("page"),
                "char_start": m.get("char_start"),
                "char_end": m.get("char_end"),
                "len": len(text or ""),
                "text": text or "",
                "doc_type": m.get("doc_type", ""),
                "section_title": m.get("section_title", ""),
                "section_level": m.get("section_level"),
                "chunk_in_section": m.get("chunk_in_section"),
            }
        )

    df = pd.DataFrame(rows)

    # ==== Fokus dari session_state (source + char range) ====
    focus_source = st.session_state.get("explorer_source")
    focus_start = st.session_state.get("explorer_char_start")
    focus_end = st.session_state.get("explorer_char_end")

    # ==== Filters ====
    st.markdown("### Filters")

    source_list = ["(all)"] + sorted(df["source"].unique())
    default_src = focus_source or st.session_state.get("explorer_source")
    src_index = source_list.index(default_src) if default_src in source_list else 0

    colA, colB, colC = st.columns([2, 2, 1])

    with colA:
        src_filter = st.selectbox(
            "Source file",
            options=source_list,
            index=src_index,
        )

    with colB:
        use_q = st.checkbox(
            "Use Inspect tab query (if exists)",
            value=bool(st.session_state.get("inspect_query")),
        )
        q_text = st.text_input(
            "Search term (regex / substring)",
            value=st.session_state.get("inspect_query") if use_q else "",
            key="explorer_query",
        )

    with colC:
        only_containing = st.checkbox(
            "Only show chunks containing term",
            value=bool(q_text),
        )
        expand_all = st.checkbox("Expand all", value=False)

    # ==== Apply filter ====
    df_view = df.copy()

    # filter per source
    if src_filter != "(all)":
        df_view = df_view[df_view["source"] == src_filter]

    # filter per query
    if q_text.strip():
        pattern = q_text.strip()
        try:
            df_view = df_view[
                df_view["text"]
                .astype(str)
                .str.contains(pattern, case=False, regex=True)
            ]
        except Exception:
            # fallback: substring
            df_view = df_view[
                df_view["text"]
                .astype(str)
                .str.lower()
                .str.contains(pattern.lower(), na=False)
            ]
    elif only_containing:
        # kalau ceklist tapi query kosong → no-op
        pass

    # ==== Tandai chunk fokus berdasarkan char range (kalau ada) ====
    df_view["__is_focus"] = False
    if (
        focus_source
        and focus_start is not None
        and focus_end is not None
        and not df_view.empty
    ):

        def _overlaps(row):
            if row["source"] != focus_source:
                return False
            cs = row["char_start"]
            ce = row["char_end"]
            if cs is None or ce is None:
                return False
            # overlap interval [cs, ce) dengan [focus_start, focus_end)
            return not (ce <= focus_start or cs >= focus_end)

        df_view["__is_focus"] = df_view.apply(_overlaps, axis=1)

        # taruh focus rows di paling atas
        focus_rows = df_view[df_view["__is_focus"]]
        other_rows = df_view[~df_view["__is_focus"]]
        df_view = pd.concat([focus_rows, other_rows], ignore_index=True)

    st.caption(f"Filtered chunks: {len(df_view)}")

    # ==== Compact table ====
    st.dataframe(
        df_view[["idx", "source", "page", "len", "__is_focus"]],
        use_container_width=True,
    )

    # ==== Chunk details + simple download ====
    st.markdown("---")
    st.markdown("### Chunk details")

    for _, row in df_view.iterrows():
        is_focus = bool(row.get("__is_focus", False))
        label = f"{row['idx']}. {row['source']}"
        page = row["page"]
        if page is not None and str(page) != "nan":
            label += f" (page {page})"
        if is_focus:
            label = "⭐ " + label

        with st.expander(label, expanded=(expand_all or is_focus)):
            st.markdown("#### Meta")
            st.markdown(
                f"- idx: `{row['idx']}`  \n"
                f"- source: `{row['source']}`  \n"
                f"- page: `{page}`  \n"
                f"- char range: `{row['char_start']}`–`{row['char_end']}`  \n"
                f"- length: `{row['len']} chars`  \n"
                f"- doc_type: `{row['doc_type']}`  \n"
                f"- section_title: `{row['section_title']}`  \n"
                f"- section_level: `{row['section_level']}`  \n"
                f"- chunk_in_section: `{row['chunk_in_section']}`"
            )

            st.markdown("#### Chunk text")
            st.write(row["text"])

            # ==== Download file asli (tanpa preview) ====
            raw_src = row["source"]
            file_path = _resolve_file_path(raw_src, data_dir)
            if file_path is not None and file_path.exists():
                st.markdown("---")
                with open(file_path, "rb") as f:
                    data = f.read()
                st.download_button(
                    "Download source file",
                    data=data,
                    file_name=file_path.name,
                    mime="application/octet-stream",
                    key=f"dl_{file_path.name}_{int(row['idx'])}",
                )
            else:
                if raw_src:
                    st.caption(
                        f"(Could not resolve original file for source: `{raw_src}` "
                        f"in the current document library.)"
                    )

    # ==== Export filtered chunks ====
    st.markdown("---")
    if st.button("⬇ Export filtered chunks to JSON"):
        st.download_button(
            "Download JSON",
            data=df_view.drop(columns=["__is_focus"]).to_json(
                orient="records", indent=2, force_ascii=False
            ),
            file_name="chunks_filtered.json",
            mime="application/json",
        )
