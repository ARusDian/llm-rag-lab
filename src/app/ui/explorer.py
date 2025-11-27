"""Document Explorer tab for inspecting stored chunks and downloading source files."""

from __future__ import annotations

from pathlib import Path
import pickle
import re

import pandas as pd
import streamlit as st


def _resolve_file_path(raw_source: str, data_dir: Path) -> Path | None:
    """
    Try to resolve the original file path for a given `source` metadata field.

    It checks:
      1. If the source is an absolute path and exists.
      2. If it is relative to `data_dir`.
      3. If only the file name exists in `data_dir`.
    """
    if not raw_source:
        return None

    p_path = Path(raw_source)

    # 1) absolute path
    if p_path.is_absolute() and p_path.exists():
        return p_path

    # 2) relative to data_dir
    candidate = data_dir / p_path
    if candidate.exists():
        return candidate

    # 3) only file name
    candidate2 = data_dir / p_path.name
    if candidate2.exists():
        return candidate2

    return None


def render_explorer_tab(store_dir: Path, data_dir: Path) -> None:
    """
    Render the Document Explorer tab.

    Features:
      - Browse all chunks from meta.pkl.
      - Filter by source file.
      - Search by substring / regex.
      - Focus specific chunks based on explorer_source + char_start/end.
      - Provide a download button for the original source file (no preview).
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements

    st.subheader("📑 Document Explorer")

    meta_path = store_dir / "meta.pkl"
    if not meta_path.exists():
        st.info("No index yet. Rebuild index in the Documents tab.")
        return

    # ==== Load meta ====
    try:
        with open(meta_path, "rb") as meta_file:
            meta = pickle.load(meta_file)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        st.error(f"Failed to read meta.pkl: {exc}")
        return

    metas = meta.get("metas") or []
    chunks = meta.get("chunks") or []

    if not metas or not chunks or len(metas) != len(chunks):
        st.error(
            "Invalid meta.pkl — metas/chunks length mismatch.\n"
            "Try clearing cache + manifest, then rebuild the index."
        )
        return

    # ==== Build DataFrame: one row per chunk ====
    rows = []
    for idx, (meta_item, text) in enumerate(zip(metas, chunks)):
        raw_source = meta_item.get("source", "") or ""
        rows.append(
            {
                "idx": idx,
                "source": raw_source,  # full path or original value (internal)
                "source_name": Path(raw_source).name if raw_source else "",  # display only
                "page": meta_item.get("page"),
                "char_start": meta_item.get("char_start"),
                "char_end": meta_item.get("char_end"),
                "len": len(text or ""),
                "text": text or "",
                "doc_type": meta_item.get("doc_type", ""),
                "section_title": meta_item.get("section_title", ""),
                "section_level": meta_item.get("section_level"),
                "chunk_in_section": meta_item.get("chunk_in_section"),
            }
        )

    df = pd.DataFrame(rows)

    # ==== Focus from session_state (source + char range) ====
    focus_source = st.session_state.get("explorer_source")
    focus_start = st.session_state.get("explorer_char_start")
    focus_end = st.session_state.get("explorer_char_end")

    # ==== Filters ====
    st.markdown("### Filters")

    source_list = ["(all)"] + sorted(df["source_name"].unique())
    default_src = focus_source or st.session_state.get("explorer_source")
    src_index = source_list.index(default_src) if default_src in source_list else 0

    col_a, col_b, col_c = st.columns([2, 2, 1])

    with col_a:
        src_filter = st.selectbox(
            "Source file",
            options=source_list,
            index=src_index,
        )

    with col_b:
        use_inspect_query = st.checkbox(
            "Use Inspect tab query (if exists)",
            value=bool(st.session_state.get("inspect_query")),
        )
        q_text = st.text_input(
            "Search term (regex / substring)",
            value=st.session_state.get("inspect_query") if use_inspect_query else "",
            key="explorer_query",
        )

    with col_c:
        only_containing = st.checkbox(
            "Only show chunks containing term",
            value=bool(q_text),
        )
        expand_all = st.checkbox("Expand all", value=False)

    # ==== Apply filter ====
    df_view = df.copy()

    # Filter by source
    if src_filter != "(all)":
        df_view = df_view[df_view["source_name"] == src_filter]

    # Filter by query
    if q_text.strip():
        pattern = q_text.strip()
        try:
            df_view = df_view[
                df_view["text"]
                .astype(str)
                .str.contains(pattern, case=False, regex=True)
            ]
        except re.error:
            # fallback: treat pattern as simple substring
            lowered = pattern.lower()
            df_view = df_view[
                df_view["text"].astype(str).str.lower().str.contains(lowered, na=False)
            ]
    elif only_containing:
        # checkbox checked but query empty → no-op
        pass

    # ==== Mark focus chunks based on char range (if available) ====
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
            cs_val = row["char_start"]
            ce_val = row["char_end"]
            if cs_val is None or ce_val is None:
                return False
            # overlap interval [cs_val, ce_val) with [focus_start, focus_end)
            return not (ce_val <= focus_start or cs_val >= focus_end)

        df_view["__is_focus"] = df_view.apply(_overlaps, axis=1)

        # move focus rows to the top
        focus_rows = df_view[df_view["__is_focus"]]
        other_rows = df_view[~df_view["__is_focus"]]
        df_view = pd.concat([focus_rows, other_rows], ignore_index=True)

    st.caption(f"Filtered chunks: {len(df_view)}")

    # ==== Compact table ====
    st.dataframe(
        df_view[["idx", "source_name", "page", "len", "__is_focus"]],
        use_container_width=True,
    )

    # ==== Chunk details + simple download ====
    st.markdown("---")
    st.markdown("### Chunk details")

    for _, row in df_view.iterrows():
        is_focus = bool(row.get("__is_focus", False))
        display_source = row["source_name"] or row["source"]
        label = f"{row['idx']}. {display_source}"
        page = row["page"]
        if page is not None and str(page) != "nan":
            try:
                page_display = int(page)
            except (TypeError, ValueError):
                page_display = page
            label += f" (page {page_display})"
        if is_focus:
            label = "⭐ " + label

        with st.expander(label, expanded=(expand_all or is_focus)):
            st.markdown("#### Meta")
            st.markdown(
                f"- idx: `{row['idx']}`  \n"
                f"- source_name: `{row['source_name']}`  \n"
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

            # ==== Download original file (no preview) ====
            raw_src = row["source_name"]
            file_path = _resolve_file_path(raw_src, data_dir)
            if file_path is not None and file_path.exists():
                st.markdown("---")
                with open(file_path, "rb") as src_file:
                    data = src_file.read()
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
                        "(Could not resolve original file for source: "
                        f"`{raw_src}` in the current document library.)"
                    )

    # ==== Export filtered chunks ====
    st.markdown("---")
    if st.button("⬇ Export filtered chunks to JSON"):
        json_bytes = (
            df_view.drop(columns=["__is_focus"])
            .to_json(
                orient="records",
                indent=2,
                force_ascii=False,
            )
            .encode("utf-8")
        )
        st.download_button(
            "Download JSON",
            data=json_bytes,
            file_name="chunks_filtered.json",
            mime="application/json",
        )
