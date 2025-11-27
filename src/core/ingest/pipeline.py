"""High-level ingestion pipeline: chunk, embed, dedup, and build index."""

from __future__ import annotations

from typing import Dict, Any, List, Optional

import os
import json
import pickle

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import (
    DATA_DIR,
    STORE_DIR,
    EMBED_MODEL_NAME,
    EMBED_BATCH_BASE,
    load_manifest,
    save_manifest,
    rel_path,
)
from .cache import sha256_file, cache_dir_for_hash, write_cache, read_cache
from .embed import pick_device_kwargs, encode_texts
from .chunk_entry import chunk_file
from .dedup import dedup_minhash
from .faiss_utils import (
    HAVE_FAISS,
    build_faiss_index,
    write_faiss_bundle,
)


def build_index(
    incremental: bool = True,
    progress_cb=None,
    faiss_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rebuild FAISS index (incremental).

    Always writes meta.pkl, so BM25 / LLM-only mode still works even without FAISS.
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements

    # Apply FAISS overrides via env
    if isinstance(faiss_overrides, dict):
        for key, value in faiss_overrides.items():
            os.environ[str(key)] = str(value)

    print(f"[paths] DATA_DIR={DATA_DIR} exists={DATA_DIR.exists()}")
    print(
        f"[paths] STORE_DIR={STORE_DIR} exists={STORE_DIR.exists()} "
        f"is_dir={STORE_DIR.is_dir()}"
    )
    print(f"[config] EMBED_MODEL={EMBED_MODEL_NAME} base_batch={EMBED_BATCH_BASE}")

    manifest = load_manifest()
    files_now = sorted([p for p in DATA_DIR.rglob("*") if p.is_file()])
    total = len(files_now)
    print(f"[ingest] files found={total}")

    rel_now = {rel_path(p) for p in files_now}
    rel_old = set(manifest.get("files", {}).keys())
    deleted = list(rel_old - rel_now)
    if deleted:
        print(f"[manifest] drop deleted entries: {deleted}")
    for relp in deleted:
        manifest["files"].pop(relp, None)

    device_kwargs = pick_device_kwargs()
    model = SentenceTransformer(EMBED_MODEL_NAME, **device_kwargs)

    all_embs: List[np.ndarray] = []
    all_chunks: List[str] = []
    all_metas: List[dict] = []
    reused_files: List[str] = []
    reembedded_files: List[str] = []
    per_file: List[Dict[str, Any]] = []

    def report(idx: int, action: str, relp: str) -> None:
        if progress_cb:
            try:
                progress_cb(idx, total, {"path": relp, "action": action})
            except Exception:  # pylint: disable=broad-exception-caught
                pass
        per_file.append({"path": relp, "action": action})

    # ---- Process each file ----
    for idx, path in enumerate(files_now, start=1):
        relp = rel_path(path)
        digest = sha256_file(path)
        old_entry = manifest.get("files", {}).get(relp)
        used_cache = False

        # Try reusing cache
        if incremental and old_entry and old_entry.get("hash") == digest:
            cached = read_cache(digest)
            if cached:
                emb, chunks, metas = cached
                all_embs.append(emb)
                all_chunks.extend(chunks)
                all_metas.extend(metas)
                reused_files.append(relp)
                used_cache = True
                report(idx, "reused", relp)

        if not used_cache:
            chunks, metas = chunk_file(path)
            if chunks:
                emb = encode_texts(
                    model, chunks, batch_base=EMBED_BATCH_BASE, normalize=True
                )
                write_cache(digest, chunks, metas, emb)
                all_embs.append(emb)
                all_chunks.extend(chunks)
                all_metas.extend(metas)

                manifest.setdefault("files", {})[relp] = {
                    "hash": digest,
                    "n_chunks": len(chunks),
                    "dim": int(emb.shape[1]),
                    "cache_dir": str(cache_dir_for_hash(digest)),
                }
                reembedded_files.append(relp)
                report(idx, "reembedded", relp)
            else:
                manifest.get("files", {}).pop(relp, None)
                report(idx, "skipped_empty", relp)

    save_manifest(manifest)

    # ---- No documents: clear store ----
    if not all_embs:
        for filename in ["faiss.index", "meta.pkl", "faiss_params.json"]:
            path = STORE_DIR / filename
            if path.exists():
                try:
                    path.unlink()
                except Exception:  # pylint: disable=broad-exception-caught
                    pass
        print("[build] no documents → cleared store artifacts")
        return {
            "n_docs": 0,
            "n_chunks": 0,
            "dim": 0,
            "store_dir": str(STORE_DIR),
            "reused": reused_files,
            "reembedded": reembedded_files,
            "per_file": per_file,
            "cleared": True,
        }

    emb_all = np.concatenate(all_embs, axis=0)
    chunks_all = list(all_chunks)
    metas_all = list(all_metas)
    print(f"[build] pre-dedup: chunks={len(chunks_all)} dim={emb_all.shape[1]}")

    emb_all, chunks_all, metas_all, dd_stats = dedup_minhash(
        chunks_all,
        metas_all,
        emb_all,
    )

    print(f"[build] post-dedup: chunks={len(chunks_all)} dim={emb_all.shape[1]}")

    # Filter front-matter if present
    if metas_all:
        keep_mask: List[bool] = []
        dropped_fm = 0
        for meta in metas_all:
            is_front_matter = bool(meta.get("is_front_matter"))
            if is_front_matter:
                keep_mask.append(False)
                dropped_fm += 1
            else:
                keep_mask.append(True)
        keep_mask_arr = np.asarray(keep_mask, dtype=bool)
        if not keep_mask_arr.all():
            before = len(chunks_all)
            emb_all = emb_all[keep_mask_arr]
            chunks_all = [c for i, c in enumerate(chunks_all) if keep_mask_arr[i]]
            metas_all = [m for i, m in enumerate(metas_all) if keep_mask_arr[i]]
            print(
                f"[build] filtered front-matter: removed={dropped_fm} "
                f"kept={len(chunks_all)} from={before}"
            )

    dedup_by_file = dd_stats.get("dedup_skipped_by_file", {})
    for entry in per_file:
        entry["dedup_skipped"] = int(dedup_by_file.get(entry["path"], 0))

    # meta.pkl is always written
    with (STORE_DIR / "meta.pkl").open("wb") as handle:
        pickle.dump({"metas": metas_all, "chunks": chunks_all}, handle)
    print(f"[store] wrote meta.pkl → {STORE_DIR / 'meta.pkl'}")

    # ---- If FAISS is not available, just write params.json and return ----
    if not HAVE_FAISS:
        params = {
            "type_requested": os.getenv("FAISS_TYPE", "auto"),
            "type_final": "none",
            "n_total": int(len(chunks_all)),
            "dim": int(emb_all.shape[1]),
            "reason": "faiss_not_available",
        }
        (STORE_DIR / "faiss_params.json").write_text(
            json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[faiss] FAISS not available. Skipping index build.")
        return {
            "n_docs": len({meta["source"] for meta in metas_all}),
            "n_chunks": len(chunks_all),
            "dim": int(emb_all.shape[1]),
            "store_dir": str(STORE_DIR),
            "reused": reused_files,
            "reembedded": reembedded_files,
            "per_file": per_file,
            "cleared": False,
            **dd_stats,
        }

    # ---- Build FAISS index + write bundle ----
    params, index = build_faiss_index(emb_all)
    summary = write_faiss_bundle(params, index, emb_all, metas_all, chunks_all)

    return {
        **summary,
        "reused": reused_files,
        "reembedded": reembedded_files,
        "per_file": per_file,
        "cleared": False,
        **dd_stats,
    }
