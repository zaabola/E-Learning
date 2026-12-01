"""Dev UI: chunks of a document (P1-T18, decision 009). Files go to data/tmp/chunks_debug/<sha256>/.

Test tool only. A PDF is read in models mode (P1-T11, P1-T13, P1-T16: real API calls, through the cache) and merged
(P1-T17); a .md / .txt goes through the text pipeline (P1-T06). Then chunk_document. Shows every chunk with its
size, pages, section, block types, important flag and images, and the text / embedded text of one chunk.
Block.debug is never part of a chunk.
"""

import hashlib
import time
from pathlib import PurePath

import pandas as pd
import streamlit as st

from assistant.core.config import get_settings
from assistant.core.indexing.chunker import approx_tokens, chunk_document
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.merge import merge_document
from assistant.core.ingestion.pdf.scanned import process_scanned_pages
from assistant.core.ingestion.text import extract_text_file
from assistant.core.models import Chunk, DocumentIR
from assistant.core.runtime.aio import run_sync

_STATE = "debug_chunks_result"
_NOTEBOOK = "Notebook de test"


def document_ir(name: str, data: bytes, sha: str) -> DocumentIR:
    """IR of an uploaded file: PDF → models-mode reading + merge; .md / .txt → text pipeline."""
    doc_id = sha[:16]
    ext = PurePath(name).suffix.lower()
    if ext in (".md", ".markdown", ".txt"):
        return extract_text_file(doc_id, "debug", name, data, "markdown" if ext != ".txt" else "text")
    folder = get_settings().data_dir / "tmp" / "chunks_debug" / sha
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "input.pdf"
    pdf_path.write_bytes(data)
    analysis = analyze_pdf(pdf_path, folder / "previews", mode="models")
    classification = classify_pdf(pdf_path, analysis)
    pages = run_sync(process_scanned_pages(pdf_path, analysis, classification, [], folder / "pages", doc_id=doc_id))
    merged = merge_document(pages.blocks, doc_id=doc_id)
    return DocumentIR(doc_id=doc_id, notebook_id="debug", filename=name, kind="pdf", language=merged.language,
                      title=merged.title, blocks=merged.blocks, warnings=pages.warnings)


def _table(chunks: list[Chunk], ir: DocumentIR) -> pd.DataFrame:
    types = {b.id: b.type for b in ir.blocks}
    rows = []
    for c in chunks:
        pages = "" if c.page_start is None else (f"{c.page_start}" if c.page_start == c.page_end
                                                 else f"{c.page_start}–{c.page_end}")
        rows.append({"ordre": c.order, "jetons": approx_tokens(c.text), "pages": pages,
                     "section": " › ".join(c.section_path), "types": ", ".join(dict.fromkeys(types.get(i, "?")
                                                                                     for i in c.block_ids)),
                     "important": "★" if c.important else "", "images": len(c.image_paths),
                     "langue": c.language, "blocs": ", ".join(c.block_ids)})
    return pd.DataFrame(rows)


def render() -> None:
    with st.expander("Découpage (P1-T18)"):
        cfg = get_settings().section("chunking")
        st.caption(
            f"Un PDF est lu en mode models (par le cache) puis fusionné (P1-T17) ; un .md ou .txt passe par le "
            f"pipeline texte. Découpage : nouveau chunk à chaque titre de niveau ≤ {cfg['section_break_max_level']}, "
            f"fermé à {cfg['target_tokens']} jetons, plafond {cfg['max_tokens']}, recouvrement "
            f"{cfg['overlap_ratio']:.0%} dans une même section, blocs atomiques : {', '.join(cfg['atomic_types'])}. "
            "Fichiers dans data/tmp/chunks_debug/.")
        st.warning("Pour un PDF, ce bouton peut faire de **vrais appels API** (lecture des pages), passés par le "
                   "cache : un document déjà lu ne coûte rien.")
        upload = st.file_uploader("PDF, Markdown ou texte", type=["pdf", "md", "markdown", "txt"],
                                  key="debug_chunks_upload")
        if upload is None:
            return
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        if st.button("Découper", key="debug_chunks_run"):
            try:
                t0 = time.perf_counter()
                with st.spinner("Lecture du document (par le cache), fusion, puis découpage…"):
                    ir = document_ir(upload.name, data, sha)
                    t1 = time.perf_counter()
                    chunks = chunk_document(ir, _NOTEBOOK)
                st.session_state[_STATE] = (sha, ir, chunks, int((t1 - t0) * 1000),
                                            int((time.perf_counter() - t1) * 1000))
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Découpage impossible : {type(e).__name__}: {e}")
                return

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        _, ir, chunks, read_ms, chunk_ms = saved
        sizes = [approx_tokens(c.text) for c in chunks]
        oversized = sum(s > int(cfg["max_tokens"]) for s in sizes)
        m = st.columns(6)
        m[0].metric("Blocs", len(ir.blocks))
        m[1].metric("Chunks", len(chunks))
        m[2].metric("Jetons moyens", round(sum(sizes) / len(sizes)) if sizes else 0)
        m[3].metric("Jetons max", max(sizes, default=0), help="au-delà du plafond seulement pour un bloc atomique seul")
        m[4].metric("Importants", sum(c.important for c in chunks))
        m[5].metric("Découpage", f"{chunk_ms} ms", help=f"lecture et fusion : {read_ms} ms")
        st.caption(f"Titre : {ir.title or '—'} · langue {ir.language}"
                   + (f" · {oversized} chunk(s) atomique(s) au-delà du plafond" if oversized else ""))
        if not chunks:
            st.info("Aucun chunk.")
            return
        st.dataframe(_table(chunks, ir), hide_index=True, width="stretch")
        # key per document: with a fixed key, Streamlit kept the labels of the previous document (same options 0..n)
        n = st.selectbox("Chunk à afficher", [c.order for c in chunks], key=f"debug_chunks_pick_{sha[:12]}",
                         format_func=lambda i: f"{i} — {' › '.join(chunks[i].section_path) or '(début)'}")
        c = chunks[n]
        left, right = st.tabs(["Texte (envoyé au modèle)", "Texte embarqué (embed_text)"])
        left.markdown(c.text)
        right.code(c.embed_text, language=None)
        for path in c.image_paths:
            st.image(path, width=420, caption=path)
