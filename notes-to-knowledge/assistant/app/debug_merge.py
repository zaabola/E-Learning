"""Dev UI: merge of the blocks of all pages (P1-T17, light version, decision 008). Files go to
data/tmp/merge_debug/<sha256>/.

Test tool only: reads the PDF in models mode (P1-T11, P1-T13, P1-T16: real API calls, through the cache), then
runs merge_document. Shows the blocks before / after the merge, the removed headers / footers, the joined
paragraphs and the section_path of every block. Block.debug is shown here, never in the student interface.
"""

import hashlib
import time

import pandas as pd
import streamlit as st

from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.merge import MergeResult, merge_document
from assistant.core.ingestion.pdf.scanned import process_scanned_pages
from assistant.core.models import Block
from assistant.core.runtime.aio import run_sync

_STATE = "debug_merge_result"


def _run(data: bytes, sha: str):
    folder = get_settings().data_dir / "tmp" / "merge_debug" / sha
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "input.pdf"
    pdf_path.write_bytes(data)
    t0 = time.perf_counter()
    analysis = analyze_pdf(pdf_path, folder / "previews", mode="models")
    classification = classify_pdf(pdf_path, analysis)
    pages = run_sync(process_scanned_pages(pdf_path, analysis, classification, [], folder / "pages", doc_id=sha[:16]))
    read_ms = int((time.perf_counter() - t0) * 1000)
    merged = merge_document(pages.blocks, doc_id=sha[:16])
    return pages.blocks, merged, read_ms


def _rows(blocks: list[Block], *, after: bool) -> pd.DataFrame:
    rows = []
    for b in blocks:
        row = {"page": b.page, "type": b.type, "id": b.id}
        if after:
            model = b.debug.get("model_level")
            row["niveau"] = (f"{model} → {b.level}" if model is not None and model != b.level
                             else b.level if b.level is not None else "")
            row["section_path"] = " › ".join(b.section_path)
            row["recollé"] = "oui" if b.debug.get("joined") else ""
        else:
            row["niveau"] = b.level if b.level is not None else ""
        row["texte"] = b.text.replace("\n", " ⏎ ")[:140]
        rows.append(row)
    return pd.DataFrame(rows)


def render() -> None:
    with st.expander("Fusion du document (P1-T17)"):
        cfg = get_settings().section("merge")
        st.caption(
            "Lecture du PDF en mode models (Super VL + OCR v2 + mise en page, par le cache), puis fusion : retrait des "
            "en-têtes et pieds de page au bord des pages (répétés sur au moins "
            f"{cfg['header_footer_min_pages']} pages, ou numéro de page), recollage d'un paragraphe coupé entre deux "
            "pages, niveaux de titres rendus réguliers (numérotation, mots-clés de merge.heading_keywords), "
            "section_path, identifiants définitifs. Version allégée (décision 008). Fichiers dans data/tmp/merge_debug/.")
        st.warning("Ce bouton fait de **vrais appels API** pour lire les pages (vision, OCR, schémas), passés par le "
                   "cache : un second passage sur le même PDF ne coûte rien.")
        upload = st.file_uploader("PDF", type=["pdf"], key="debug_merge_upload")
        if upload is None:
            return
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        if st.button("Lire et fusionner", key="debug_merge_run"):
            try:
                with st.spinner("Lecture des pages par les modèles, puis fusion…"):
                    st.session_state[_STATE] = (sha, *_run(data, sha))
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Traitement impossible : {type(e).__name__}: {e}")
                return

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        _, before, merged, read_ms = saved
        merged: MergeResult
        m = st.columns(6)
        m[0].metric("Blocs avant", merged.blocks_in)
        m[1].metric("Blocs après", len(merged.blocks))
        m[2].metric("Retirés", len(merged.removed))
        m[3].metric("Recollés", len(merged.joined))
        m[4].metric("Langue", merged.language)
        m[5].metric("Fusion", f"{merged.duration_ms} ms", help=f"lecture des pages : {read_ms} ms")
        st.markdown(f"**Titre du document** : {merged.title or '—'}")

        st.markdown("**Blocs retirés**")
        if merged.removed:
            st.dataframe(pd.DataFrame([{"page": r.page, "type": r.type, "id": r.id, "raison": r.reason,
                                        "texte": r.text.replace("\n", " ⏎ ")} for r in merged.removed]),
                         hide_index=True, width="stretch")
        else:
            st.caption("Aucun.")
        if merged.joined:
            st.markdown("**Paragraphes recollés entre deux pages**")
            for j in merged.joined:
                st.caption(f"`{j.into}` (p. {j.pages[0]}) ← `{j.absorbed}` (p. {j.pages[1]})")

        st.markdown("**Plan du document (section_path des titres)**")
        st.code("\n".join("  " * (len(b.section_path) - 1) + b.section_path[-1]
                          for b in merged.blocks if b.type == "heading" and b.section_path) or "—", language=None)

        left, right = st.tabs(["Après la fusion", "Avant la fusion"])
        with left:
            st.dataframe(_rows(merged.blocks, after=True), hide_index=True, width="stretch")
        with right:
            st.dataframe(_rows(before, after=False), hide_index=True, width="stretch")
