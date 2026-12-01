"""Dev UI: text-layer blocks of a PDF page (P1-T14). Files go to data/tmp/text_layer_debug/<sha256>/.

Test tool only: analyze_pdf (CPU pool), classify_pdf and extract_text_layer run directly, once per upload;
the real pipeline goes through jobs (P1-T20). SigLIP 2 is not forced here (layout.enabled decides).
"""

import hashlib
import time

import streamlit as st

from assistant.app import common
from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.text_layer import READ_CLASSES, extract_text_layer

_STATE = "debug_text_layer_result"
_ICONS = {"heading": "🔠", "paragraph": "¶", "list": "•", "table": "▦", "formula": "∑"}


def render() -> None:
    with st.expander("Couche texte (P1-T14)"):
        st.caption("Analyse (P1-T11), tri (P1-T13) puis lecture de la couche texte des pages TEXT et MIXED "
                   "(pdfplumber, sans API). Les caractères des tableaux et des figures vectorielles ne sont pas "
                   "relus en paragraphes. Fichiers dans data/tmp/text_layer_debug/.")
        if not common.legacy_pdf_tool("debug_text_layer_legacy", "La couche texte (P1-T14)"):
            return
        upload = st.file_uploader("PDF", type=["pdf"], key="debug_text_layer_upload")
        if upload is None:
            return
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            if not st.button("Lire la couche texte", key="debug_text_layer_run"):
                return
            folder = get_settings().data_dir / "tmp" / "text_layer_debug" / sha
            folder.mkdir(parents=True, exist_ok=True)
            pdf_path = folder / "input.pdf"
            pdf_path.write_bytes(data)
            try:
                t0 = time.perf_counter()
                with st.spinner("Analyse, tri et lecture des pages…"):
                    analysis = analyze_pdf(pdf_path, folder / "previews", mode="text_layer")
                    classification = classify_pdf(pdf_path, analysis, folder / "figures")
                    layer = extract_text_layer(pdf_path, analysis, classification, doc_id=sha[:16])
                total = int((time.perf_counter() - t0) * 1000)
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Lecture impossible : {type(e).__name__}: {e}")
                return
            st.session_state[_STATE] = saved = (sha, analysis, classification, layer, total)

        _, analysis, classification, layer, total = saved
        m = st.columns(5)
        m[0].metric("Pages lues", f"{len(layer.pages)} / {len(analysis.pages)}")
        m[1].metric("Blocs", len(layer.blocks))
        m[2].metric("Corps du texte", f"{layer.body_size} pt" if layer.body_size else "—")
        m[3].metric("Lecture", f"{layer.duration_ms} ms")
        m[4].metric("Durée totale", f"{total} ms", help="analyse + tri + couche texte")
        if layer.heading_sizes:
            st.caption("Tailles des titres (niveau 1, 2, …) : " + ", ".join(f"{s:g} pt" for s in layer.heading_sizes))
        for w in layer.warnings:
            st.warning(w)

        pages = {p.page: p for p in classification.pages}
        page_no = int(st.number_input(f"Page (1 à {len(analysis.pages)})", min_value=1,
                                      max_value=len(analysis.pages), value=1, key="debug_text_layer_page"))
        pc = pages[page_no]
        left, right = st.columns([2, 3])
        left.image(analysis.pages[page_no - 1].preview_path, width="stretch",
                   caption=f"p. {page_no} — {pc.page_class} : {pc.reason}")
        with right:
            if pc.page_class not in READ_CLASSES:
                st.info(f"Page {pc.page_class} : non lue ici (P1-T16, vision + OCR).")
                return
            if pc.figures:
                st.caption(f"{len(pc.figures)} figure(s) vectorielle(s) : leurs étiquettes sont sautées "
                           "(elles iront au prompt de P1-T15).")
            blocks = [b for b in layer.blocks if b.page == page_no]
            if not blocks:
                st.caption("Aucun bloc sur cette page.")
            for b in blocks:
                tag = f"{_ICONS.get(b.type, '')} **{b.type}**"
                if b.level:
                    tag += f" · H{b.level}"
                if b.important:
                    tag += " · ⭐ important"
                st.caption(tag + f" · `{b.id}` · bbox {tuple(round(v) for v in b.bbox or ())}")
                if b.type == "heading":
                    st.markdown(f"{'#' * min((b.level or 1) + 1, 6)} {b.text}")
                elif b.type == "formula":
                    st.code(b.text, language=None)
                elif b.important:
                    st.info(b.text)
                else:
                    st.markdown(b.text)
