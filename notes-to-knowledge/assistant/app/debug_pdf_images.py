"""Dev UI: images and vector figures of the MIXED pages of a PDF (P1-T15). Real API calls (OCR, vision,
`fast` cleanup), through the cache. Files go to data/tmp/pdf_images_debug/<sha256>/.

Test tool only: runs the steps directly (the real pipeline goes through jobs, P1-T20). Block.debug is shown
here, never in the student interface.
"""

import hashlib
import time

import streamlit as st

from assistant.app import common
from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.images import PdfImagesResult, process_mixed_pages
from assistant.core.ingestion.pdf.text_layer import extract_text_layer
from assistant.core.runtime.aio import run_sync

_STATE = "debug_pdf_images_result"
_KINDS = {"embedded_image": "image", "vector_figure": "figure vectorielle"}


def _run(data: bytes, sha: str, use_clip: bool):
    folder = get_settings().data_dir / "tmp" / "pdf_images_debug" / sha
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "input.pdf"
    pdf_path.write_bytes(data)
    t0 = time.perf_counter()
    analysis = analyze_pdf(pdf_path, folder / "previews", mode="text_layer")
    classification = classify_pdf(pdf_path, analysis, folder / "figures", use_clip=use_clip)
    text = extract_text_layer(pdf_path, analysis, classification, doc_id=sha[:16])
    res = run_sync(process_mixed_pages(pdf_path, analysis, classification, text.blocks, folder / "items",
                                       doc_id=sha[:16], use_clip=use_clip))
    return classification, res, int((time.perf_counter() - t0) * 1000)


def render() -> None:
    with st.expander("Images et schémas (P1-T15)"):
        layout_on = bool(get_settings().section("layout").get("enabled", False))
        st.caption(
            "Pages MIXED : images (OCR, puis description si peu de texte ou graphique) et figures vectorielles "
            "(découpe de P1-T13 + étiquettes exactes de la couche texte → description). "
            f"Mise en page locale et SigLIP 2 : layout.enabled = {layout_on}. Fichiers dans data/tmp/pdf_images_debug/.")
        st.warning("Ce bouton fait de **vrais appels API** (OCR, vision, nettoyage), passés par le cache : "
                   "un second passage sur le même PDF ne coûte rien.")
        if not common.legacy_pdf_tool("debug_pdf_images_legacy",
                                      "L'extraction séparée des images et schémas (P1-T15, ancien mode)"):
            st.caption("En mode models, les schémas sont des zones `figure` de la mise en page, rendues à "
                       "pdf.figure_crop_dpi et décrites par Super VL (describe-v3), dans « Pages lues par les modèles ».")
            return
        upload = st.file_uploader("PDF", type=["pdf"], key="debug_pdf_images_upload")
        if upload is None:
            return
        use_clip = st.checkbox("Calculer le score SigLIP 2 (forcé si layout.enabled est coupé ; ~17 s au premier "
                               "chargement)", value=layout_on, key="debug_pdf_images_clip")
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        if st.button("Traiter les images et schémas", key="debug_pdf_images_run"):
            try:
                with st.spinner("Analyse, tri, couche texte, puis OCR et descriptions…"):
                    st.session_state[_STATE] = (sha, *_run(data, sha, use_clip))
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Traitement impossible : {type(e).__name__}: {e}")
                return

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        _, classification, res, total = saved
        res: PdfImagesResult
        m = st.columns(4)
        m[0].metric("Éléments", len(res.items))
        m[1].metric("Blocs", len(res.blocks))
        m[2].metric("Images et schémas", f"{res.duration_ms} ms")
        m[3].metric("Durée totale", f"{total} ms", help="analyse + tri + couche texte + images")
        reasons = {p.page: p.reason for p in classification.pages}
        if not res.items:
            st.info("Aucune page MIXED dans ce PDF.")
        page = None
        for r in res.items:
            if r.item.page != page:
                page = r.item.page
                st.markdown(f"#### Page {page} — {reasons.get(page, '')}")
            left, right = st.columns([2, 3])
            it = r.item
            left.image(it.image_path, width="stretch",
                       caption=f"{_KINDS[it.kind]} {it.index + 1} · {it.size_px[0]}×{it.size_px[1]} px · "
                               f"{it.extraction} · {r.duration_ms} ms")
            with right:
                for w in r.warnings:
                    st.warning(w)
                if not r.blocks:
                    st.caption("Aucun bloc.")
                for b in r.blocks:
                    d = b.debug
                    score = d.get("clip_score")
                    st.caption(" · ".join(x for x in [
                        f"**{b.type}**", f"`{b.extractor}`",
                        f"confiance {b.confidence:.2f}" if b.confidence is not None else "",
                        f"modèle {d.get('model', '?')}", f"{d.get('duration_ms', 0)} ms",
                        "depuis le cache" if d.get("cached") else "appel API",
                        f"SigLIP 2 {score:.3f}" if score is not None else "SigLIP 2 —",
                    ] if x))
                    if b.type == "image_text":
                        st.code(b.text, language=None)
                    else:
                        st.markdown(b.text)
                    with st.popover("Debug"):
                        st.json(d)
