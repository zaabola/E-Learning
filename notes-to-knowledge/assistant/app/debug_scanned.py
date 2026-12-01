"""Dev UI: pages read by the models (P1-T16, decision 007), from a PDF or a photo. Real API calls (Super VL,
OCR v2 of the page, describe-v3 for each figure crop), through the cache. In models mode
(pdf.extraction_mode) every page of the PDF is read; in the legacy text_layer mode only SCANNED / COMPLEX pages. Files go to data/tmp/scanned_debug/<sha256>/.

A JPG / PNG is turned into a one-page PDF (Pillow, 200 dpi) and read as a scanned page (the real photo route,
with orientation and preparation, comes with P1-T27). Test tool only: runs the steps directly (the real pipeline
goes through jobs, P1-T20). Block.debug is shown here, never in the student interface.
"""

import hashlib
import io
import time

import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import analyze_pdf, extraction_mode
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.scanned import ScannedPage, ScannedResult, process_scanned_pages
from assistant.core.ingestion.pdf.text_layer import extract_text_layer
from assistant.core.runtime.aio import run_sync

_STATE = "debug_scanned_result"
_DPI = 200.0


def image_to_pdf(data: bytes) -> bytes:
    """One-page PDF from a photo (EXIF orientation applied), at 200 dpi: rendered back at pdf.render_dpi_ocr it
    has the photo's own pixel size."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    out = io.BytesIO()
    img.save(out, "PDF", resolution=_DPI)
    return out.getvalue()


def _run(data: bytes, sha: str, use_layout: bool):
    folder = get_settings().data_dir / "tmp" / "scanned_debug" / sha
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path = folder / "input.pdf"
    pdf_path.write_bytes(data)
    t0 = time.perf_counter()
    analysis = analyze_pdf(pdf_path, folder / "previews")
    classification = classify_pdf(pdf_path, analysis, folder / "figures", use_clip=use_layout)
    text_blocks = ([] if analysis.mode == "models"       # models mode: no text layer (decision 007)
                   else extract_text_layer(pdf_path, analysis, classification, doc_id=sha[:16]).blocks)
    res = run_sync(process_scanned_pages(pdf_path, analysis, classification, text_blocks, folder / "pages",
                                         doc_id=sha[:16], use_layout=use_layout, use_clip=use_layout))
    return classification, res, int((time.perf_counter() - t0) * 1000)


def _boxes_image(page: ScannedPage) -> Image.Image:
    """Page image with the OCR v2 lines (red) or text-layer lines (green), and the block rectangles (blue)."""
    img = Image.open(page.image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    width = max(2, img.width // 500)
    if page.ocr:
        for line in page.ocr.lines:
            draw.rectangle(line.bbox, outline=(220, 30, 30), width=width)
    scale = img.width / page.width_pt if page.width_pt else 1.0
    for b in page.blocks:
        if b.bbox:
            draw.rectangle(tuple(v * scale for v in b.bbox), outline=(30, 60, 220), width=width)
    for z in page.layout_zones:
        if z["kind"] in ("figure", "formule", "tableau"):
            draw.rectangle(tuple(z["bbox"]), outline=(30, 160, 60), width=width)
    return img


def _page(page: ScannedPage, reason: str) -> None:
    st.markdown(f"#### Page {page.page} — {page.page_class} ({reason}) · {page.duration_ms} ms")
    for w in page.warnings:
        (st.warning if w.startswith("⚠") else st.info)(w)
    if not page.image_path:
        return
    left, right = st.columns([2, 3])
    left.image(_boxes_image(page), width="stretch",
               caption="rouge : lignes OCR v2 · bleu : blocs placés · vert : zones figure / formule / tableau")
    with right:
        v = page.vision
        if v:
            st.caption(" · ".join(x for x in [
                f"**Vision** `{v.model or '—'}`", f"{v.duration_ms} ms", "depuis le cache" if v.cached else "appel API",
                " → ".join(v.attempts), f"découpée en deux ({v.dedup_lines} ligne(s) en double retirée(s))" if v.split else "",
                f"erreur : {v.error}" if v.error else ""] if x))
        if page.ocr:
            o = page.ocr
            st.caption(" · ".join(x for x in [
                f"**OCR v2** `{o.model or '—'}`", f"{o.duration_ms} ms", "depuis le cache" if o.cached else "appel API",
                f"{len(o.lines)} lignes", f"confiance moyenne {o.mean_confidence:.2f}" if o.mean_confidence is not None else "",
                f"erreur : {o.error}" if o.error else ""] if x))
        elif page.ref_source == "text_layer":
            st.caption("**Référence** : couche texte du PDF (page COMPLEX, pas d'OCR v2)")
        st.caption(f"**Langue donnée à la vision** : {page.lang_hint}")
        if page.layout_ms is not None:
            st.caption(f"**Mise en page locale** : {page.layout_ms} ms {page.layout_timings} · "
                       + ", ".join(f"{z['kind']} {z['score']}" for z in page.layout_zones))
        c = page.check
        if c:
            m = st.columns(3)
            m[0].metric("Mots inventés ?", f"{c.extra_ratio:.0%}" if c.extra_ratio is not None else "—",
                        help=f"mots de la vision absents de la référence ; seuil "
                             f"{get_settings().section('pdf')['vision_ocr_extra_ratio']}")
            m[1].metric("Mots oubliés ?", f"{c.missing_ratio:.0%}" if c.missing_ratio is not None else "—",
                        help=f"mots de la référence absents de la vision ; seuil "
                             f"{get_settings().section('pdf')['vision_ocr_missing_ratio']}")
            m[2].metric("Mots comparés", f"{c.vision_words} / {c.ref_words}", help="vision / référence (distincts)")
            st.caption(f"Contrôle vision/{c.source} (debug seulement, jamais d'avertissement IR, décision 007) : "
                       + ("fait" if c.done else f"non fait ({c.reason})")
                       + (f" · signalé : {' / '.join(c.warnings)}" if c.warnings else "")
                       + (f" · absents de la référence : {', '.join(c.extra_examples)}" if c.extra_examples else "")
                       + (f" · oubliés : {', '.join(c.missing_examples)}" if c.missing_examples else ""))

    st.markdown("**Blocs**")
    if not page.blocks:
        st.caption("Aucun bloc.")
    for b in page.blocks:
        d = b.debug
        st.caption(" · ".join(x for x in [
            f"**{b.type}**", f"`{b.extractor}`", f"confiance {b.confidence:.2f}" if b.confidence is not None else "",
            f"position : {d.get('bbox_from', '?')}" + (f" ({d['bbox_lines']} lignes)" if d.get("bbox_lines") else ""),
            "découpe" if b.image_path else "", f"`{b.id}`"] if x))
        if b.image_path:
            st.image(b.image_path, width=300)
        if b.type == "figure_description" and "prompt" in d:
            st.caption(f"Schéma décrit par `{d['prompt']}` (étiquettes lues par Super VL sur l'image, sans OCR) · "
                       + (f"découpe rendue à {d['crop_dpi']} dpi" if d.get("crop_dpi") else
                          "découpe de la mise en page (résolution de la page)"))
            if d.get("replaces"):
                with st.popover("Description remplacée (transcription de Super VL)"):
                    st.markdown(d["replaces"])
        if b.type in ("table", "formula", "code"):
            st.code(b.text, language=None)
        else:
            st.markdown(b.text)
        with st.popover("Debug"):
            st.json(d)
    if page.text_layer_text:
        with st.expander("Couche texte de la page (comparaison, non indexée)"):
            st.markdown(page.text_layer_text)
    if page.vision and page.vision.partial:
        with st.expander("Texte partiel (réponse coupée, jamais indexé)"):
            st.code(page.vision.partial, language=None)


def render() -> None:
    with st.expander("Pages lues par les modèles (P1-T16)"):
        layout_on = bool(get_settings().section("layout").get("enabled", False))
        mode = extraction_mode()
        st.caption(
            f"pdf.extraction_mode = **{mode}**. "
            + ("Toutes les pages sont lues par les modèles (décision 007) : Super VL seul lecteur (Nano Omni en "
               "secours), OCR v2 pour les positions, mise en page Tesseract + SigLIP 2 pour les schémas ; chaque "
               "schéma est rendu à pdf.figure_crop_dpi et décrit par Super VL (describe-v3, sans OCR). "
               if mode == "models" else
               "Ancien mode : seules les pages SCANNED (vision + OCR v2) et COMPLEX (vision + couche texte) passent ici. ")
            + f"Une photo (JPG, PNG) devient un PDF d'une page. layout.enabled = {layout_on}. "
            "Fichiers dans data/tmp/scanned_debug/.")
        st.warning("Ce bouton fait de **vrais appels API** (vision, OCR de la page, description des schémas), "
                   "passés par le cache : un second passage sur le même fichier ne coûte rien.")
        upload = st.file_uploader("PDF ou photo", type=["pdf", "jpg", "jpeg", "png"], key="debug_scanned_upload")
        if upload is None:
            return
        use_layout = st.checkbox("Mise en page locale (Tesseract + SigLIP 2 ; ~15 s au premier chargement)",
                                 value=layout_on, key="debug_scanned_layout")
        data = upload.getvalue()
        if not upload.name.lower().endswith(".pdf"):
            try:
                data = image_to_pdf(data)
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Image illisible : {type(e).__name__}: {e}")
                return
        sha = hashlib.sha256(data).hexdigest()
        if st.button("Lire les pages scannées", key="debug_scanned_run"):
            try:
                with st.spinner("Rendu des pages, mise en page, puis vision + OCR…"):
                    st.session_state[_STATE] = (sha, *_run(data, sha, use_layout))
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Traitement impossible : {type(e).__name__}: {e}")
                return

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        _, classification, res, total = saved
        res: ScannedResult
        m = st.columns(4)
        m[0].metric("Pages lues", len(res.pages))
        m[1].metric("Blocs", len(res.blocks))
        m[2].metric("Pages scannées", f"{res.duration_ms} ms")
        m[3].metric("Durée totale", f"{total} ms", help="rendu + tri + (couche texte en ancien mode) + lecture")
        if not res.pages:
            st.info("Aucune page à lire par les modèles dans ce PDF.")
        reasons = {p.page: p.reason for p in classification.pages}
        for page in res.pages:
            _page(page, reasons.get(page.page, ""))
