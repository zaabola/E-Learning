"""Dev UI: local layout (P1-T28) on an uploaded image or PDF page. Tesseract + CLIP, no API call.

Test tool only: runs analyze_layout in the Streamlit process (CLIP is loaded once per process, ≈ 17 s the
first time) even when layout.enabled is false. Files go to data/tmp/layout_debug/<sha256>_<page>/.
"""

import hashlib
import io

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from assistant.core.config import get_settings
from assistant.core.ingestion import layout

_STATE = "debug_layout_result"
_COLOURS = {"texte": (90, 90, 90), "manuscrit": (150, 60, 200), "figure": (220, 40, 40),
            "formule": (230, 140, 0), "tableau": (20, 150, 60), "encadre": (30, 90, 220)}
_MODES = {"photo": "Photo : OSD + Tesseract + CLIP", "scan": "Page scannée : Tesseract + CLIP (sans OSD)"}


def _load(upload) -> tuple[Image.Image, str] | None:
    data = upload.getvalue()
    sha = hashlib.sha256(data).hexdigest()[:16]
    if upload.name.lower().endswith(".pdf"):
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(data)
        try:
            n = len(doc)
            page = int(st.number_input(f"Page (1 à {n})", min_value=1, max_value=n, value=1,
                                       key="debug_layout_page"))
            dpi = int(get_settings().section("pdf")["render_dpi_ocr"])
            return doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB"), f"{sha}_p{page}"
        finally:
            doc.close()
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        st.error(f"Image illisible : {e}")
        return None
    return img, sha


def _draw(img: Image.Image, res: layout.Layout, show_lines: bool) -> Image.Image:
    out = img.convert("RGB")
    if res.rotation:
        out = out.rotate(-res.rotation, expand=True)
    d = ImageDraw.Draw(out)
    width = max(2, out.size[0] // 400)
    font = ImageFont.load_default(size=max(14, out.size[0] // 60))
    if show_lines:
        for z in res.zones:
            for line in z.lines:
                d.rectangle(line.bbox, outline=(0, 170, 200), width=1)
    for i, z in enumerate(res.zones):
        colour = _COLOURS.get(z.kind, (0, 0, 0))
        d.rectangle(z.bbox, outline=colour, width=width * 2)
        label = f"{i} {z.kind} {z.score:.2f}"
        x, y = z.bbox[0], max(0, z.bbox[1] - font.size - 6)
        box = d.textbbox((x, y), label, font=font)
        d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=colour)
        d.text((x, y), label, fill="white", font=font)
    return out


def render() -> None:
    with st.expander("Mise en page (P1-T28)"):
        cfg = get_settings().section("layout")
        st.caption(
            f"Tesseract + CLIP en local, sans API. Interrupteur layout.enabled = {cfg.get('enabled')} "
            "(l'outil de test analyse quand même). Modèle : "
            f"{cfg.get('clip_model')}/{cfg.get('clip_pretrained')}, chargé une fois par processus "
            "(~17 s la première fois). Mode models (décision 007) : chaque page de PDF est traitée comme une "
            "page scannée, et les schémas sont les zones `figure` trouvées ici.")
        upload = st.file_uploader("Image ou PDF", type=["png", "jpg", "jpeg", "webp", "pdf"],
                                  key="debug_layout_upload")
        if upload is None:
            return
        loaded = _load(upload)
        if loaded is None:
            return
        img, key = loaded
        is_pdf = upload.name.lower().endswith(".pdf")
        mode = st.radio("Traitement", list(_MODES), format_func=_MODES.get, index=1 if is_pdf else 0,
                        horizontal=True, key="debug_layout_mode")
        if st.button("Analyser", key="debug_layout_run"):
            folder = get_settings().data_dir / "tmp" / "layout_debug" / f"{key}_{mode}"
            try:
                with st.spinner("Tesseract + CLIP…"):
                    res = layout.analyze_layout(img, osd=(mode == "photo"), out_dir=folder / "crops")
            except Exception as e:  # noqa: BLE001 - show any engine error in the test tool
                st.error(f"Analyse impossible : {type(e).__name__}: {e}")
                return
            st.session_state[_STATE] = (key, mode, res)

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != key or saved[1] != mode:
            return
        res: layout.Layout = saved[2]
        t = res.timings_ms
        m = st.columns(6)
        m[0].metric("Zones", len(res.zones))
        m[1].metric("Rotation", f"{res.rotation}°")
        m[2].metric("OSD", f"{t['osd']} ms" if "osd" in t else "—")
        m[3].metric("Tesseract", f"{t['tesseract']} ms")
        m[4].metric("CLIP", f"{t['clip']} ms",
                    help=f"{t['clip'] / max(len(res.zones), 1):.0f} ms/zone"
                         + (f" · chargement {t['clip_load']} ms" if "clip_load" in t else ""))
        m[5].metric("Total", f"{t['total']} ms")
        for w in res.warnings:
            st.warning(w)
        show_lines = st.checkbox("Afficher les lignes Tesseract", value=True, key="debug_layout_lines")
        st.image(_draw(img, res, show_lines), width="stretch",
                 caption="Zones : " + " · ".join(f"{k}" for k in _COLOURS) + " ; lignes en cyan")
        st.dataframe(pd.DataFrame([{
            "#": i, "classe": z.kind, "score": round(z.score, 3),
            "sous le seuil": z.below_min_score,
            "autres scores": ", ".join(f"{k} {v:.2f}" for k, v in
                                       sorted(z.scores.items(), key=lambda kv: -kv[1])[1:4]),
            "source": z.source, "lignes": len(z.lines), "lignes de": z.lines_from or "",
            "bbox": tuple(int(v) for v in z.bbox), "texte": " / ".join(l.text for l in z.lines)[:120],
        } for i, z in enumerate(res.zones)]), hide_index=True, width="stretch")
        crops = [(i, z) for i, z in enumerate(res.zones) if z.crop_path]
        if crops:
            st.caption("Découpes enregistrées (layout.crop_kinds)")
            cols = st.columns(min(4, len(crops)))
            for col, (i, z) in zip(cols * (len(crops) // len(cols) + 1), crops):
                col.image(z.crop_path, caption=f"#{i} {z.kind} {z.score:.2f}", width="stretch")
