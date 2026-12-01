"""Dev UI: try the OCR providers (P1-T08) on an uploaded image.

Test tool only: the NVIDIA call runs directly through run_sync. The real pipeline goes through jobs (P1-T20).
"""

import io
import time

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, UnidentifiedImageError

from assistant.core.config import ConfigError
from assistant.core.providers.base import ProviderError
from assistant.core.providers.images import flatten
from assistant.core.providers.ocr import OcrResult, ocr_local, ocr_nvidia
from assistant.core.runtime.aio import run_sync

_STATE = "debug_ocr_result"


def _boxes(img: Image.Image, res: OcrResult) -> Image.Image:
    out = flatten(img)
    draw = ImageDraw.Draw(out)
    width = max(2, round(max(out.size) / 500))
    for n, line in enumerate(res.lines, start=1):
        draw.rectangle(line.bbox, outline=(220, 30, 30), width=width)
        draw.text((line.bbox[0], max(0, line.bbox[1] - 12)), str(n), fill=(220, 30, 30))
    return out


def render() -> None:
    with st.expander("OCR (P1-T08)"):
        st.caption("Outil de test : l'appel NVIDIA passe directement par run_sync "
                   "(le vrai pipeline passera par les jobs, P1-T20).")
        upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"], key="debug_ocr_upload")
        if upload is None:
            return
        try:
            img = Image.open(io.BytesIO(upload.getvalue()))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            st.error(f"Image illisible : {e}")
            return

        c1, c2 = st.columns(2)
        run = "nvidia" if c1.button("OCR NVIDIA", key="debug_ocr_nvidia") else (
            "local" if c2.button("OCR local", key="debug_ocr_local") else None)
        if run:
            t0 = time.perf_counter()
            try:
                res = run_sync(ocr_nvidia(img)) if run == "nvidia" else ocr_local(img)
            except (ConfigError, ProviderError) as e:
                st.error(str(e))
                return
            st.session_state[_STATE] = (upload.file_id, run, res, int((time.perf_counter() - t0) * 1000))

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != upload.file_id:
            return
        _, engine, res, ms = saved
        m = st.columns(4)
        m[0].metric("Moteur", "NVIDIA" if engine == "nvidia" else "Local", help=res.model)
        m[1].metric("Lignes", len(res.lines))
        m[2].metric("Confiance moyenne", f"{res.mean_confidence:.2f}")
        m[3].metric("Temps", f"{ms} ms", delta="depuis le cache" if res.cached else None, delta_color="off")
        st.caption(f"Modèle : {res.model}" + (" · résultat servi par le cache (aucune requête)" if res.cached else ""))
        st.image(_boxes(img, res), caption="Rectangles OCR (numérotés dans l'ordre des lignes)")
        if res.lines:
            st.dataframe(pd.DataFrame([{"n°": n, "texte": l.text, "confiance": round(l.confidence, 3),
                                        "bbox": tuple(round(v) for v in l.bbox)}
                                       for n, l in enumerate(res.lines, start=1)]),
                         hide_index=True, width="stretch")
            st.text_area("Texte (trié haut → bas, gauche → droite)", res.text, height=150)
        else:
            st.info("Aucun texte détecté.")
