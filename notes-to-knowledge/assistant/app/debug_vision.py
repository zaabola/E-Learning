"""Dev UI: try the vision provider (P1-T09) on an uploaded image.

Test tool only: the calls run directly through run_sync. The real pipeline goes through jobs (P1-T20).
"""

import io
import time

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from assistant.core.config import ConfigError
from assistant.core.ingestion.text import markdown_to_blocks
from assistant.core.providers.base import ProviderError
from assistant.core.providers.ocr import ocr_nvidia
from assistant.core.providers.vision import TruncatedOutputError, describe_figure, transcribe_page
from assistant.core.runtime.aio import run_sync

_STATE = "debug_vision_result"
_LANGS = {"Français": "fr", "English": "en", "Mixte": "mixed", "Inconnue": "unknown"}


def _run(action: str, img: Image.Image, lang: str, context: str, with_ocr: bool) -> dict:
    t0 = time.perf_counter()
    if action == "transcribe":
        reply = run_sync(transcribe_page(img, lang_hint=lang))  # type: ignore[arg-type]
    else:
        reply = run_sync(describe_figure(img, context=context, lang=lang))  # type: ignore[arg-type]
    ms = int((time.perf_counter() - t0) * 1000)
    ocr = None
    if with_ocr:
        try:
            ocr = run_sync(ocr_nvidia(img)).text
        except (ConfigError, ProviderError) as e:
            ocr = f"(OCR impossible : {e})"
    return {"action": action, "reply": reply, "ms": ms, "ocr": ocr}


def render() -> None:
    with st.expander("Vision (P1-T09)"):
        st.caption("Outil de test : les appels passent directement par run_sync "
                   "(le vrai pipeline passera par les jobs, P1-T20).")
        upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"], key="debug_vision_upload")
        if upload is None:
            return
        try:
            img = Image.open(io.BytesIO(upload.getvalue()))
            img.load()
        except (UnidentifiedImageError, OSError) as e:
            st.error(f"Image illisible : {e}")
            return

        c1, c2 = st.columns(2)
        lang = _LANGS[c1.selectbox("Langue", list(_LANGS), key="debug_vision_lang")]
        with_ocr = c2.checkbox("Comparer avec l'OCR (P1-T08)", key="debug_vision_ocr")
        context = st.text_area("Contexte (texte autour de la figure, pour « Décrire la figure »)",
                               key="debug_vision_context", height=80)
        b1, b2 = st.columns(2)
        action = "transcribe" if b1.button("Transcrire la page", key="debug_vision_transcribe") else (
            "describe" if b2.button("Décrire la figure", key="debug_vision_describe") else None)
        if action:
            try:
                st.session_state[_STATE] = (upload.file_id, _run(action, img, lang, context, with_ocr))
            except TruncatedOutputError as e:
                st.error(str(e))
                with st.expander("Texte partiel reçu"):
                    st.code(e.partial, language="markdown")
                return
            except (ConfigError, ProviderError, ValueError) as e:
                st.error(str(e))
                return

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != upload.file_id:
            st.image(img, width=360)
            return
        res = saved[1]
        reply = res["reply"]
        m = st.columns(4)
        m[0].metric("Temps", f"{res['ms']} ms", delta="depuis le cache" if reply.cached else None, delta_color="off")
        m[1].metric("Modèle", reply.model.split("/")[-1], help=reply.model)
        m[2].metric("Tokens entrée", reply.tokens_in if reply.tokens_in is not None else "?")
        m[3].metric("Tokens sortie", reply.tokens_out if reply.tokens_out is not None else "?")
        st.caption(("Transcription de page" if res["action"] == "transcribe" else "Description de figure")
                   + (" · résultat servi par le cache (aucune requête)" if reply.cached else ""))

        left, right = st.columns(2) if res["ocr"] is not None else (st.container(), None)
        with left:
            rendered, raw, blocks = st.tabs(["Markdown rendu", "Texte brut", "Blocs (P1-T06)"])
            rendered.markdown(reply.text)
            raw.code(reply.text, language="markdown")
            parsed = markdown_to_blocks(reply.text, doc_id="debug", extractor="vlm")
            blocks.dataframe(pd.DataFrame([{"type": b.type, "niveau": b.level, "langue": b.language,
                                            "section": " > ".join(b.section_path), "texte": b.text[:200]}
                                           for b in parsed]), hide_index=True, width="stretch")
        if right is not None:
            with right:
                st.markdown("**OCR (P1-T08)**")
                st.text(res["ocr"] or "(aucun texte)")
        st.image(img, caption="Image envoyée", width=360)
