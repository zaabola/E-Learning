"""Dev UI: analyse an uploaded PDF (P1-T11). Files go to data/tmp/pdf_debug/<sha256>/.

Test tool only: runs analyze_pdf directly (CPU process pool). The real pipeline goes through jobs (P1-T20).
"""

import hashlib

import pandas as pd
import streamlit as st

from assistant.app import common
from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import PdfAnalysis, analyze_pdf

_STATE = "debug_pdf_result"
_THUMBS_PER_ROW = 6


def render() -> None:
    with st.expander("Analyse PDF (P1-T11)"):
        st.caption("Outil de test : analyse directe dans le pool de processus "
                   "(le vrai pipeline passera par les jobs, P1-T20). Fichiers dans data/tmp/pdf_debug/. "
                   "Mode models : pypdfium2 ouvre le PDF et rend chaque page en image, rien d'autre (décision 007). "
                   "Mode text_layer (ancien) : pdfplumber lit aussi texte, images, dessins et tableaux.")
        upload = st.file_uploader("PDF", type=["pdf"], key="debug_pdf_upload")
        if upload is None:
            return
        mode = common.pdf_mode_picker("debug_pdf_mode")
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest() + ":" + mode
        if st.button("Analyser", key="debug_pdf_run"):
            folder = get_settings().data_dir / "tmp" / "pdf_debug" / sha.replace(":", "_")
            folder.mkdir(parents=True, exist_ok=True)
            pdf_path = folder / "input.pdf"
            pdf_path.write_bytes(data)
            try:
                with st.spinner("Analyse des pages…"):
                    res = analyze_pdf(pdf_path, folder / "previews", mode=mode)  # type: ignore[arg-type]
            except Exception as e:  # noqa: BLE001 - show any parsing error in the test tool
                st.error(f"Analyse impossible : {type(e).__name__}: {e}")
                return
            st.session_state[_STATE] = (sha, res)

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        res: PdfAnalysis = saved[1]
        m = st.columns(3)
        m[0].metric("Pages", len(res.pages))
        m[1].metric("Durée totale", f"{res.duration_ms} ms")
        m[2].metric("Images significatives", sum(len(v) for v in res.significant.values()))
        if res.mode == "models":
            st.caption("Mode models : seules la taille et l'image de chaque page sont lues (pas de couche texte).")
            rows = [{"page": p.page, "largeur (pt)": round(p.width, 1), "hauteur (pt)": round(p.height, 1),
                     "ms": p.duration_ms} for p in res.pages]
        else:
            rows = None
        st.dataframe(pd.DataFrame(rows or [{
            "page": p.page, "caractères": p.text_chars, "mots": p.text_words,
            "garbage_ratio": round(p.garbage_ratio, 3), "images": len(p.images),
            "significatives": len(res.significant.get(p.page, [])), "couverture": round(p.image_coverage, 3),
            "dessins": p.drawings, "tableaux": p.tables, "ms": p.duration_ms,
            "avertissements": "; ".join(p.warnings),
        } for p in res.pages]), hide_index=True, width="stretch")
        if res.ignored:
            st.caption("Images ignorées : " + ", ".join(f"p{i.page} #{i.xref} ({i.reason})" for i in res.ignored))
        for start in range(0, len(res.pages), _THUMBS_PER_ROW):
            cols = st.columns(_THUMBS_PER_ROW)
            for col, p in zip(cols, res.pages[start:start + _THUMBS_PER_ROW]):
                col.image(p.preview_path, caption=f"p. {p.page}", width="stretch")
