"""Dev UI: page classes (P1-T13) of an uploaded PDF. Files go to data/tmp/classify_debug/<sha256>/.

Test tool only: analyze_pdf (CPU pool) then classify_pdf in the Streamlit process, where SigLIP 2 is loaded
once if an unclear vector zone needs it. The real pipeline goes through jobs (P1-T20).
"""

import base64
import hashlib
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from assistant.app import common
from assistant.core.config import get_settings
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import PageClass, classify_pdf

_STATE = "debug_classify_result"
_VERDICTS = {"figure": "figure", "boxed_text": "encadré", "unclear": "ambiguë"}


def _thumb(path: str | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _candidates(p: PageClass) -> str:
    out = []
    for c in p.candidates:
        who = "SigLIP 2" if c.decided_by == "clip" else "code" if c.decided_by == "code" else "non vérifiée"
        score = f" {c.clip_kind} {c.score:.2f}" if c.score is not None else ""
        out.append(f"{_VERDICTS[c.code_verdict]} → {c.decision} ({who}{score}; "
                   f"{c.signals.boxes} boîtes, {c.signals.connectors} liaisons, texte {c.signals.text_ratio:.2f})")
    return " | ".join(out)


def render() -> None:
    with st.expander("Tri des pages (P1-T13)"):
        layout_on = bool(get_settings().section("layout").get("enabled", False))
        st.caption(
            "Mode models (décision 007) : chaque page est SCANNED (lue par les modèles) ; les schémas sont trouvés "
            "ensuite sur l'image de la page par la mise en page Tesseract + SigLIP 2 (voir « Pages lues par les "
            "modèles » ou « Mise en page »). Mode text_layer (ancien) : figures vectorielles pdfplumber, le code "
            "trouve OÙ et tranche les cas nets, SigLIP 2 ne regarde que les zones ambiguës "
            f"(layout.enabled = {layout_on}). Fichiers dans data/tmp/classify_debug/.")
        upload = st.file_uploader("PDF", type=["pdf"], key="debug_classify_upload")
        if upload is None:
            return
        mode = common.pdf_mode_picker("debug_classify_mode")
        force = st.checkbox("Forcer SigLIP 2 sur les zones ambiguës (même si layout.enabled est coupé ; "
                            "~17 s au premier chargement)", value=layout_on, key="debug_classify_clip")
        data = upload.getvalue()
        sha = hashlib.sha256(data).hexdigest() + ":" + mode
        if st.button("Trier les pages", key="debug_classify_run"):
            folder = get_settings().data_dir / "tmp" / "classify_debug" / sha.replace(":", "_")
            folder.mkdir(parents=True, exist_ok=True)
            pdf_path = folder / "input.pdf"
            pdf_path.write_bytes(data)
            try:
                t0 = time.perf_counter()
                with st.spinner("Analyse des pages…"):
                    analysis = analyze_pdf(pdf_path, folder / "previews", mode=mode)  # type: ignore[arg-type]
                with st.spinner("Tri des pages…"):
                    res = classify_pdf(pdf_path, analysis, folder / "figures", use_clip=force)
                total = int((time.perf_counter() - t0) * 1000)
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Tri impossible : {type(e).__name__}: {e}")
                return
            st.session_state[_STATE] = (sha, analysis.duration_ms, res, total)

        saved = st.session_state.get(_STATE)
        if not saved or saved[0] != sha:
            return
        _, analysis_ms, res, total = saved
        counts = pd.Series([p.page_class for p in res.pages]).value_counts()
        m = st.columns(5)
        m[0].metric("Pages", len(res.pages))
        m[1].metric("Durée totale", f"{total} ms")
        m[2].metric("Analyse", f"{analysis_ms} ms")
        m[3].metric("Tri", f"{res.duration_ms} ms", help="SigLIP 2 utilisé" if res.clip_used else "sans SigLIP 2")
        m[4].metric("Classes", " · ".join(f"{k} {v}" for k, v in counts.items()))
        st.dataframe(pd.DataFrame([{
            "page": p.page, "classe": p.page_class, "raison": p.reason,
            "figure": _thumb(p.figures[0].crop_path) if p.figures else None,
            "figures": len(p.figures),
            "zones candidates": _candidates(p),
            "avertissements": "; ".join(p.warnings),
        } for p in res.pages]), hide_index=True, width="stretch",
            column_config={"figure": st.column_config.ImageColumn("figure", width="medium")})
        figures = [(p.page, n, f) for p in res.pages for n, f in enumerate(p.figures, start=1) if f.crop_path]
        if figures:
            st.caption("Figures vectorielles trouvées")
            cols = st.columns(min(3, len(figures)))
            for i, (page, n, f) in enumerate(figures):
                who = f"SigLIP 2 {f.score:.2f}" if f.decided_by == "clip" else "code"
                cols[i % len(cols)].image(f.crop_path, caption=f"p. {page}, figure {n} ({who})", width="stretch")
