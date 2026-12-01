"""Dev UI for the study assistant.

Run from the repo root:  streamlit run assistant/app/streamlit_app.py
"""

import sys
from pathlib import Path

# Streamlit puts this file's folder on sys.path, not the repo root.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from assistant.app import (  # noqa: E402
    common, debug_chat, debug_chunks, debug_judge, debug_revision, debug_classify, debug_images, debug_index, debug_layout, debug_merge, debug_ocr,
    debug_pdf, debug_pdf_images, debug_retrieval, debug_scanned, debug_text_layer, debug_vision, sources_panel,
    tab_performance, tab_resume, tab_settings,
)

st.set_page_config(page_title="Study assistant (dev)", page_icon="📚", layout="wide")
common.init_once()

notebook = common.sidebar()

tabs = st.tabs(["📥 Sources", "💬 Chat", "📝 Résumé", "🎧 Podcast", "🎓 Learn", "🧪 Eval", "⚡ Performance", "⚙️ Settings"])
placeholders = {
    3: "Phase 6: podcast.",
    4: "Phase 7: quizzes, flashcards, mastery.",
    5: "Phase 2: evaluation runs.",
}
for i, text in placeholders.items():
    with tabs[i]:
        st.info(text)
        if notebook is None:
            st.caption("Create or select a notebook in the sidebar.")

with tabs[1]:
    debug_chat.render(notebook)
    debug_judge.render()                     # P1-T31: last judge result (read only)

with tabs[2]:
    tab_resume.render(notebook)
    debug_revision.render(notebook)          # decision 011: revision sheet (separate expander)

with tabs[0]:
    sources_panel.render(notebook)
    st.divider()
    st.subheader("Outils de test")
    debug_images.render()
    debug_ocr.render()
    debug_vision.render()
    debug_pdf.render()
    debug_classify.render()
    debug_text_layer.render()
    debug_pdf_images.render()
    debug_scanned.render()
    debug_merge.render()
    debug_chunks.render()
    debug_index.render()
    debug_retrieval.render()
    debug_layout.render()

with tabs[6]:
    tab_performance.render(notebook)
with tabs[7]:
    tab_settings.render()
