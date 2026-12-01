"""Dev UI, tab « 📝 Résumé », expander « Fiche de révision (décision 011) »: the revision sheet « mes notes vs le
cours » of a notebook (« Mes cours » by default), with, per chapter, the role and model used, the images sent
(notes pages rendered at pdf.render_dpi_ocr, figure crops, with their names) and the prompt. The job `revision`
runs in the worker. The structured course above is not touched.
"""

import streamlit as st

from assistant.core.notebooks import Notebook, list_notebooks
from assistant.core.revision import job as revision_job
from assistant.core.revision.sheet import check_line
from assistant.core.runtime.queue import task_rows

_DEFAULT = "Mes cours"


def render(sidebar_notebook: Notebook | None) -> None:
    with st.expander("Fiche de révision (décision 011)", expanded=False):
        st.caption("Par chapitre : 🎯 l'essentiel, ✅ / ❌ noté ou non dans les notes, ➕ apport des notes, ⚠️ mots à "
                   "vérifier. Un appel Super VL par chapitre avec notes ou schémas (texte du cours + images des "
                   "pages de notes + découpes), sinon Lightning en texte seul. Job `revision` (worker).")
        notebooks = list_notebooks()
        if not notebooks:
            st.info("Aucun notebook.")
            return
        names = [n.name for n in notebooks]
        default = names.index(_DEFAULT) if _DEFAULT in names else (
            names.index(sidebar_notebook.name) if sidebar_notebook and sidebar_notebook.name in names else 0)
        nb = notebooks[st.selectbox("Notebook", range(len(notebooks)), index=default, key="revision_nb",
                                    format_func=lambda i: names[i])]
        b1, b2, _ = st.columns([1, 1, 3])
        if b1.button("Générer la fiche", key="revision_dev_go"):
            revision_job.start(nb.id)
        if b2.button("Régénérer", key="revision_dev_regen"):
            revision_job.start(nb.id, refresh=True)
        running = revision_job.active_job(nb.id)
        if running:
            tasks = task_rows(running)
            done = sum(t["status"] in ("done", "failed") for t in tasks)
            st.info(f"Job en cours : {done} / {len(tasks) or '?'} chapitres (recharge la page pour suivre ; "
                    "worker : `python -m assistant.worker`).")
            return
        sheet = revision_job.latest(nb.id)
        if sheet is None:
            st.caption("Pas encore de fiche pour ce notebook.")
            return
        t = sheet["totals"]
        st.caption(f"Générée le {sheet['created_at']} · {t['chapters']} chapitres ({t['with_notes']} avec notes, "
                   f"{t['vision_calls']} appels vision) · ✅ {t['noted']} · ❌ {t['not_noted']} · ➕ {t['added']} · "
                   f"⚠️ {t['to_check']} · citations non soutenues {t['unsupported']}")
        if sheet["failed_chapters"]:
            st.error(f"Chapitres en échec : {sheet['failed_chapters']}")
        st.download_button("Télécharger le Markdown", sheet["markdown"], file_name="fiche_revision.md",
                           key="revision_dev_dl")
        if sheet.get("skipped_chapters"):
            st.caption(f"Chapitres ignorés (revision.skip_chapter_keywords, sans notes) : {sheet['skipped_chapters']}")
        for ch in sheet["chapters"]:
            hidden = " · **masqué (aucun point soutenu)**" if ch.get("hidden") else ""
            st.markdown(f"**{ch['title']}** — rôle `{ch['role']}` · `{ch['model']}` · {ch['duration_ms']} ms{hidden}")
            for d in ch.get("essentiel_dropped", []):
                st.caption(f"🎯 retiré (citation absente ou non soutenue) : {d}")
            st.markdown("\n".join(f"- 🎯 {x}" for x in ch["essentiel"]))
            if ch["has_notes"]:
                if ch.get("coverage"):
                    st.caption("Couverture par toutes les notes (✅ ≥ revision.noted_min_support, 🟡 ≥ "
                               f"partly_min_support) : {[c['support'] for c in ch['coverage']]} · le modèle disait "
                               f"✅ pour {len(ch.get('model_noted', []))} point(s) · ➕ retirés (déjà dans le cours) : "
                               f"{len(ch.get('added_dropped', []))}")
                st.markdown("\n".join([f"- ✅ {x}" for x in ch["noted"]]
                                      + [f"- 🟡 {x}" for x in ch.get("partly_noted", [])]
                                      + [f"- ❌ {x}" for x in ch["not_noted"]]
                                      + [f"- ➕ {x}" for x in ch["added"]]
                                      + [f"- ⚠️ {check_line(c)}" for c in ch["to_check"]]))
            if ch["images"]:
                cols = st.columns(min(len(ch["images"]), 4))
                for i, im in enumerate(ch["images"]):
                    try:
                        cols[i % len(cols)].image(im["path"], caption=f"Image {i + 1} : {im['label']}")
                    except Exception:  # noqa: BLE001 - a missing file must not break the tab
                        cols[i % len(cols)].caption(f"Image {i + 1} : {im['label']} (fichier absent)")
            if st.checkbox("Voir le prompt", key=f"revision_prompt_{ch['key']}"):
                st.code(ch["prompt"], language="markdown")
            if ch["citations_unsupported"] or ch["citations_fixed"]:
                st.caption(f"Citations corrigées : {ch['citations_fixed']} · non soutenues : "
                           f"{ch['citations_unsupported']}")
            st.divider()
