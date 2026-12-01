"""Dev UI, tab « 📝 Résumé »: the structured course of a notebook (Phase 5 light, version 1, decision 010).

Choose the notebook (« Test prof » by default), the language and the main document; « Générer le cours » starts a
job `resume` (worker: `python -m assistant.worker`), « Régénérer » does the same but calls the model again for every
chapter (refresh: the cache is replaced). Progress chapter by chapter while the job runs; then the course: summary
with [fichier, p. X] citations, « À retenir » boxes, figures with their description, « ✍️ Tes notes ». A debug
expander per chapter (sources, corrected and unsupported citations, uncited sentences, time).
"""

import pandas as pd
import streamlit as st

from assistant.core.notebooks import Notebook, list_notebooks
from assistant.core.resume import job as resume_job
from assistant.core.resume import prompts as P
from assistant.core.resume.plan import documents
from assistant.core.runtime.queue import task_rows

_DEFAULT = "Test prof"
_STATUS = {"pending": "⏳ en attente", "running": "✍️ en cours", "done": "✅ écrit", "failed": "❌ échec",
           "skipped": "— ignoré"}


def _progress(job_id: str) -> None:
    rows = resume_job.jobs_of_id(job_id)
    if rows is None:
        return
    if rows["status"] in ("queued", "running"):
        tasks = task_rows(job_id)
        if not tasks:
            st.info("Plan du cours en préparation (chapitres, rattachement des notes)…" if rows["status"] == "running"
                    else "Job en file : si rien ne bouge, lance le worker : `python -m assistant.worker`.")
        else:
            done = sum(t["status"] in ("done", "failed") for t in tasks)
            st.progress(done / len(tasks), text=f"Chapitres écrits : {done} / {len(tasks)}")
            st.dataframe(pd.DataFrame([{"chapitre": t["key"].split(":", 1)[1], "état": _STATUS.get(t["status"],
                                        t["status"]), "durée (s)": round((t["duration_ms"] or 0) / 1000, 1)}
                                       for t in tasks]), hide_index=True, width="stretch")
    else:
        st.session_state.pop("resume_job", None)
        st.rerun()


def _chapter(ch: dict, lang: str) -> None:
    st.markdown(f"## {ch['title']}")
    if ch["body"]:
        st.markdown(ch["body"])
    for box in ch["important"]:
        st.info(f"📌 **{P.IMPORTANT_TITLE.get(lang, 'À retenir')}** — {box['text']} {box['citation']}")
    for f in ch["figures"]:
        try:
            st.image(f["image_path"], width=480, caption=f"{P.FIGURE_TITLE.get(lang, 'Schéma')} {f['citation']}")
        except Exception:  # noqa: BLE001 - a missing crop must not break the course
            st.caption(f"(image introuvable : {f['image_path']})")
        with st.expander("Description du schéma"):
            st.markdown(f["description"])
    if ch["notes"]:
        with st.container(border=True):
            st.markdown(f"{P.NOTES_MARKER} **{P.NOTES_TITLE.get(lang, 'Tes notes')}**"
                        + (" _(recopiées telles quelles : le modèle ne les a pas résumées)_" if ch["notes_fallback"]
                           else ""))
            st.markdown(ch["notes"])
    s = ch["stats"]
    with st.expander(f"Debug — {ch['key']}"):
        st.caption(f"Phrases avec citation : {s['parts'] - s['uncited']} / {s['parts']} (par le modèle "
                   f"{s['cited_by_model']}, ajoutées par le code {s['added_by_code']}) · appels : {s['calls']} · "
                   f"passages des notes : {s['notes_passages']} · {ch['duration_ms']} ms · modèle `{ch['model']}`")
        if ch["merged_titles"]:
            st.caption(f"Sections courtes fusionnées dans ce chapitre : {ch['merged_titles']}")
        for f in ch["citations_fixed"]:
            st.caption(f"**Citation corrigée** {f['from']} → [{f['to']}] ({f['support_from']} → {f['support_to']}) : "
                       f"« {f['sentence']} »")
        for a in ch.get("citations_added", []):
            st.caption(f"Citation ajoutée par le code [{a['to']}] (mots couverts {a['support']}) : « {a['sentence']} »")
        for u in ch["citations_unsupported"]:
            st.caption(f"Citation non soutenue ⚠️ {u['cited']} (meilleure source [{u['best_source']}], "
                       f"{u['best_support']}) : « {u['sentence']} »")
        if ch["invalid_citations"]:
            st.caption(f"Numéros de citation invalides retirés : {ch['invalid_citations']}")
        st.dataframe(pd.DataFrame(ch["sources"]), hide_index=True, width="stretch")


def _course(result: dict, fresh: bool) -> None:
    t = result["totals"]
    lang = result["language"]
    if not fresh:
        st.warning("Les documents (ou les réglages) ont changé depuis ce cours : « Générer le cours » le met à jour "
                   "(seuls les chapitres changés rappellent le modèle).")
    ratio = f"{t['cited_ratio']:.0%}" if t["cited_ratio"] is not None else "—"
    st.caption(f"Généré le {result['created_at']} · {t['chapters']} chapitres · phrases citées {ratio} "
               f"({t['fact_sentences'] - t['uncited']} / {t['fact_sentences']} : {t.get('cited_by_model')} par le "
               f"modèle, {t.get('added_by_code')} ajoutées par le code) · citations corrigées {t['fixed']} · "
               f"non soutenues ⚠️ {t['unsupported']} · encadrés {t['important_boxes']} · schémas {t['figures']}")
    if result["failed_chapters"]:
        st.error(f"Chapitres en échec : {result['failed_chapters']}")
    with st.expander("Plan et rattachement des notes"):
        st.dataframe(pd.DataFrame(result["documents"]), hide_index=True, width="stretch")
        rows = [{"chapitre": a["chapter"], "similarité": p["similarity"], "passage": p["text"]}
                for a in result["notes_attachment"] for p in a["passages"]]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.download_button("Télécharger le Markdown", resume_job.markdown_with_images(result["markdown"]),
                       file_name="cours.md", mime="text/markdown")          # images inside (data: URL)
    for ch in result["chapters"]:
        _chapter(ch, lang)


def render(sidebar_notebook: Notebook | None) -> None:
    st.subheader("Cours structuré (Phase 5 allégée, version 1)")
    st.caption("Un chapitre par section du document principal ; Lightning résume TOUS ses passages, une citation "
               "[fichier, p. X] par phrase, vérifiée par le code (⚠️ = non soutenue). Encadrés « À retenir » et "
               "schémas insérés par le code ; les notes sont rattachées au chapitre le plus proche (✍️).")
    notebooks = list_notebooks()
    if not notebooks:
        st.info("Aucun notebook : crée-en un dans la barre latérale.")
        return
    names = [n.name for n in notebooks]
    default = names.index(_DEFAULT) if _DEFAULT in names else (
        names.index(sidebar_notebook.name) if sidebar_notebook and sidebar_notebook.name in names else 0)
    c1, c2, c3 = st.columns([2, 1, 2])
    nb = notebooks[c1.selectbox("Notebook", range(len(notebooks)), index=default, key="resume_nb",
                                format_func=lambda i: names[i])]
    language = c2.selectbox("Langue", ["auto", "fr", "en"], key="resume_lang")
    docs = documents(nb.id)
    if not docs:
        st.info("Ce notebook n'a pas encore de document indexé.")
        return
    main_default = max(range(len(docs)), key=lambda i: docs[i]["chunks"])
    main = docs[c3.selectbox("Document principal (donne les chapitres)", range(len(docs)), index=main_default,
                             key=f"resume_main_{nb.id}", format_func=lambda i: f"{docs[i]['filename']} "
                             f"({docs[i]['chunks']} chunks)")]
    main_id = None if main["id"] == docs[main_default]["id"] else main["id"]
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Générer le cours", type="primary", key="resume_go"):
        st.session_state["resume_job"] = resume_job.start(nb.id, language=language, main_doc_id=main_id)
    if b2.button("Régénérer", key="resume_regen", help="Rappelle le modèle pour chaque chapitre (remplace le cache)"):
        st.session_state["resume_job"] = resume_job.start(nb.id, language=language, main_doc_id=main_id,
                                                          refresh=True)
    running = st.session_state.get("resume_job") or resume_job.active_job(nb.id)
    if running:
        st.fragment(_progress, run_every=1.5)(running)
        return
    last = resume_job.jobs_of(nb.id, limit=1)
    if last and last[0]["status"] == "failed":
        st.error(f"Le dernier job a échoué : {last[0]['error'][:500]}")
    result = resume_job.latest(nb.id)
    if result is None:
        st.info("Pas encore de cours pour ce notebook : clique sur « Générer le cours ».")
        return
    fresh = result["content_hash"] == resume_job.current_hash(nb.id, result["language"], result["main_doc_id"],
                                                              result.get("doc_ids"))
    _course(result, fresh)
