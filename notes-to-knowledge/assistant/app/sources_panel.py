"""Dev UI, Sources tab: real upload and per-page progress of the ingest job (P1-T20, decision 009).

Upload a PDF / Markdown / text file into the notebook chosen in the sidebar (upload.add_source → job ingest_file),
then follow each document: status (queued → extracting → partial → indexed | failed), pages read, chunks, the job
panel (progress, stage, time left, cancel / retry) and a grid of the pages (status, blocks, time, layout wait,
model, cache, warnings). Refreshes every 2 s while a document is being ingested. Jobs run in the worker:
`python -m assistant.worker`.
"""

import json

import pandas as pd
import streamlit as st

from assistant.app import common
from assistant.core.db import connect
from assistant.core.ingestion import upload
from assistant.core.notebooks import Notebook
from assistant.core.runtime.progress import job_progress

ACTIVE = ("queued", "extracting", "partial")
ICONS = {"queued": "⏳", "extracting": "⚙️", "partial": "🔄", "indexed": "✅", "failed": "❌"}
_UPLOAD_ROUND = "sources_upload_round"


def _documents(notebook_id: str) -> list[dict]:
    rows = connect().execute(
        "SELECT d.id, d.filename, d.kind, d.status, d.page_count, d.job_id, d.error, d.language, "
        " (SELECT COUNT(*) FROM pages p WHERE p.doc_id=d.id AND p.status='read') AS pages_read,"
        " (SELECT COUNT(*) FROM pages p WHERE p.doc_id=d.id AND p.status='failed') AS pages_failed,"
        " (SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id) AS chunks"
        " FROM documents d WHERE d.notebook_id=? ORDER BY d.created_at DESC", (notebook_id,)).fetchall()
    return [dict(r) for r in rows]


def _pages_table(doc_id: str) -> pd.DataFrame:
    rows = []
    for r in connect().execute("SELECT page_no, status, report_json FROM pages WHERE doc_id=? ORDER BY page_no",
                               (doc_id,)):
        rep = json.loads(r["report_json"]) if r["report_json"] else {}
        rows.append({"page": r["page_no"], "statut": r["status"], "blocs": rep.get("blocks"),
                     "durée (s)": round(rep["duration_ms"] / 1000, 1) if rep.get("duration_ms") else None,
                     "attente mise en page (s)": (round(rep["layout_wait_ms"] / 1000, 1)
                                                  if rep.get("layout_wait_ms") is not None else None),
                     "modèle": (rep.get("vision_model") or "").split("/")[-1],
                     "cache": {True: "oui", False: "non"}.get(rep.get("vision_cached"), ""),
                     "avertissements": " · ".join(rep.get("warnings") or [])})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["blocs"] = df["blocs"].astype("Int64")
    return df


def _document(d: dict) -> None:
    pages = (f" · {d['pages_read']}/{d['page_count']} pages lues" + (f" ({d['pages_failed']} en échec)"
             if d["pages_failed"] else "")) if d["page_count"] else ""
    label = f"{ICONS.get(d['status'], '•')} {d['filename']} — {d['status']}{pages} · {d['chunks']} chunks"
    with st.expander(label, expanded=d["status"] in ACTIVE):
        if d["error"]:
            st.error(d["error"])
        if d["job_id"] and (p := job_progress(d["job_id"])):
            common.job_panel(p, key_prefix=f"src-{d['id']}-")
        if d["kind"] == "pdf" and d["page_count"]:
            st.dataframe(_pages_table(d["id"]), hide_index=True, width="stretch")
        if st.button("Supprimer", key=f"src-del-{d['id']}"):
            try:
                upload.delete_source(d["id"])
                st.rerun()
            except Exception as e:  # noqa: BLE001 - Qdrant down: nothing is deleted, can be retried
                st.error(f"Suppression impossible ({type(e).__name__}: {e}). Qdrant doit tourner : "
                         "`docker compose up -d`.")


def _list(notebook_id: str) -> None:
    docs = _documents(notebook_id)
    if not docs:
        st.caption("Aucune source dans ce notebook.")
        return
    if any(d["status"] == "queued" for d in docs):
        st.info("Un document attend dans la file : si rien ne bouge, lance le worker : `python -m assistant.worker`.")
    for d in docs:
        _document(d)


def render(notebook: Notebook | None) -> None:
    st.subheader("Sources")
    if notebook is None:
        st.caption("Crée ou choisis un notebook dans la barre latérale.")
        return
    round_ = st.session_state.get(_UPLOAD_ROUND, 0)
    files = st.file_uploader("Ajouter des sources (PDF, Markdown, texte)", type=["pdf", "md", "markdown", "txt"],
                             accept_multiple_files=True, key=f"sources_upload_{round_}")
    if files and st.button("Ajouter au notebook", key="sources_add"):
        for f in files:
            res = upload.add_source(notebook.id, f.name, f.getvalue())
            msg = {"queued": "ajouté, analyse en file", "duplicate": "déjà dans le notebook",
                   "rejected": f"refusé ({res.reason})"}.get(res.status, res.status)
            (st.success if res.status == "queued" else st.warning)(f"{f.name} : {msg}")
        st.session_state[_UPLOAD_ROUND] = round_ + 1          # empty the uploader
    active = any(d["status"] in ACTIVE for d in _documents(notebook.id))
    st.fragment(_list, run_every=2.0 if active else None)(notebook.id)
