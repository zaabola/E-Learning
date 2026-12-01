"""Dev UI: Qdrant hybrid index (P1-T19, decision 009). Index a document's chunks in the notebook "debug", then show,
for one question, the rank of each chunk in the dense branch, the BM25 branch and the RRF fusion.

Test tool only. The document is read and chunked like in « Découpage (P1-T18) » (a PDF goes through the cache).
Embeddings are real API calls (cache + limiter). When Qdrant does not answer, the command to start it is shown, and
an in-memory index (kept in this browser session only, nothing saved) can be used instead.
"""

import hashlib

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

from assistant.app.debug_chunks import document_ir
from assistant.core.config import get_settings
from assistant.core.indexing.chunker import chunk_document
from assistant.core.indexing.store import SearchExplain, Store, get_store
from assistant.core.runtime.aio import run_sync

_NOTEBOOK = "debug"
_MEMORY = "debug_index_memory_store"
_START = "Démarre Docker Desktop, puis à la racine du dépôt : `docker compose up -d` (Qdrant sur http://localhost:6333)."


def _store(memory: bool) -> Store:
    if not memory:
        return get_store()
    if _MEMORY not in st.session_state:
        st.session_state[_MEMORY] = Store(client=QdrantClient(location=":memory:"), local=True)
    return st.session_state[_MEMORY]


def _explain_table(ex: SearchExplain) -> pd.DataFrame:
    """Ranks are 1-based; an empty cell = the chunk is not among that branch's candidates."""
    df = pd.DataFrame([{
        "fusion": h.fusion_rank, "dense": h.dense_rank, "BM25": h.bm25_rank,
        "score fusion": h.fusion_score, "score dense": h.dense_score, "score BM25": h.bm25_score,
        "fichier": h.chunk.filename, "page": h.chunk.page_start,
        "section": " › ".join(h.chunk.section_path), "texte": h.chunk.text.replace("\n", " ")[:140],
    } for h in ex.hits])
    for col in ("fusion", "dense", "BM25", "page"):
        if col in df:
            df[col] = df[col].astype("Int64")           # integers with empty cells (Arrow-compatible)
    return df


def render() -> None:
    with st.expander("Index (P1-T19)"):
        s = get_settings()
        cfg = s.section("indexing")
        st.caption(f"Qdrant `{s.qdrant_url}`, collection `{s.section('qdrant')['collection']}`, notebook de test "
                   f"`{_NOTEBOOK}`. Vecteur dense (Nemotron Embed, cache + limiteur) + BM25 maison, fusion RRF "
                   f"({cfg['prefetch_limit']} candidats par branche). Le payload ne contient ni embed_text ni debug.")
        server_ok = s.qdrant_url == ":memory:" or get_store().reachable()
        if not server_ok:
            st.error(f"Qdrant ne répond pas sur {s.qdrant_url}. {_START}")
        memory = st.checkbox("Index en mémoire (test, rien n'est gardé)", value=not server_ok, key="debug_index_memory")
        if not server_ok and not memory:
            return
        store = _store(memory)
        st.warning("Indexer fait de **vrais appels d'embedding** (et, pour un PDF pas encore lu, de lecture des pages), "
                   "passés par le cache.")
        upload = st.file_uploader("PDF, Markdown ou texte à indexer", type=["pdf", "md", "markdown", "txt"],
                                  key="debug_index_upload")
        if upload is not None and st.button("Indexer ce document", key="debug_index_run"):
            data = upload.getvalue()
            try:
                with st.spinner("Lecture (cache), découpage, embeddings et écriture dans Qdrant…"):
                    ir = document_ir(upload.name, data, hashlib.sha256(data).hexdigest())
                    ir.notebook_id = _NOTEBOOK
                    chunks = chunk_document(ir, "Notebook de test")
                    n = run_sync(store.replace_doc(ir.doc_id, chunks))
                st.success(f"{upload.name} : {n} chunks indexés.")
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Indexation impossible : {type(e).__name__}: {e}")

        indexed = store.documents(_NOTEBOOK)
        if indexed:
            st.markdown("**Documents indexés** (notebook `debug`)")
            for doc_id, d in indexed.items():
                left, right = st.columns([4, 1])
                left.caption(f"{d['filename'] or doc_id} — {d['chunks']} chunks · `{doc_id}`")
                if right.button("Retirer", key=f"debug_index_del_{doc_id}"):
                    store.delete_doc(doc_id)
                    st.rerun()
        else:
            st.caption("Aucun document indexé dans le notebook `debug`.")
            return

        query = st.text_input("Question", key="debug_index_query", placeholder="Quel est le code secret ?")
        if not query:
            return
        try:
            ex = run_sync(store.explain_search(_NOTEBOOK, query, limit=int(cfg["prefetch_limit"])))
        except Exception as e:  # noqa: BLE001 - show any error in the test tool
            st.error(f"Recherche impossible : {type(e).__name__}: {e}")
            return
        st.caption(f"Mots BM25 de la question : {', '.join(ex.tokens) or '—'} · temps {ex.timings_ms} · "
                   "rang vide = le chunk n'est pas parmi les candidats de cette branche")
        st.dataframe(_explain_table(ex), hide_index=True, width="stretch")

