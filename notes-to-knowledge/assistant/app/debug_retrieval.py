"""Dev UI: retrieval (P1-T21, decision 009) on the notebook "debug" filled in « Index (P1-T19) ».

Hybrid search (retrieval.top_k candidates, RRF fusion), then rerank (retrieval.rerank_top_n kept) on chunk.text.
Shows the kept chunks with their rerank score, fusion rank, file, pages, section and size; all the candidates with
their fusion rank and score; the timings; the note when the rerank failed. Real API calls (embedding of the question,
rerank), through the cache. When Qdrant does not answer, the in-memory index of the « Index » window is used.
"""

import hashlib

import pandas as pd
import streamlit as st

from assistant.app import debug_index
from assistant.core.chat.retriever import RetrievalResult, retrieve
from assistant.core.config import get_settings
from assistant.core.indexing.chunker import approx_tokens
from assistant.core.indexing.store import get_store
from assistant.core.runtime.aio import run_sync

_NOTEBOOK = debug_index._NOTEBOOK


def _pages(c) -> str:
    if c.page_start is None:
        return ""
    return str(c.page_start) if c.page_start == c.page_end else f"{c.page_start}–{c.page_end}"


def _top_table(res: RetrievalResult) -> pd.DataFrame:
    fusion_rank = {c.chunk.id: i for i, c in enumerate(res.candidates, start=1)}
    df = pd.DataFrame([{
        "rang": i, "score rerank": None if c.rerank_score is None else round(c.rerank_score, 3),
        "rang fusion": fusion_rank.get(c.chunk.id), "fichier": c.chunk.filename, "pages": _pages(c.chunk),
        "section": " › ".join(c.chunk.section_path), "jetons": approx_tokens(c.chunk.text),
        "texte": c.chunk.text.replace("\n", " ")[:140],
    } for i, c in enumerate(res.top, start=1)])
    df["rang fusion"] = df["rang fusion"].astype("Int64")
    return df


def _candidates_table(res: RetrievalResult) -> pd.DataFrame:
    kept = {c.chunk.id for c in res.top}
    return pd.DataFrame([{
        "rang fusion": i, "score fusion": round(c.fusion_score, 4), "retenu": "✓" if c.chunk.id in kept else "",
        "fichier": c.chunk.filename, "pages": _pages(c.chunk), "section": " › ".join(c.chunk.section_path),
        "jetons": approx_tokens(c.chunk.text),
    } for i, c in enumerate(res.candidates, start=1)])


def render() -> None:
    with st.expander("Recherche (P1-T21)"):
        s = get_settings()
        cfg = s.section("retrieval")
        st.caption(f"Recherche hybride ({cfg['top_k']} candidats, fusion RRF) puis rerank Nemotron Rerank 8B sur le "
                   f"texte des chunks ({cfg['rerank_top_n']} retenus), dans le notebook `{_NOTEBOOK}` rempli par la "
                   "fenêtre « Index (P1-T19) ». Si le rerank échoue, l'ordre de la fusion est gardé avec une note.")
        server_ok = s.qdrant_url == ":memory:" or get_store().reachable()
        memory = not server_ok or bool(st.session_state.get("debug_index_memory"))
        if not server_ok and debug_index._MEMORY not in st.session_state:
            st.info(f"Qdrant ne répond pas. {debug_index._START} Ou utilise l'index en mémoire de la fenêtre "
                    "« Index (P1-T19) ».")
            return
        store = debug_index._store(memory)
        st.caption("Index : " + ("en mémoire (session)" if memory else f"Qdrant `{s.qdrant_url}`"))
        if not store.documents(_NOTEBOOK):
            st.caption("Aucun document dans le notebook `debug` : indexe d'abord un fichier dans « Index (P1-T19) ».")
            return
        query = st.text_input("Question", key="debug_retrieval_query", placeholder="Quel est le code secret ?")
        if not query:
            return
        try:
            res = run_sync(retrieve(_NOTEBOOK, query, store=store))
        except Exception as e:  # noqa: BLE001 - show any error in the test tool
            st.error(f"Recherche impossible : {type(e).__name__}: {e}")
            return
        m = st.columns(5)
        m[0].metric("Candidats", len(res.candidates))
        m[1].metric("Retenus", len(res.top))
        m[2].metric("Recherche", f"{res.timings_ms.get('search', 0)} ms")
        m[3].metric("Rerank", f"{res.timings_ms.get('rerank', 0)} ms")
        m[4].metric("Total", f"{res.timings_ms.get('total', 0)} ms")
        if res.note:
            st.warning(res.note)
        if not res.top:
            st.info("Aucun passage trouvé.")
            return
        st.markdown(f"**{len(res.top)} retenus** (ordre du rerank)" if res.reranked else "**Retenus** (ordre de la fusion)")
        st.dataframe(_top_table(res), hide_index=True, width="stretch")
        with st.popover(f"Les {len(res.candidates)} candidats de la fusion"):
            st.dataframe(_candidates_table(res), hide_index=True, width="stretch")
        # The key depends on the result: with a fixed key and the same options (1..8), Streamlit kept the labels of
        # the previous question while showing the new text.
        digest = hashlib.blake2b(("\n".join([query] + [c.chunk.id for c in res.top])).encode("utf-8"),
                                 digest_size=6).hexdigest()
        n = st.selectbox("Texte d'un passage retenu", list(range(1, len(res.top) + 1)),
                         key=f"debug_retrieval_pick_{digest}",
                         format_func=lambda i: f"{i} — {res.top[i - 1].chunk.filename} · "
                                               f"{' › '.join(res.top[i - 1].chunk.section_path) or '(début)'}")
        st.markdown(res.top[n - 1].chunk.text)
