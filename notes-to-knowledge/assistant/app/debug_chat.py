"""Dev UI: chat engine (P1-T22, decision 009) on a real notebook.

Choose the notebook (« Test prof » by default when it exists), the answer language and the sources; ask a question;
the answer is streamed, then shown cleaned (invalid citation numbers removed) with its citations (file, page,
section, snippet, figure crop) and a debug popover (role, model, images sent, the 8 sources with their rerank score,
invalid citations, timings). Real API calls (embedding, rerank, chat or vision); messages saved in chat_messages.
Block.debug never reaches the chat.
"""

import uuid

import pandas as pd
import streamlit as st

from assistant.app import debug_index
from assistant.core.chat.engine import ChatTurn, answer_stream
from assistant.core.config import get_settings
from assistant.core.db import connect
from assistant.core.indexing.store import get_store
from assistant.core.notebooks import Notebook, list_notebooks

_HISTORY = "debug_chat_history"
_SESSION = "debug_chat_session"
_DEFAULT = "Test prof"


def _documents(notebook_id: str) -> list[dict]:
    return [dict(r) for r in connect().execute(
        "SELECT id, filename, status FROM documents WHERE notebook_id=? ORDER BY created_at", (notebook_id,))]


def _show_turn(turn: ChatTurn) -> None:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        st.markdown(turn.answer)
        if turn.citations:
            st.caption("Citations")
            for c in turn.citations:
                page = f", p. {c.page}" if c.page is not None else ""
                section = f" · {' › '.join(c.section_path)}" if c.section_path else ""
                st.caption(f"[{c.n}] **{c.filename}**{page}{section} — « {c.snippet.replace(chr(10), ' ')[:160]}… »")
                if c.image_path:
                    st.image(c.image_path, width=320)
        d = turn.debug
        with st.popover("Debug"):
            if d.get("rewritten_question"):
                st.markdown(f"**Question réécrite** (mémoire, {d.get('history_turns')} échange(s), "
                            f"{d.get('rewrite_ms')} ms) : {d['rewritten_question']}")
            elif d.get("history_turns"):
                st.caption(f"Question gardée telle quelle ({d.get('rewrite_note') or 'déjà complète'})")
            if d.get("top_rerank_score") is not None:
                verdict = ("**« pas trouvé » décidé par le seuil** (aucun appel au modèle)"
                           if d.get("not_found_by_threshold") else "au-dessus du seuil")
                st.caption(f"Meilleur passage : score de rerank {d['top_rerank_score']} "
                           f"(seuil {d.get('not_found_threshold')}) → {verdict}")
            if d.get("parts"):
                st.caption(f"Parties sans citation : {d.get('uncited_parts')} / {d.get('parts')}")
            st.caption(f"rôle **{turn.role}** · modèle `{d.get('model')}` · langue {turn.language} · "
                       f"pas trouvé : {turn.not_found} · prompt {d.get('prompt_version')}")
            if d.get("figure_reason"):
                st.caption(f"Images envoyées ({len(d['images'])}) : {d['figure_reason']}")
            for f in d.get("citations_fixed") or []:
                st.caption(f"**Citation corrigée** {f['from']} → [{f['to']}] (mots couverts {f['support_from']} → "
                           f"{f['support_to']}) : « {f['sentence']} »")
            for u in d.get("citations_unsupported") or []:
                st.caption(f"Citation non soutenue {u['cited']} (meilleure source [{u['best_source']}], "
                           f"{u['best_support']}) : « {u['sentence']} »")
            if d.get("invalid_citations"):
                st.caption(f"Numéros de citation invalides retirés : {d['invalid_citations']}")
            if d.get("error"):
                st.error(d["error"])
            st.caption(f"Temps (ms) : {d.get('timings_ms')}")
            sources = d.get("retrieval", {}).get("sources", [])
            if sources:
                st.dataframe(pd.DataFrame(sources), hide_index=True, width="stretch")


def render(sidebar_notebook: Notebook | None) -> None:
    with st.expander("Chat (P1-T22)", expanded=True):
        s = get_settings()
        cfg = s.section("chat")
        st.caption(f"Réponse uniquement à partir des sources (8 passages après rerank), citations [n] vérifiées, "
                   f"« pas trouvé » sinon. Schémas : send_figures = {cfg['send_figures']} (au plus "
                   f"{cfg['max_images']} images, rôle vision). Vrais appels API ; messages enregistrés dans "
                   "chat_messages.")
        if s.qdrant_url != ":memory:" and not get_store().reachable():
            st.error(f"Qdrant ne répond pas sur {s.qdrant_url}. {debug_index._START}")
            return
        notebooks = list_notebooks()
        if not notebooks:
            st.info("Aucun notebook : crée-en un dans la barre latérale et ajoute des sources.")
            return
        names = [n.name for n in notebooks]
        default = names.index(_DEFAULT) if _DEFAULT in names else (
            names.index(sidebar_notebook.name) if sidebar_notebook and sidebar_notebook.name in names else 0)
        left, mid = st.columns([2, 1])
        nb = notebooks[left.selectbox("Notebook", range(len(notebooks)), index=default, key="debug_chat_nb",
                                      format_func=lambda i: names[i])]
        language = mid.selectbox("Langue de la réponse", ["auto", "fr", "en"], key="debug_chat_lang")
        docs = [d for d in _documents(nb.id) if d["status"] != "failed"]
        if not docs:
            st.info("Ce notebook n'a pas encore de source : ajoute-en dans l'onglet Sources.")
            return
        labels = {d["id"]: f"{d['filename']} ({d['status']})" for d in docs}
        chosen = st.multiselect("Sources utilisées", list(labels), default=list(labels), format_func=labels.get,
                                key=f"debug_chat_docs_{nb.id}")
        session = st.session_state.setdefault(_SESSION, uuid.uuid4().hex)
        history: list[ChatTurn] = st.session_state.setdefault(_HISTORY, {}).setdefault(nb.id, [])
        for turn in history:
            _show_turn(turn)
        with st.form(f"debug_chat_form_{nb.id}", clear_on_submit=True):
            question = st.text_input("Question", placeholder="Quel est le code secret ?")
            sent = st.form_submit_button("Envoyer")
        if not (sent and question.strip()):
            if history and st.button("Effacer la conversation", key=f"debug_chat_clear_{nb.id}"):
                history.clear()
                st.session_state[_SESSION] = uuid.uuid4().hex     # new session: the memory starts empty
                st.rerun()
            return
        doc_ids = None if set(chosen) == set(labels) else chosen
        tokens, done = answer_stream(nb.id, session, question.strip(),
                                     language=None if language == "auto" else language, doc_ids=doc_ids)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                st.write_stream(tokens)
                turn = done()
            except Exception as e:  # noqa: BLE001 - show any error in the test tool
                st.error(f"Réponse impossible : {type(e).__name__}: {e}")
                return
        history.append(turn)
        st.rerun()                                         # show the cleaned answer, citations and debug
