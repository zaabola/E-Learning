"""Dev UI, tab « 💬 Chat », expander « Juge (P1-T31) »: the last result of `python -m assistant.scripts.judge`
(data/eval/judge_<date>.json). Read only: no model call from the UI. Never shown in the student interface."""

import pandas as pd
import streamlit as st

from assistant.core.eval import judge


def render() -> None:
    with st.expander("Juge (P1-T31)", expanded=False):
        st.caption("Un modèle différent de celui qui a répondu note le chat (fidélité, citations, pertinence ; "
                   "0 / 0,5 / 1) et les points 🎯 de la fiche en cache. Lancer : `python -m assistant.scripts.judge`."
                   " Les notes servent à comparer des réglages : un juge LLM se trompe aussi.")
        latest = judge.latest_result()
        if latest is None:
            st.info("Pas encore de résultat dans data/eval/.")
            return
        path, r = latest
        s = r["summary"]
        st.caption(f"{path.name} · {r['created_at']} · prompt {r['prompt_version']} · moyennes {s['averages']} · "
                   f"bonne page citée {s['good_page_cited']} · refus hors sujet {s['refusal_ok']} · "
                   f"échecs du juge {s['judge_failed']}")
        rows = []
        for q in r["chat"]:
            m = q.get("marks", {})
            rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                         "fidélité": m.get("faithfulness", {}).get("score"),
                         "citations": m.get("citations", {}).get("score"),
                         "pertinence": m.get("relevance", {}).get("score"),
                         "bonne page citée": None if q["type"] == "hors_sujet" else q.get("good_page_cited"),
                         "refus correct": q.get("refusal_ok"), "rerank": q.get("top_rerank_score"),
                         "rédacteur": (q.get("writer_model") or "").split("/")[-1],
                         "juge": (q.get("judge_model") or "").split("/")[-1], "erreur": q.get("judge_error", "")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        t = r["threshold"]
        st.caption(f"Seuil « pas trouvé » : actuel {t['current']} · plus bas score normal {t.get('min_normal')} · "
                   f"plus haut hors sujet {t.get('max_off_topic')} · proposé {t['value']} ({t['note']}). "
                   "config.yaml n'est pas modifié.")
        if st.checkbox("Justifications du juge", key="judge_reasons"):
            for q in r["chat"]:
                for k, v in q.get("marks", {}).items():
                    st.caption(f"{q['id']} · {k} {v['score']} : {v['reason']}")
        if "sheet" in r:
            st.markdown(f"**Fiche en cache** : {s.get('sheet')}")
            pts = r["sheet"].get("points", [])
            if pts:
                st.dataframe(pd.DataFrame([{"chapitre": p["chapter"], "point": p["point"],
                                            "verdict": p.get("verdict", "échec"), "raison": p.get("reason", ""),
                                            "juge": p["judge_model"].split("/")[-1]} for p in pts]),
                             hide_index=True, width="stretch")
