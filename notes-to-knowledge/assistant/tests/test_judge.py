"""P1-T31 (decision 009): LLM judge, with the chat engine's fakes (FakeStream: streamed answer; non-streamed calls,
here the judge, return `stream.rewrite`). No real API call."""

import asyncio
import json

import pytest
import yaml

from assistant.core.db import connect, now
from assistant.core.eval import judge
from assistant.tests.test_chat_engine import chat  # noqa: F401 (fixture)
from assistant.tests.test_retriever import fake_rerank  # noqa: F401 (fixture)
from assistant.tests.test_store import fake_embed  # noqa: F401 (fixture)

MARKS = {"faithfulness": {"score": 1, "reason": "tout est dans [1]"},
         "citations": {"score": 0.7, "reason": "presque"},
         "relevance": {"score": 0.2, "reason": "à côté"}}


@pytest.fixture
def setup(chat, tmp_settings, tmp_path):  # noqa: F811
    chat.index()
    qfile = tmp_path / "q.yaml"
    qfile.write_text(yaml.safe_dump([
        {"id": "q01", "question": "Quel est le code secret ?", "expected": "ZEBRA-42", "page": 2, "type": "cours"},
        {"id": "q02", "question": "Où le cycle de Calvin fixe-t-il le CO2 ?", "expected": "stroma", "page": 9,
         "type": "cours"},
        {"id": "q09", "question": "Quelle est la capitale du Pérou ?", "expected": "pas trouvé", "page": None,
         "type": "hors_sujet"}], allow_unicode=True), encoding="utf-8")
    tmp_settings.raw["judge"].update(notebook=chat.nb.name, questions=str(qfile), sheet_notebook=chat.nb.name)
    chat.stream.reply = "Le code secret est ZEBRA-42 [1]."
    chat.stream.rewrite = json.dumps(MARKS)
    return chat


def test_the_judge_is_never_the_writer(tmp_settings):
    lightning, super_vl = tmp_settings.model("chat").id, tmp_settings.model("judge").id
    assert judge.judge_role(lightning) == "judge" and judge.judge_role(super_vl) == "judge_alt"
    assert tmp_settings.model("judge").fallbacks == [] and tmp_settings.model("judge_alt").fallbacks == []
    assert tmp_settings.model("judge").temperature == 0 and tmp_settings.model("judge_alt").id != super_vl


def test_threshold_proposal_is_indicative():
    t = judge.propose_threshold([-1.4, -2.3], [-3.4, -3.9])
    assert t["value"] == -2.85 and t["note"].startswith("indicatif (seulement 2 questions hors sujet)")
    assert judge.propose_threshold([-2.0], [-1.5])["value"] is None


def test_chat_marks_page_check_off_topic_and_saved_json(setup):
    r = asyncio.run(judge.run(sheet=False))
    q1, q2, q9 = r["chat"]
    assert q1["marks"]["faithfulness"]["score"] == 1 and q1["marks"]["citations"]["score"] == 0.5
    assert q1["marks"]["relevance"]["score"] == 0.0 and q1["judge_model"] == setup.stream.rewrites[-1]["model"]
    assert q1["judge_model"].endswith("super-vl-120b-a12b") and q1["writer_model"].endswith("lightning-30b-a3b")
    assert q1["good_page_cited"] is True and q2["good_page_cited"] is False         # p. 9 is not cited
    assert q9["refusal_ok"] is False and "marks" not in q9                          # no judge call off-topic
    assert r["summary"]["good_page_cited"] == "1/2" and r["summary"]["refusal_ok"] == "0/1"
    assert not connect().execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]     # save=False
    path = judge.save(r)
    assert path.parent.name == "eval" and judge.latest_result()[1]["chat"][0]["id"] == "q01"
    judge_prompt = setup.stream.rewrites[0]["messages"][0]["content"]          # q01 = the first judge call
    assert "EXPECTED ANSWER (written by the teacher): ZEBRA-42" in judge_prompt and "[1] (cours.pdf, p. 2)" in judge_prompt


def test_failed_judge_is_recorded_and_the_run_goes_on(setup):
    setup.stream.rewrite = "pas du JSON"
    r = asyncio.run(judge.run(sheet=False))
    assert r["chat"][0]["judge_error"].startswith("échec du juge") and r["summary"]["judge_failed"] == 2


def test_cached_sheet_points_judged_by_the_other_model(setup, tmp_settings):
    sheet = {"created_at": "2026-11-30", "chapters": [
        {"title": "Chapitre 2", "role": "vision", "hidden": False, "prompt": "x\nSOURCES:\n[1] (cours.pdf, p. 2)\n"
         "Le code secret est ZEBRA-42.\nALL THE STUDENT'S NOTES (...)\n- note", "essentiel": [
             "Le code secret est ZEBRA-42 [cours.pdf, p. 2]."]},
        {"title": "Masqué", "role": "chat", "hidden": True, "prompt": "", "essentiel": []}]}
    connect().execute("INSERT INTO jobs (id, notebook_id, type, params_json, status, created_at, result_json)"
                      " VALUES ('j1', ?, 'revision', '{}', 'done', ?, ?)", (setup.nb.id, now(), json.dumps(sheet)))
    setup.stream.rewrite = json.dumps({"verdict": "Supported", "reason": "dans la source"})
    res = asyncio.run(judge.judge_sheet(setup.nb.id))
    (p,) = res["points"]
    assert p["verdict"] == "supported" and p["judge_model"].endswith("nano-omni-30b-a3b-reasoning")
    prompt = setup.stream.rewrites[-1]["messages"][0]["content"]
    assert "Le code secret est ZEBRA-42." in prompt and "ALL THE STUDENT" not in prompt
