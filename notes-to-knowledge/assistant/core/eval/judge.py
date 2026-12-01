"""P1-T31 (decision 009): LLM judge, light version of P2-T03. Outside the student app.

- **Chat**: each hand-written question is asked to the real chat engine on `judge.notebook` (no streaming,
  save=False). The judge gets the question, the numbered sources given to the chat, the answer with its [n] and the
  expected answer, and scores faithfulness, citations and relevance (0 / 0.5 / 1, with a short reason). Two checks
  by the code, without any call: the expected page is among the cited pages; off-topic → correct refusal yes/no.
- **Revision sheet**: every 🎯 point of the CACHED sheet of `judge.sheet_notebook` (never regenerated) is scored
  supported / partial / wrong against its course sources.
- **The judge is never the writer**: role `judge` (Super VL) for answers written by Lightning, `judge_alt` (Nano
  Omni) for answers written by Super VL. Neither has a fallback; a failed call is recorded as "échec du juge".
- Rerank scores of the normal and off-topic questions, and an INDICATIVE "not found" threshold (never written to
  config.yaml).
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from assistant.core.config import ROOT, get_settings
from assistant.core.db import connect
from assistant.core.providers import llm

log = logging.getLogger(__name__)

JUDGE_PROMPT_VERSION = "judge-v1"
SCORES = (0.0, 0.5, 1.0)


class Mark(BaseModel):
    score: float
    reason: str = ""


class ChatMarks(BaseModel):
    faithfulness: Mark
    citations: Mark
    relevance: Mark


class PointMark(BaseModel):
    verdict: str = Field(description="supported | partial | wrong")
    reason: str = ""


CHAT_PROMPT = """\
You are a strict examiner. Judge an answer written by a study assistant from the student's course.

QUESTION: {question}
EXPECTED ANSWER (written by the teacher): {expected}

SOURCES GIVEN TO THE ASSISTANT (numbered):
{sources}

ANSWER TO JUDGE (citations [n] refer to the sources above):
{answer}

Score each criterion 0, 0.5 or 1, with a short reason in French:
- "faithfulness": is every statement of the answer in the sources? (1 = all, 0.5 = minor unsupported detail, 0 = \
invented or contradicted fact)
- "citations": does each [n] support the sentence that cites it? (1 = all, 0.5 = some wrong, 0 = mostly wrong or none)
- "relevance": does the answer answer the question, consistently with the expected answer? (1 = yes, 0.5 = partly, \
0 = no)
Return JSON only."""

POINT_PROMPT = """\
You are a strict examiner. A revision sheet states this KEY POINT about a course chapter:

KEY POINT: {point}

COURSE SOURCES OF THE CHAPTER:
{sources}

Is the key point supported by these sources? "verdict": "supported" (fully), "partial" (partly, or a detail is not \
in the sources) or "wrong" (not in the sources or contradicted). "reason": one short sentence in French.
Return JSON only."""


def _cfg() -> dict:
    return get_settings().section("judge")


def judge_role(writer_model: str | None) -> str:
    """The judge is never the writer: Super VL judges Lightning; Nano Omni judges Super VL (and anything else)."""
    s = get_settings()
    return "judge_alt" if writer_model == s.model("judge").id else "judge"


def load_questions(path: str | Path | None = None) -> list[dict]:
    p = Path(path or ROOT / _cfg()["questions"])
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _snap(x: float) -> float:
    return min(SCORES, key=lambda s: abs(s - float(x)))


def _chunk_texts(chunk_ids: list[str]) -> dict[str, str]:
    out = {}
    for cid in chunk_ids:
        r = connect().execute("SELECT json FROM chunks WHERE id=?", (cid,)).fetchone()
        if r:
            out[cid] = json.loads(r["json"])["text"]
    return out


async def _ask(prompt: str, schema: type[BaseModel], role: str) -> BaseModel:
    return await llm.chat_json([{"role": "user", "content": prompt}], schema, role=role,
                               prompt_version=JUDGE_PROMPT_VERSION)


async def judge_chat_question(notebook_id: str, q: dict) -> dict:
    from assistant.core.chat.engine import answer

    t = await answer(notebook_id, f"judge-{q['id']}", q["question"], save=False)
    d = t.debug
    srcs = d.get("retrieval", {}).get("sources", [])
    cited_pages = sorted({c.page for c in t.citations if c.page is not None})
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "answer": t.answer,
           "writer_model": d.get("model"), "role": t.role, "not_found": t.not_found,
           "top_rerank_score": d.get("top_rerank_score"), "not_found_by_threshold": d.get("not_found_by_threshold"),
           "cited_pages": cited_pages, "expected_page": q.get("page")}
    if q["type"] == "hors_sujet":
        row["refusal_ok"] = bool(t.not_found)
        return row
    row["good_page_cited"] = q.get("page") in cited_pages
    texts = _chunk_texts([s["chunk_id"] for s in srcs if s.get("chunk_id")])
    sources = "\n\n".join(f"[{s['n']}] ({s.get('filename')}, p. {s.get('page')})\n{texts.get(s.get('chunk_id'), '')}"
                          for s in srcs)
    role = judge_role(d.get("model"))
    row["judge_role"], row["judge_model"] = role, get_settings().model(role).id
    try:
        m = await _ask(CHAT_PROMPT.format(question=q["question"], expected=q["expected"], sources=sources,
                                          answer=t.answer), ChatMarks, role)
        row["marks"] = {k: {"score": _snap(getattr(m, k).score), "reason": getattr(m, k).reason}
                        for k in ("faithfulness", "citations", "relevance")}
    except Exception as e:  # noqa: BLE001 - a failed judge is recorded, the run goes on
        log.warning("judge failed on %s: %s", q["id"], type(e).__name__)
        row["judge_error"] = f"échec du juge ({type(e).__name__})"
    return row


async def judge_sheet(notebook_id: str) -> dict:
    """Every 🎯 point of the CACHED revision sheet, judged against the course chunks it cites (via the chapter)."""
    from assistant.core.revision import job as revision_job

    sheet = revision_job.latest(notebook_id)
    if sheet is None:
        return {"error": "pas de fiche en cache pour ce notebook", "points": []}
    s = get_settings()
    points = []
    for ch in sheet["chapters"]:
        if ch.get("hidden"):
            continue
        writer = s.model(ch["role"]).id if ch.get("role") else None
        role = judge_role(writer)
        sources = _sheet_sources(ch)
        for pt in ch["essentiel"]:
            row = {"chapter": ch["title"], "point": pt, "writer_model": writer, "judge_role": role,
                   "judge_model": s.model(role).id, "cited": re.findall(r"\[([^\]]+)\]", pt)}
            try:
                m = await _ask(POINT_PROMPT.format(point=pt, sources=sources), PointMark, role)
                v = m.verdict.strip().lower()
                row["verdict"] = v if v in ("supported", "partial", "wrong") else "partial"
                row["reason"] = m.reason
            except Exception as e:  # noqa: BLE001
                row["judge_error"] = f"échec du juge ({type(e).__name__})"
            points.append(row)
    return {"created_at": sheet["created_at"], "points": points}


def _sheet_sources(ch: dict) -> str:
    """The course text of the chapter: its prompt holds the numbered sources (everything before the notes)."""
    prompt = ch.get("prompt", "")
    body = prompt.split("SOURCES:", 1)[1] if "SOURCES:" in prompt else prompt
    body = body.split("ALL THE STUDENT'S NOTES", 1)[0]
    return "\n".join(line for line in body.splitlines()).strip()


def propose_threshold(normal: list[float], off_topic: list[float]) -> dict:
    """INDICATIVE value: the middle of the gap between the lowest normal score and the highest off-topic one."""
    if not normal or not off_topic:
        return {"value": None, "note": "pas assez de scores"}
    lo, hi = min(normal), max(off_topic)
    if hi >= lo:
        return {"value": None, "note": f"pas d'écart : hors sujet {hi} ≥ normale {lo}", "min_normal": lo,
                "max_off_topic": hi}
    return {"value": round((lo + hi) / 2, 2), "min_normal": lo, "max_off_topic": hi,
            "note": f"indicatif (seulement {len(off_topic)} questions hors sujet)"}


async def run(*, questions_path: str | None = None, sheet: bool = True) -> dict:
    cfg = _cfg()
    nb = connect().execute("SELECT id FROM notebooks WHERE name=?", (cfg["notebook"],)).fetchone()
    if nb is None:
        raise ValueError(f"notebook « {cfg['notebook']} » absent")
    rows = [await judge_chat_question(nb["id"], q) for q in load_questions(questions_path)]
    normal = [r["top_rerank_score"] for r in rows if r["type"] != "hors_sujet" and r["top_rerank_score"] is not None]
    off = [r["top_rerank_score"] for r in rows if r["type"] == "hors_sujet" and r["top_rerank_score"] is not None]
    result = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "prompt_version": JUDGE_PROMPT_VERSION, "notebook": cfg["notebook"], "chat": rows,
              "threshold": {"current": get_settings().section("retrieval").get("not_found_threshold"),
                            **propose_threshold(normal, off)},
              "summary": summary(rows)}
    if sheet:
        snb = connect().execute("SELECT id FROM notebooks WHERE name=?", (cfg["sheet_notebook"],)).fetchone()
        result["sheet"] = await judge_sheet(snb["id"]) if snb else {"error": "notebook absent", "points": []}
        pts = result["sheet"]["points"]
        result["summary"]["sheet"] = {v: sum(p.get("verdict") == v for p in pts) for v in ("supported", "partial",
                                                                                           "wrong")}
        result["summary"]["sheet"]["judge_failed"] = sum("judge_error" in p for p in pts)
    return result


def summary(rows: list[dict]) -> dict:
    judged = [r for r in rows if "marks" in r]
    avg = {k: round(sum(r["marks"][k]["score"] for r in judged) / len(judged), 2) if judged else None
           for k in ("faithfulness", "citations", "relevance")}
    normal = [r for r in rows if r["type"] != "hors_sujet"]
    off = [r for r in rows if r["type"] == "hors_sujet"]
    return {"questions": len(rows), "judged": len(judged), "judge_failed": sum("judge_error" in r for r in rows),
            "averages": avg, "good_page_cited": f"{sum(r.get('good_page_cited', False) for r in normal)}/{len(normal)}",
            "refusal_ok": f"{sum(r.get('refusal_ok', False) for r in off)}/{len(off)}"}


def save(result: dict) -> Path:
    out = get_settings().data_dir / _cfg()["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"judge_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def latest_result() -> tuple[Path, dict] | None:
    out = get_settings().data_dir / _cfg()["out_dir"]
    files = sorted(out.glob("judge_*.json")) if out.exists() else []
    if not files:
        return None
    return files[-1], json.loads(files[-1].read_text(encoding="utf-8"))
