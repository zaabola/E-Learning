"""Job `revision` (decision 011): plan (the course's), then one task per chapter of the main course. The result
(chapters + Markdown) goes in jobs.result_json. The structured course and its job `resume` are not touched."""

import json
from datetime import datetime, timezone

from assistant.core.db import connect
from assistant.core.resume.plan import build_plan
from assistant.core.revision.sheet import (ChapterSheet, classify, dedupe_checks, sheet_markdown, skipped_chapter,
                                           write_sheet)
from assistant.core.runtime.jobs import JobContext, handler
from assistant.core.runtime.queue import Job, get_queue

JOB_TYPE = "revision"


async def generate(notebook_id: str, *, language: str | None = "auto", refresh: bool = False,
                   ctx: JobContext | None = None) -> dict:
    job_id = ctx.job.id if ctx else None
    plan = await build_plan(notebook_id, language=language, job_id=job_id)
    # chapters of the main course ("notes" left out); objectives, plan, synthesis, quiz… skipped unless notes
    chapters = [c for c in plan.chapters if c.chunks and (c.notes or not skipped_chapter(c.title))]
    skipped = [c.title for c in plan.chapters if c.chunks and c not in chapters]
    by_key = {c.key: c for c in chapters}
    # ✅ / ❌ are judged against ALL the notes (every passage of the notes documents), not only the chapter's
    all_notes = "\n".join(f"- {p.text}" for c in plan.chapters for p in c.notes)

    async def one(key: str) -> dict:
        return (await write_sheet(by_key[key.split(":", 1)[1]], plan.language, refresh=refresh,
                                  job_id=job_id, all_notes=all_notes)).model_dump(mode="json")

    keys = [f"chapter:{c.key}" for c in chapters]
    if ctx is not None:
        results = await ctx.run_tasks([(k, "revision_chapter") for k in keys], one, stage="chapter")
        failed = dict(ctx.failed)
    else:
        results, failed = {}, {}
        for k in keys:
            try:
                results[k] = await one(k)
            except Exception as e:  # noqa: BLE001 - a failed chapter is reported, the others are kept
                failed[k] = f"{type(e).__name__}: {e}"
    sheets = [ChapterSheet.model_validate(results[k]) for k in keys if k in results]
    classify(sheets, all_notes, "\n".join(ch.text for c in plan.chapters for ch in c.chunks))   # before the dedupe
    dedupe_checks(sheets)                              # a misread word appears once, in its first chapter
    if not sheets:
        raise RuntimeError(f"aucun chapitre n'a pu être écrit : {failed}")
    row = connect().execute("SELECT name FROM notebooks WHERE id=?", (notebook_id,)).fetchone()
    return {"notebook_id": notebook_id, "language": plan.language, "content_hash": plan.content_hash,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chapters": [s.model_dump(mode="json") for s in sheets], "failed_chapters": failed,
            "skipped_chapters": skipped,
            "totals": {"chapters": sum(not s.hidden for s in sheets), "hidden": sum(s.hidden for s in sheets),
                       "dropped_points": sum(len(s.essentiel_dropped) for s in sheets), "with_notes": sum(s.has_notes for s in sheets),
                       "vision_calls": sum(s.role == "vision" for s in sheets),
                       "noted": sum(len(s.noted) for s in sheets), "partly_noted": sum(len(s.partly_noted) for s in sheets),
                       "not_noted": sum(len(s.not_noted) for s in sheets),
                       "added": sum(len(s.added) for s in sheets), "to_check": sum(len(s.to_check) for s in sheets),
                       "unsupported": sum(len(s.citations_unsupported) for s in sheets)},
            "markdown": sheet_markdown(row["name"] if row else "", sheets)}


@handler(JOB_TYPE)
async def revision_job(job: Job, ctx: JobContext) -> dict:
    p = job.params
    return await generate(p["notebook_id"], language=p.get("language", "auto"), refresh=bool(p.get("refresh")),
                          ctx=ctx)


def start(notebook_id: str, *, refresh: bool = False, language: str = "auto") -> str:
    return get_queue().enqueue(JOB_TYPE, {"notebook_id": notebook_id, "refresh": refresh, "language": language},
                               notebook_id=notebook_id)


def jobs_of(notebook_id: str, limit: int = 10) -> list[dict]:
    rows = connect().execute(
        "SELECT id, status, result_json, error, created_at FROM jobs WHERE type=? AND notebook_id=?"
        " ORDER BY created_at DESC LIMIT ?", (JOB_TYPE, notebook_id, limit)).fetchall()
    return [dict(r) | {"result": json.loads(r["result_json"]) if r["result_json"] else None} for r in rows]


def latest(notebook_id: str) -> dict | None:
    return next((j["result"] for j in jobs_of(notebook_id) if j["status"] == "done" and j["result"]), None)


def active_job(notebook_id: str) -> str | None:
    return next((j["id"] for j in jobs_of(notebook_id) if j["status"] in ("queued", "running")), None)
