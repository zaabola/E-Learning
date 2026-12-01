"""Job `resume` (Phase 5 light, version 1, decision 010): plan, then one task per chapter (resumes after a crash),
then the course is assembled. The result (chapters + Markdown + stats) is stored in jobs.result_json: no new table
(the migration 006 stays for the full Phase 5)."""

import json
import logging
from datetime import datetime, timezone

from assistant.core.db import connect

from assistant.core.resume import prompts as P
from assistant.core.resume.plan import Plan, build_plan, content_hash, course_language, documents, main_document
from assistant.core.resume.writer import ChapterResult, write_chapter
from assistant.core.runtime.jobs import JobContext, handler
from assistant.core.runtime.queue import Job, get_queue

log = logging.getLogger(__name__)

JOB_TYPE = "resume"


def course_markdown(plan: Plan, chapters: list[ChapterResult], *, notebook_name: str = "") -> str:
    lang = plan.language
    sources = ", ".join(f"{d['filename']} ({'cours' if d['role'] == 'main' else 'notes'})" for d in plan.documents)
    out = [f"# Cours — {notebook_name}".rstrip(" —"), "",
           f"_Généré le {datetime.now():%d/%m/%Y à %H:%M} à partir de : {sources}._", ""]
    for ch in chapters:
        out += [f"## {ch.title}", ""]
        if ch.body:
            out += [ch.body, ""]
        for box in ch.important:
            quoted = "\n> ".join(box["text"].splitlines())
            out += [f"> 📌 **{P.IMPORTANT_TITLE.get(lang, P.IMPORTANT_TITLE['fr'])}** — {quoted} {box['citation']}", ""]
        for f in ch.figures:
            out += [f"![{P.FIGURE_TITLE.get(lang, 'Schéma')} p. {f['page']}]({f['image_path']})", "",
                    f"*{P.FIGURE_TITLE.get(lang, 'Schéma')}* — {f['citation']}", "", f["description"], ""]
        if ch.notes:
            title = P.NOTES_TITLE.get(lang, P.NOTES_TITLE["fr"])
            out += [f"> {P.NOTES_MARKER} **{title}** :", ">"] + [f"> {line}" for line in ch.notes.splitlines()] + [""]
    return "\n".join(out).rstrip() + "\n"


def markdown_with_images(md: str) -> str:
    """The course Markdown with every local image ![…](path) as a data: URL, so the downloaded .md is
    self-contained (the stored Markdown keeps the paths)."""
    import base64
    import mimetypes
    import re
    from pathlib import Path

    def sub(m: re.Match) -> str:
        path = Path(m.group(2))
        if not path.is_file():
            return m.group(0)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"![{m.group(1)}](data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')})"

    return re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", sub, md)


def totals(chapters: list[ChapterResult]) -> dict:
    parts = sum(c.stats.get("parts", 0) for c in chapters)
    uncited = sum(c.stats.get("uncited", 0) for c in chapters)
    return {
        "chapters": len(chapters), "fact_sentences": parts, "uncited": uncited,
        "cited_ratio": round(1 - uncited / parts, 3) if parts else None,
        "cited_by_model": sum(c.stats.get("cited_by_model", 0) for c in chapters),
        "added_by_code": sum(c.stats.get("added_by_code", 0) for c in chapters),
        "fixed": sum(len(c.citations_fixed) for c in chapters),
        "unsupported": sum(len(c.citations_unsupported) for c in chapters),
        "invalid": sum(len(c.invalid_citations) for c in chapters),
        "important_boxes": sum(len(c.important) for c in chapters),
        "figures": sum(len(c.figures) for c in chapters),
        "notes_fallback": sum(c.notes_fallback for c in chapters),
    }


async def generate(notebook_id: str, *, language: str | None = "auto", main_doc_id: str | None = None,
                   doc_ids: list[str] | None = None, refresh: bool = False, ctx: JobContext | None = None) -> dict:
    """The whole course. With a JobContext: one task per chapter (progress, resume after a crash)."""
    job_id = ctx.job.id if ctx else None
    plan = await build_plan(notebook_id, language=language, main_doc_id=main_doc_id, doc_ids=doc_ids, job_id=job_id)
    # 2026-12-01: objective / plan / synthesis / quiz chapters are left out (revision.skip_chapter_keywords),
    # unless notes are attached to them
    from assistant.core.revision.sheet import skipped_chapter

    skipped = [c.title for c in plan.chapters if c.chunks and not c.notes and skipped_chapter(c.title)]
    plan.chapters = [c for c in plan.chapters if c.title not in skipped]
    by_key = {c.key: c for c in plan.chapters}

    async def one(key: str) -> dict:
        ch = by_key[key.split(":", 1)[1]]
        return (await write_chapter(ch, plan.language, refresh=refresh, job_id=job_id)).model_dump(mode="json")

    keys = [f"chapter:{c.key}" for c in plan.chapters]
    if ctx is not None:
        results = await ctx.run_tasks([(k, "resume_chapter") for k in keys], one, stage="chapter")
        failed = dict(ctx.failed)
    else:
        results, failed = {}, {}
        for k in keys:
            try:
                results[k] = await one(k)
            except Exception as e:  # noqa: BLE001 - a failed chapter is reported, the others are kept
                failed[k] = f"{type(e).__name__}: {e}"
    chapters = [ChapterResult.model_validate(results[k]) for k in keys if k in results]
    if not chapters:
        raise RuntimeError(f"aucun chapitre n'a pu être écrit : {failed}")
    row = connect().execute("SELECT name FROM notebooks WHERE id=?", (notebook_id,)).fetchone()
    return {
        "notebook_id": notebook_id, "language": plan.language, "main_doc_id": plan.main_doc_id,
        "doc_ids": doc_ids, "content_hash": plan.content_hash, "refresh": refresh,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": plan.documents,
        "notes_attachment": [{"chapter": c.title, "passages": [p.model_dump(exclude={"text"}) | {"text": p.text[:120]}
                                                              for p in c.notes]}
                             for c in plan.chapters if c.notes],
        "chapters": [c.model_dump(mode="json") for c in chapters],
        "failed_chapters": failed,
        "skipped_chapters": skipped,
        "totals": totals(chapters),
        "markdown": course_markdown(plan, chapters, notebook_name=row["name"] if row else ""),
    }


@handler(JOB_TYPE)
async def resume_job(job: Job, ctx: JobContext) -> dict:
    p = job.params
    return await generate(p["notebook_id"], language=p.get("language", "auto"), main_doc_id=p.get("main_doc_id"),
                          doc_ids=p.get("doc_ids"), refresh=bool(p.get("refresh")), ctx=ctx)


# --- used by the dev UI ------------------------------------------------------------------------------------

def start(notebook_id: str, *, language: str = "auto", main_doc_id: str | None = None,
          doc_ids: list[str] | None = None, refresh: bool = False) -> str:
    return get_queue().enqueue(JOB_TYPE, {"notebook_id": notebook_id, "language": language,
                                          "main_doc_id": main_doc_id, "doc_ids": doc_ids, "refresh": refresh},
                               notebook_id=notebook_id)


def jobs_of(notebook_id: str, limit: int = 20) -> list[dict]:
    rows = connect().execute(
        "SELECT id, status, params_json, result_json, error, created_at, finished_at FROM jobs"
        " WHERE type=? AND notebook_id=? ORDER BY created_at DESC LIMIT ?", (JOB_TYPE, notebook_id, limit)).fetchall()
    return [dict(r) | {"params": json.loads(r["params_json"]),
                       "result": json.loads(r["result_json"]) if r["result_json"] else None} for r in rows]


def jobs_of_id(job_id: str) -> dict | None:
    row = connect().execute("SELECT id, status, error FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def active_job(notebook_id: str) -> str | None:
    """A queued or running course job of the notebook (started from another tab or before a reload)."""
    return next((j["id"] for j in jobs_of(notebook_id) if j["status"] in ("queued", "running")), None)


def latest(notebook_id: str) -> dict | None:
    """The last finished course of the notebook (job result), or None."""
    return next((j["result"] for j in jobs_of(notebook_id) if j["status"] == "done" and j["result"]), None)


def current_hash(notebook_id: str, language: str = "auto", main_doc_id: str | None = None,
                 doc_ids: list[str] | None = None) -> str | None:
    docs = documents(notebook_id, doc_ids)
    if not docs:
        return None
    main = main_document(docs, main_doc_id)
    return content_hash(notebook_id, course_language(main, language), doc_ids, main["id"])
