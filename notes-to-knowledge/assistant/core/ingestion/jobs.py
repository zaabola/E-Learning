"""Job `ingest_file` (P1-T20, rewritten for the models mode: decision 009).

- **Text / Markdown**: extract_text_file → chunk → replace_doc → IR saved → `indexed`.
- **PDF** (pdf.extraction_mode: models only), one task per page so a restart never re-reads a finished page:
  1. `prep:p{n}` (CPU process pool): render the page (prepare_scanned_page);
  2. `read:p{n}`: read the page (process_page: local layout, Super VL, OCR v2, figures). At most
     `ingest.max_concurrent_pages` pages at once in a job, and at most `ingest.max_concurrent_layouts` local
     layouts (Tesseract + SigLIP 2) at once in the whole worker process. `pages.status` → `read` | `failed`;
  3. index waves: every `ingest.reindex_every_pages` pages read (or `ingest.reindex_every_s` seconds), the pages
     read so far are merged (P1-T17), chunked (P1-T18) and written with replace_doc (P1-T19) → `partial`; the final
     wave saves the IR and the page reports → `indexed`.
- A failed page is a warning: the document still ends `indexed`. A failed non-final wave (Qdrant down…) is a
  warning too; the final wave failing makes the job (and the document) `failed`, and "Retry" re-reads nothing.
- Deleting the document (upload.delete_source cancels the job) stops it cleanly: pages not started are skipped,
  pages already running finish but nothing more is indexed, and any point written by a wave that raced with the
  deletion is deleted again.
All CPU work runs in the process pool or in threads, so the worker's event loop (and its heartbeat) never blocks.
"""

import asyncio
import json
import logging
import time
from functools import partial
from pathlib import Path

from assistant.core.config import get_settings
from assistant.core.db import connect, now
from assistant.core.indexing.chunker import chunk_document
from assistant.core.indexing.store import get_store
from assistant.core.ingestion.ir_store import save_ir
from assistant.core.ingestion.pdf.analyze import extraction_mode, page_count
from assistant.core.ingestion.pdf.classify import MODELS_REASON
from assistant.core.ingestion.pdf.merge import MergeResult, merge_document
from assistant.core.ingestion.pdf.scanned import PreparedPage, ScannedPage, prepare_scanned_page, process_page
from assistant.core.ingestion.pdf.text_layer import TextParams
from assistant.core.ingestion.text import extract_text_file
from assistant.core.models import DocumentIR, PageReport
from assistant.core.notebooks import get_notebook
from assistant.core.runtime import metrics
from assistant.core.runtime import queue as q
from assistant.core.runtime.cpu_pool import get_pool
from assistant.core.runtime.jobs import JobCancelled, JobContext, handler
from assistant.core.runtime.queue import Job, get_queue

log = logging.getLogger(__name__)


class IngestError(RuntimeError):
    """The document cannot be ingested (unsupported kind or mode, too many pages)."""


def _cfg() -> dict:
    return get_settings().section("ingest")


# --- process-wide layout slots ---------------------------------------------------------------------------

_slot: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore, int] | None = None


def layout_slot() -> asyncio.Semaphore:
    """One semaphore per worker process (and event loop) bounding the local layouts running at once."""
    global _slot
    loop = asyncio.get_running_loop()
    size = max(1, int(_cfg()["max_concurrent_layouts"]))
    if _slot is None or _slot[0] is not loop or _slot[2] != size:
        _slot = (loop, asyncio.Semaphore(size), size)
    return _slot[1]


# --- database helpers ------------------------------------------------------------------------------------

def _doc(doc_id: str):
    return connect().execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()


def _set_doc(doc_id: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    connect().execute(f"UPDATE documents SET {cols}, updated_at=? WHERE id=?", (*fields.values(), now(), doc_id))


def _ensure_pages(doc_id: str, n: int, preview_dir: Path) -> None:
    connect().executemany(
        "INSERT OR IGNORE INTO pages (doc_id, page_no, page_class, status, preview_path) VALUES (?, ?, 'SCANNED', "
        "'pending', ?)", [(doc_id, i, str(preview_dir / f"p{i}.png")) for i in range(1, n + 1)])


def _set_page(doc_id: str, page_no: int, status: str, report: dict | None) -> None:
    connect().execute("UPDATE pages SET status=?, report_json=? WHERE doc_id=? AND page_no=?",
                      (status, json.dumps(report, ensure_ascii=False) if report else None, doc_id, page_no))


def page_report(page: ScannedPage) -> tuple[PageReport, dict]:
    """(PageReport for the IR, extra details for pages.report_json / the dev UI)."""
    report = PageReport(page=page.page, page_class="SCANNED", reason=MODELS_REASON,
                        extractors=sorted({b.extractor for b in page.blocks}), duration_ms=page.duration_ms,
                        warnings=list(page.warnings))
    v = page.vision
    extra = {**report.model_dump(), "blocks": len(page.blocks), "lang_hint": page.lang_hint,
             "vision_model": v.model if v else None, "vision_cached": v.cached if v else None,
             "attempts": v.attempts if v else [], "layout_ms": page.layout_ms, "layout_wait_ms": page.layout_wait_ms,
             "zones": [z["kind"] for z in page.layout_zones],
             "ocr_confidence": page.ocr.mean_confidence if page.ocr else None}
    return report, extra


def page_failed(page: ScannedPage) -> bool:
    """A page with no block and at least one warning was not read (an empty page has no warning)."""
    return not page.blocks and bool(page.warnings)


# --- cancellation --------------------------------------------------------------------------------------

def _check(ctx: JobContext, doc_id: str) -> None:
    """Stop cleanly when the job was cancelled or the document deleted (delete_source cancels the job)."""
    if _doc(doc_id) is None or ctx.cancelled():
        get_queue().cancel(ctx.job.id)
        raise JobCancelled()


async def _index(ctx: JobContext, doc_id: str, ir: DocumentIR, notebook_name: str) -> int:
    """Chunk + replace_doc. If the document was deleted meanwhile, its points are deleted again (no orphans)."""
    _check(ctx, doc_id)
    chunks = chunk_document(ir, notebook_name)
    store = get_store()
    await store.replace_doc(doc_id, chunks, job_id=ctx.job.id)
    if _doc(doc_id) is None:
        await asyncio.to_thread(store.delete_doc, doc_id)
        get_queue().cancel(ctx.job.id)
        raise JobCancelled()
    return len(chunks)


# --- index waves ---------------------------------------------------------------------------------------

class _Waves:
    def __init__(self, ctx: JobContext, row, notebook_name: str):
        cfg = _cfg()
        self.ctx, self.row, self.notebook_name = ctx, row, notebook_name
        self.every_pages, self.every_s = int(cfg["reindex_every_pages"]), float(cfg["reindex_every_s"])
        self.pages: dict[int, ScannedPage] = {}
        self.since = 0
        self.last = time.monotonic()
        self.lock = asyncio.Lock()
        self.count = 0
        self.chunks = 0
        self.warnings: list[str] = []
        self.indexed: set[int] = set()               # pages in the last wave
        self.result: tuple[MergeResult, DocumentIR] | None = None

    def ir(self, merged: MergeResult) -> DocumentIR:
        v = get_settings().section("pipeline_versions")
        return DocumentIR(doc_id=self.row["id"], notebook_id=self.row["notebook_id"], filename=self.row["filename"],
                          kind="pdf", language=merged.language, title=merged.title, blocks=merged.blocks,
                          pipeline_version=f"pdf_models-{v.get('pdf_models', '1')}+chunker-{v.get('chunker', '1')}")

    async def add(self, page: ScannedPage) -> None:
        self.pages[page.page] = page
        self.since += 1
        due = self.since >= self.every_pages or time.monotonic() - self.last >= self.every_s
        if due and not self.lock.locked():           # a wave already running will be followed by the next one
            try:
                await self.run(final=False)
            except JobCancelled:
                raise
            except Exception as e:  # noqa: BLE001 - a non-final wave never stops the reading
                log.warning("index wave failed for %s: %s", self.row["id"][:8], e)
                self.warnings.append(f"vague d'indexation en échec ({type(e).__name__}) : reprise à la suivante")

    async def run(self, *, final: bool) -> tuple[MergeResult, DocumentIR]:
        async with self.lock:
            doc_id = self.row["id"]
            _check(self.ctx, doc_id)
            if final and self.result is not None and self.indexed == set(self.pages):
                return self.result                   # no page since the last wave: it is already the final index
            self.since, self.last = 0, time.monotonic()
            self.indexed = set(self.pages)
            blocks = [b for n in sorted(self.pages) for b in self.pages[n].blocks]
            merged = await asyncio.to_thread(merge_document, blocks, doc_id=doc_id, job_id=self.ctx.job.id)
            ir = self.ir(merged)
            self.chunks = await _index(self.ctx, doc_id, ir, self.notebook_name)
            self.count += 1
            if not final:
                _set_doc(doc_id, status="partial")
            log.info("document %s: wave %d (%d pages, %d chunks)", doc_id[:8], self.count, len(self.pages),
                     self.chunks)
            self.result = (merged, ir)
            return merged, ir


# --- the handler ---------------------------------------------------------------------------------------

@handler("ingest_file")
async def ingest_file(job: Job, ctx: JobContext) -> dict:
    doc_id = job.params["doc_id"]
    row = _doc(doc_id)
    if row is None:
        return {"skipped": "document supprimé avant le début du job"}
    t0 = time.perf_counter()
    try:
        _set_doc(doc_id, status="extracting", error=None)
        nb = get_notebook(row["notebook_id"])
        name = nb.name if nb else ""
        if row["kind"] in ("text", "markdown"):
            summary = await _ingest_text(ctx, row, name)
        elif row["kind"] == "pdf":
            summary = await _ingest_pdf(ctx, row, name)
        else:
            raise IngestError(f"le type « {row['kind']} » n'est pas encore pris en charge par le job (P1-T27)")
    except JobCancelled:
        raise
    except Exception as e:
        if _doc(doc_id) is not None:
            _set_doc(doc_id, status="failed", error=f"{type(e).__name__}: {str(e)[:500]}")
        raise
    summary["duration_ms"] = int((time.perf_counter() - t0) * 1000)
    metrics.record("ingest.document", duration_ms=summary["duration_ms"], job_id=job.id)
    return summary


async def _ingest_text(ctx: JobContext, row, notebook_name: str) -> dict:
    doc_id = row["id"]
    data = (get_settings().data_dir / row["path"]).read_bytes()
    ir = await asyncio.to_thread(extract_text_file, doc_id, row["notebook_id"], row["filename"], data, row["kind"])
    ir.pipeline_version = f"text-{get_settings().section('pipeline_versions').get('text', '1')}"
    chunks = await _index(ctx, doc_id, ir, notebook_name)
    save_ir(ir)
    _set_doc(doc_id, status="indexed", language=ir.language, ir_path=f"ir/{doc_id}.json")
    return {"kind": row["kind"], "blocks": len(ir.blocks), "chunks": chunks}


async def _ingest_pdf(ctx: JobContext, row, notebook_name: str) -> dict:
    s = get_settings()
    cfg = _cfg()
    doc_id = row["id"]
    if extraction_mode() != "models":
        raise IngestError("le job ne prend en charge que pdf.extraction_mode: models (décision 009)")
    path = s.data_dir / row["path"]
    n = await asyncio.to_thread(page_count, path)
    if n > int(cfg["max_pages"]):
        raise IngestError(f"{n} pages : plus que ingest.max_pages ({cfg['max_pages']})")
    out_dir = s.data_dir / "pages" / doc_id
    _ensure_pages(doc_id, n, out_dir)
    _set_doc(doc_id, page_count=n)
    loop = asyncio.get_running_loop()

    # 1. prep (process pool)
    prep_fn = partial(prepare_scanned_page, dpi=int(s.section("pdf")["render_dpi_ocr"]),
                      params=TextParams.from_config(), doc_id=doc_id)

    async def prep(key: str) -> dict:
        page_no = int(key.split(":p")[1])
        prepared = await loop.run_in_executor(get_pool(), prep_fn, str(path), page_no, "SCANNED", [], str(out_dir))
        return prepared.model_dump(mode="json")

    preps = await ctx.run_tasks([(f"prep:p{i}", "pdf_prep") for i in range(1, n + 1)], prep, stage="prep")

    # 2. read (one task per page) + 3. index waves
    waves = _Waves(ctx, row, notebook_name)
    read_keys = [f"read:p{i}" for i in range(1, n + 1)]
    for key, done in q.task_results(ctx.job.id, read_keys).items():          # resume: pages read before a restart
        if done:
            page = ScannedPage.model_validate(done)
            waves.pages[page.page] = page
    pages_sem = asyncio.Semaphore(max(1, int(cfg["max_concurrent_pages"])))
    slot = layout_slot()
    layout_on = bool(s.section("layout").get("enabled", False))

    async def read(key: str) -> dict:
        page_no = int(key.split(":p")[1])
        async with pages_sem:
            _check(ctx, doc_id)
            done = preps.get(f"prep:p{page_no}")
            prepared = (PreparedPage.model_validate(done) if done else
                        PreparedPage(page=page_no, page_class="SCANNED", error="préparation de la page impossible"))
            try:
                page = await process_page(prepared, doc_id=doc_id, lang="unknown", use_layout=layout_on,
                                          use_clip=layout_on, job_id=ctx.job.id, layout_slot=slot)
            except Exception as e:
                _set_page(doc_id, page_no, "failed", {"page": page_no, "warnings": [f"{type(e).__name__}: {e}"]})
                raise
        _, extra = page_report(page)
        _set_page(doc_id, page_no, "failed" if page_failed(page) else "read", extra)
        await waves.add(page)
        return page.model_dump(mode="json")

    results = await ctx.run_tasks([(k, "pdf_read") for k in read_keys], read, stage="read")
    for key, done in results.items():
        if done:
            page = ScannedPage.model_validate(done)
            waves.pages[page.page] = page
    failed_tasks = {k: v for k, v in ctx.failed.items() if k.startswith("read:")}

    # final wave
    merged, ir = await waves.run(final=True)
    warnings = [w for p in sorted(waves.pages) for w in waves.pages[p].warnings]
    warnings += [f"p. {k.split(':p')[1]} : lecture impossible ({err[:160]})" for k, err in sorted(failed_tasks.items())]
    warnings += waves.warnings
    ir.page_reports = [page_report(waves.pages[p])[0] for p in sorted(waves.pages)]
    ir.warnings = warnings
    save_ir(ir)
    _check(ctx, doc_id)
    _set_doc(doc_id, status="indexed", language=ir.language, page_count=n, ir_path=f"ir/{doc_id}.json")
    read_ok = sum(not page_failed(p) for p in waves.pages.values())
    return {"kind": "pdf", "pages": n, "read": read_ok, "failed": n - read_ok, "chunks": waves.chunks,
            "waves": waves.count, "warnings": len(warnings), "title": merged.title}
