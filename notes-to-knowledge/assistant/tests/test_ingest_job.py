"""P1-T20 (decision 009): job ingest_file in models mode. The job runs through worker.run_job like in the real
worker, with the fake vision / OCR of test_scanned, the in-memory Qdrant (conftest) and fake embeddings
(test_store). Live test on cours.pdf: python -m pytest -m live -k ingest_job."""

import asyncio
import io
import json
import threading
import time

import pytest
from PIL import Image, ImageDraw

from assistant.core.chat.retriever import retrieve
from assistant.core.config import ROOT
from assistant.core.db import connect, now
from assistant.core.indexing.store import get_store
from assistant.core.ingestion import jobs, layout, upload
from assistant.core.ingestion.ir_store import load_ir
from assistant.core.notebooks import create_notebook
from assistant.core.runtime.queue import get_queue
from assistant.tests.test_scanned import fakes  # noqa: F401 (fixture: fake vision + OCR, layout off)
from assistant.tests.test_store import fake_embed  # noqa: F401 (fixture)
from assistant.worker import run_job


def _pdf(pages: int = 3) -> bytes:
    imgs = []
    for i in range(pages):
        img = Image.new("RGB", (1000, 1400), "white")
        ImageDraw.Draw(img).rectangle((100, 100 + 40 * i, 900, 600), outline="black", width=4)
        imgs.append(img)
    out = io.BytesIO()
    imgs[0].save(out, "PDF", resolution=200.0, save_all=True, append_images=imgs[1:])
    return out.getvalue()


def _run_next() -> None:
    job = get_queue().claim("test-worker")
    assert job is not None
    asyncio.run(run_job(job))


def _add(name: str, data: bytes) -> str:
    nb = create_notebook("Bio L2")
    res = upload.add_source(nb.id, name, data)
    assert res.status == "queued"
    return res.doc_id


def _doc(doc_id: str):
    return connect().execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()


def _pages(doc_id: str) -> list[tuple[int, str]]:
    return [(r["page_no"], r["status"]) for r in
            connect().execute("SELECT page_no, status FROM pages WHERE doc_id=? ORDER BY page_no", (doc_id,))]


def _job_status(doc_id: str) -> str:
    return get_queue().status(_doc(doc_id)["job_id"]) if _doc(doc_id) else None


@pytest.fixture
def pipeline(fakes, fake_embed, tmp_settings):  # noqa: F811
    tmp_settings.raw["ingest"].update(max_concurrent_pages=1, reindex_every_pages=100, reindex_every_s=10_000)
    return fakes


def test_markdown_file_end_to_end(pipeline, tmp_settings):
    md = "# Biologie végétale\n\n## Chapitre 1\n\nLa chlorophylle capte la lumière.\n".encode("utf-8")
    doc_id = _add("cours.md", md)
    _run_next()
    d = _doc(doc_id)
    assert d["status"] == "indexed" and d["language"] == "fr" and d["ir_path"] == f"ir/{doc_id}.json"
    assert get_store().counts() == {doc_id: 1} and load_ir(doc_id).title == "Biologie végétale"
    assert get_queue().get(d["job_id"]).status == "done"


def test_pdf_end_to_end(pipeline, tmp_settings):
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    d = _doc(doc_id)
    assert d["status"] == "indexed" and d["page_count"] == 3
    assert _pages(doc_id) == [(1, "read"), (2, "read"), (3, "read")]
    report = json.loads(connect().execute("SELECT report_json FROM pages WHERE doc_id=? AND page_no=1",
                                          (doc_id,)).fetchone()[0])
    assert report["page_class"] == "SCANNED" and report["blocks"] == 4 and report["lang_hint"] == "fr"
    ir = load_ir(doc_id)
    assert ir.title == "La photosynthèse" and [r.page for r in ir.page_reports] == [1, 2, 3]
    assert ir.pipeline_version == "pdf_models-1+chunker-1"
    assert get_store().counts()[doc_id] >= 1
    result = get_queue().get(d["job_id"]).result
    assert result["read"] == 3 and result["failed"] == 0 and result["waves"] == 1


def test_resume_reads_only_the_pages_not_done(pipeline, monkeypatch, tmp_settings):
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    calls: list[int] = []
    real = jobs.process_page

    async def counting(prep, **kw):
        calls.append(prep.page)
        return await real(prep, **kw)

    monkeypatch.setattr(jobs, "process_page", counting)
    job_id = _doc(doc_id)["job_id"]
    conn = connect()
    conn.execute("UPDATE jobs SET status='queued', worker_id=NULL WHERE id=?", (job_id,))      # crash + restart
    conn.execute("UPDATE tasks SET status='pending' WHERE job_id=? AND key='read:p2'", (job_id,))
    _run_next()
    assert calls == [2] and _doc(doc_id)["status"] == "indexed"
    assert [r.page for r in load_ir(doc_id).page_reports] == [1, 2, 3]


def test_failed_page_is_a_warning_and_the_document_is_indexed(pipeline, monkeypatch, tmp_settings):
    real = jobs.process_page

    async def failing(prep, **kw):
        if prep.page == 2:
            raise RuntimeError("Super VL et Nano Omni indisponibles")
        return await real(prep, **kw)

    monkeypatch.setattr(jobs, "process_page", failing)
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    assert _doc(doc_id)["status"] == "indexed"
    assert _pages(doc_id) == [(1, "read"), (2, "failed"), (3, "read")]
    ir = load_ir(doc_id)
    assert any(w.startswith("p. 2 : lecture impossible (RuntimeError") for w in ir.warnings)
    assert [r.page for r in ir.page_reports] == [1, 3]


def test_waves_partial_then_indexed(pipeline, monkeypatch, tmp_settings):
    tmp_settings.raw["ingest"]["reindex_every_pages"] = 1
    seen: list[str] = []
    store = get_store()
    real = store.replace_doc

    async def spy(doc_id, chunks, **kw):
        seen.append(_doc(doc_id)["status"])
        return await real(doc_id, chunks, **kw)

    monkeypatch.setattr(store, "replace_doc", spy)
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    # one wave per page read (status extracting, then partial); the final wave reuses the last one (no new page)
    assert seen == ["extracting", "partial", "partial"]
    assert _doc(doc_id)["status"] == "indexed"
    assert get_queue().get(_doc(doc_id)["job_id"]).result["waves"] == 3


def test_final_wave_indexes_when_pages_came_after_the_last_wave(pipeline, monkeypatch, tmp_settings):
    tmp_settings.raw["ingest"]["reindex_every_pages"] = 2                   # waves after page 2 only
    calls: list[int] = []
    store = get_store()
    real = store.replace_doc

    async def spy(doc_id, chunks, **kw):
        calls.append(len(chunks))
        return await real(doc_id, chunks, **kw)

    monkeypatch.setattr(store, "replace_doc", spy)
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    assert len(calls) == 2 and _doc(doc_id)["status"] == "indexed"          # wave (pages 1-2) + final (page 3)


def test_deleting_the_document_during_the_job_stops_it_cleanly(pipeline, monkeypatch, tmp_settings):
    real = jobs.process_page
    deleted = {}

    async def delete_on_page_2(prep, **kw):
        page = await real(prep, **kw)
        if prep.page == 2:
            deleted["job"] = _doc(kw["doc_id"])["job_id"]
            upload.delete_source(kw["doc_id"])
        return page

    tmp_settings.raw["ingest"]["reindex_every_pages"] = 1                   # page 1 is already indexed
    monkeypatch.setattr(jobs, "process_page", delete_on_page_2)
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    assert _doc(doc_id) is None and get_queue().status(deleted["job"]) == "cancelled"
    assert get_store().counts() == {}                                        # no orphan points
    assert connect().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert connect().execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 0


def test_layouts_never_exceed_the_limit(pipeline, monkeypatch, tmp_settings):
    tmp_settings.raw["layout"]["enabled"] = True
    tmp_settings.raw["ingest"].update(max_concurrent_pages=3, max_concurrent_layouts=1)
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    def fake_layout(img, *, osd=False, out_dir=None, fallback_lines=None):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.15)
        with lock:
            state["now"] -= 1
        return layout.Layout(size=img.size, zones=[], timings_ms={})

    monkeypatch.setattr(layout, "analyze_layout", fake_layout)
    doc_id = _add("scan.pdf", _pdf(3))
    _run_next()
    assert _doc(doc_id)["status"] == "indexed" and state["max"] == 1
    waits = [json.loads(r[0])["layout_wait_ms"] for r in
             connect().execute("SELECT report_json FROM pages WHERE doc_id=?", (doc_id,))]
    assert max(waits) >= 100                                                 # pages waited for the slot


def test_text_layer_mode_and_unknown_kind_are_refused(pipeline, tmp_settings):
    tmp_settings.raw["pdf"]["extraction_mode"] = "text_layer"
    doc_id = _add("scan.pdf", _pdf(1))
    _run_next()
    d = _doc(doc_id)
    assert d["status"] == "failed" and "extraction_mode: models" in d["error"]
    assert get_queue().get(d["job_id"]).status == "failed"
    nb = create_notebook("Photos")
    connect().execute("INSERT INTO documents (id, notebook_id, filename, sha256, kind, path, status, created_at, "
                      "updated_at) VALUES ('img1', ?, 'photo.jpg', 'x', 'image', 'files/x.jpg', 'queued', ?, ?)",
                      (nb.id, now(), now()))
    get_queue().enqueue("ingest_file", {"doc_id": "img1"}, notebook_id=nb.id)
    _run_next()
    assert _doc("img1")["status"] == "failed" and "P1-T27" in _doc("img1")["error"]


def test_document_deleted_before_the_job_starts(pipeline, tmp_settings):
    doc_id = _add("cours.md", b"# Titre\n\nTexte.")
    job_id = _doc(doc_id)["job_id"]
    connect().execute("DELETE FROM documents WHERE id=?", (doc_id,))
    _run_next()
    assert get_queue().get(job_id).result == {"skipped": "document supprimé avant le début du job"}


# --- live (python -m pytest -m live -k ingest_job) ---------------------------------------------------------

@pytest.mark.live
@pytest.mark.local_models
def test_live_ingest_cours_pdf(tmp_settings):
    path = ROOT / "data" / "samples" / "cours.pdf"
    if not path.exists():
        pytest.skip(f"{path} not found")
    doc_id = _add("cours.pdf", path.read_bytes())
    _run_next()
    d = _doc(doc_id)
    assert d["status"] == "indexed" and d["page_count"] == 4, d["error"]
    assert _pages(doc_id) == [(i, "read") for i in range(1, 5)]
    res = asyncio.run(retrieve(d["notebook_id"], "Quel est le code secret ?"))
    assert res.reranked and "ZEBRA-42" in res.top[0].chunk.text
