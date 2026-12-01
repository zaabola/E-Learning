"""P1-T02: upload service (no API calls). Each test has its own data directory (conftest)."""

import hashlib

import pytest

from assistant.core.config import get_settings
from assistant.core.db import connect
from assistant.core.ingestion import upload
from assistant.core.notebooks import create_notebook
from assistant.core.runtime.queue import get_queue

COURS = "# Chapitre 2 : la photosynthèse\n\nLes chloroplastes captent l’énergie « lumineuse ».\n".encode("utf-8")
PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"


def _files() -> list[str]:
    d = get_settings().data_dir / "files"
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def _doc(doc_id: str):
    return connect().execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()


def test_accepted_upload_stores_file_row_and_job():
    nb = create_notebook("Biologie — S1")
    res = upload.add_source(nb.id, "cours-photosynthèse.md", COURS)
    assert res.status == "queued" and res.doc_id and res.reason is None

    sha = hashlib.sha256(COURS).hexdigest()
    row = _doc(res.doc_id)
    assert (row["notebook_id"], row["filename"], row["kind"], row["status"]) == \
        (nb.id, "cours-photosynthèse.md", "markdown", "queued")
    assert row["sha256"] == sha and row["path"] == f"files/{sha}.md" and row["size_bytes"] == len(COURS)
    assert (get_settings().data_dir / row["path"]).read_bytes() == COURS

    job = get_queue().get(row["job_id"])
    assert job.type == "ingest_file" and job.status == "queued" and job.params == {"doc_id": res.doc_id}


def test_extension_comes_from_the_content():
    nb = create_notebook("Physique")
    res = upload.add_source(nb.id, "notes.txt", PDF)
    assert _doc(res.doc_id)["kind"] == "pdf"
    assert _files() == [f"{hashlib.sha256(PDF).hexdigest()}.pdf"]


def test_duplicate_in_same_notebook():
    nb = create_notebook("Biologie — S1")
    first = upload.add_source(nb.id, "cours.md", COURS)
    again = upload.add_source(nb.id, "copie du cours.md", COURS)
    assert again.status == "duplicate" and again.doc_id == first.doc_id
    assert connect().execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    assert connect().execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_same_file_in_another_notebook_shares_one_file_on_disk():
    a, b = create_notebook("Biologie — S1"), create_notebook("Révisions d’été")
    ra = upload.add_source(a.id, "cours.md", COURS)
    rb = upload.add_source(b.id, "cours.md", COURS)
    assert ra.status == rb.status == "queued" and ra.doc_id != rb.doc_id
    assert _doc(ra.doc_id)["path"] == _doc(rb.doc_id)["path"]
    assert len(_files()) == 1


def test_rejected_upload_has_a_message_and_stores_nothing():
    nb = create_notebook("Biologie — S1")
    res = upload.add_source(nb.id, "cours.md", bytes(range(256)) * 8)
    assert res.status == "rejected" and res.doc_id is None and "non reconnu" in res.reason
    res = upload.add_source(nb.id, "vide.txt", b"")
    assert res.status == "rejected" and res.reason == "Le fichier est vide."
    assert _files() == [] and connect().execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_unknown_notebook_is_an_error():
    with pytest.raises(ValueError):
        upload.add_source("nope", "cours.md", COURS)


def test_delete_keeps_shared_file_then_removes_it():
    a, b = create_notebook("Biologie — S1"), create_notebook("Révisions d’été")
    ra = upload.add_source(a.id, "cours.md", COURS)
    rb = upload.add_source(b.id, "cours.md", COURS)
    job_a = _doc(ra.doc_id)["job_id"]

    # IR, previews, pages and chunks that later tasks will create.
    data_dir = get_settings().data_dir
    (data_dir / "ir").mkdir(parents=True)
    (data_dir / "ir" / f"{ra.doc_id}.json").write_text("{}", encoding="utf-8")
    (data_dir / "pages" / ra.doc_id).mkdir(parents=True)
    (data_dir / "pages" / ra.doc_id / "p1.png").write_bytes(b"png")
    connect().execute("INSERT INTO pages (doc_id, page_no, status) VALUES (?, 1, 'pending')", (ra.doc_id,))
    connect().execute("INSERT INTO chunks (id, doc_id, notebook_id, ord, json) VALUES ('c1', ?, ?, 0, '{}')",
                      (ra.doc_id, a.id))

    upload.delete_source(ra.doc_id)
    assert _doc(ra.doc_id) is None
    assert connect().execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 0
    assert connect().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert not (data_dir / "ir" / f"{ra.doc_id}.json").exists()
    assert not (data_dir / "pages" / ra.doc_id).exists()
    assert get_queue().status(job_a) == "cancelled"
    assert len(_files()) == 1                                   # still used by notebook b

    upload.delete_source(rb.doc_id)
    assert _files() == []                                       # last reference gone
    upload.delete_source(rb.doc_id)                             # unknown doc_id: no-op


def test_index_failure_stops_the_delete(monkeypatch):
    nb = create_notebook("Biologie — S1")
    res = upload.add_source(nb.id, "cours.md", COURS)

    def boom(doc_id: str) -> None:
        raise RuntimeError("Qdrant down")

    monkeypatch.setattr(upload, "_delete_from_index", boom)
    with pytest.raises(RuntimeError):
        upload.delete_source(res.doc_id)
    assert _doc(res.doc_id) is not None and len(_files()) == 1  # nothing deleted, can be retried
