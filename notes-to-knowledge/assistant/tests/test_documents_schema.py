"""P1-T01: migration 002_documents.sql (no API calls)."""

import sqlite3
import uuid

import pytest

from assistant.core import db
from assistant.core.notebooks import create_notebook

TABLES = {"documents", "pages", "chunks", "chat_messages"}


def _schema() -> list[tuple[str, str]]:
    return [tuple(r) for r in db.connect().execute(
        "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'index') ORDER BY type, name")]


def _versions() -> list[int]:
    return [r[0] for r in db.connect().execute("SELECT version FROM schema_version ORDER BY version")]


def _add_document(notebook_id: str, sha256: str, filename: str = "cours-photosynthèse.pdf") -> str:
    doc_id = uuid.uuid4().hex
    db.connect().execute(
        "INSERT INTO documents (id, notebook_id, filename, sha256, kind, path, status, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, 'pdf', ?, 'queued', ?, ?)",
        (doc_id, notebook_id, filename, sha256, f"data/files/{sha256}.pdf", db.now(), db.now()),
    )
    return doc_id


def test_migration_002_creates_the_four_tables():
    assert 2 in _versions()
    names = {name for kind, name in _schema() if kind == "table"}
    assert TABLES <= names
    indexes = {name for kind, name in _schema() if kind == "index"}
    assert {"idx_chunks_doc", "idx_chat_session"} <= indexes


def test_init_db_twice_changes_nothing():
    before = (_versions(), _schema())
    db.init_db()
    db.init_db()
    assert (_versions(), _schema()) == before


def test_same_file_cannot_be_added_twice_to_a_notebook():
    nb = create_notebook("Biologie — S1")
    _add_document(nb.id, "abc123")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        _add_document(nb.id, "abc123", filename="copie « même fichier ».pdf")
    # The same file in another notebook is allowed.
    other = create_notebook("Révisions d’été")
    _add_document(other.id, "abc123")


def test_deleting_a_document_deletes_its_pages_and_chunks():
    conn = db.connect()
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    nb = create_notebook("Biologie — S1")
    doc_id = _add_document(nb.id, "def456")
    keep_id = _add_document(nb.id, "ghi789")
    for d in (doc_id, keep_id):
        for n in (1, 2):
            conn.execute("INSERT INTO pages (doc_id, page_no, status) VALUES (?, ?, 'pending')", (d, n))
            conn.execute("INSERT INTO chunks (id, doc_id, notebook_id, ord, json) VALUES (?, ?, ?, ?, ?)",
                         (uuid.uuid4().hex, d, nb.id, n, '{"text": "La chlorophylle capte la lumière."}'))

    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def count(table: str, d: str) -> int:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE doc_id = ?", (d,)).fetchone()[0]

    assert count("pages", doc_id) == 0 and count("chunks", doc_id) == 0
    assert count("pages", keep_id) == 2 and count("chunks", keep_id) == 2   # other documents untouched
