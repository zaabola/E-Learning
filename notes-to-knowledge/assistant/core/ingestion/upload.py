"""Upload and delete sources (P1-T02).

Files are content-addressed: `data/files/<sha256>.<ext>` is written once and shared by every document
(in any notebook) with the same content. `documents.path` is stored relative to the data directory.
"""

import hashlib
import logging
import os
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.db import connect, now
from assistant.core.ingestion import router
from assistant.core.notebooks import get_notebook
from assistant.core.runtime.queue import get_queue

log = logging.getLogger(__name__)

# Extension of the stored file, from the detected kind (not from the uploaded filename).
EXTENSIONS: dict[str, str] = {"pdf": ".pdf", "text": ".txt", "markdown": ".md"}
MIMES: dict[str, str] = {"pdf": "application/pdf", "text": "text/plain", "markdown": "text/markdown"}


class UploadResult(BaseModel):
    doc_id: str | None
    status: Literal["queued", "duplicate", "rejected"]
    reason: str | None = None


def _data_dir() -> Path:
    return get_settings().data_dir


def _existing_doc(notebook_id: str, sha256: str) -> str | None:
    row = connect().execute(
        "SELECT id FROM documents WHERE notebook_id=? AND sha256=?", (notebook_id, sha256)).fetchone()
    return row["id"] if row else None


def _store_file(rel_path: str, data: bytes) -> None:
    """Write the file once (atomic: temp file, then os.replace). Existing content is reused."""
    target = _data_dir() / rel_path
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def _remove_file_if_unused(rel_path: str) -> None:
    used = connect().execute("SELECT 1 FROM documents WHERE path=? LIMIT 1", (rel_path,)).fetchone()
    if not used:
        (_data_dir() / rel_path).unlink(missing_ok=True)


def add_source(notebook_id: str, filename: str, data: bytes) -> UploadResult:
    """1) router.route → reject if unsupported / too big
       2) sha256 → if (notebook_id, sha256) exists → 'duplicate'
       3) save to data/files/<sha256><ext> (content-addressed; shared across notebooks)
       4) insert documents row (status='queued')
       5) enqueue job 'ingest_file' {doc_id} → store job_id on the document
       Steps 4-5 run in one transaction."""
    if get_notebook(notebook_id) is None:
        raise ValueError(f"Unknown notebook: {notebook_id}")

    routed = router.route(filename, data)
    if not routed.accepted:
        return UploadResult(doc_id=None, status="rejected", reason=routed.reason)
    kind = routed.kind
    assert kind is not None

    sha256 = hashlib.sha256(data).hexdigest()
    if existing := _existing_doc(notebook_id, sha256):
        return UploadResult(doc_id=existing, status="duplicate")

    rel_path = f"files/{sha256}{EXTENSIONS.get(kind, Path(filename).suffix.lower())}"
    _store_file(rel_path, data)

    doc_id = uuid.uuid4().hex
    conn = connect()
    ts = now()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO documents (id, notebook_id, filename, sha256, kind, mime, size_bytes, path, status,"
            " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)",
            (doc_id, notebook_id, filename, sha256, kind, MIMES.get(kind), len(data), rel_path, ts, ts),
        )
        job_id = get_queue().enqueue("ingest_file", {"doc_id": doc_id}, notebook_id=notebook_id)
        conn.execute("UPDATE documents SET job_id=? WHERE id=?", (job_id, doc_id))
        conn.execute("COMMIT")
    except sqlite3.IntegrityError:
        conn.execute("ROLLBACK")
        # Same file uploaded twice at the same time: the other upload won.
        if existing := _existing_doc(notebook_id, sha256):
            return UploadResult(doc_id=existing, status="duplicate")
        _remove_file_if_unused(rel_path)
        raise
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        _remove_file_if_unused(rel_path)
        raise
    log.info("document %s queued (kind=%s, %d bytes)", doc_id[:8], kind, len(data))
    return UploadResult(doc_id=doc_id, status="queued")


def _delete_from_index(doc_id: str) -> None:
    """Delete the document's points from Qdrant (filter doc_id) and its chunk rows (P1-T19).

    Called before any database change: if it raises (Qdrant unreachable), nothing else is deleted and the call
    can be retried, so no orphan vectors are left behind. Deleting a document therefore needs Qdrant running."""
    from assistant.core.indexing.store import get_store   # qdrant_client only loads when a document is deleted

    get_store().delete_doc(doc_id)


def delete_source(doc_id: str) -> None:
    """Cancel its job, delete Qdrant points, the documents row (pages and chunks cascade), the IR json and
    previews. Keep data/files/<sha> if another document still references it. Unknown doc_id: no-op."""
    conn = connect()
    row = conn.execute("SELECT path, ir_path, job_id FROM documents WHERE id=?", (doc_id,)).fetchone()
    if row is None:
        return
    if row["job_id"]:
        get_queue().cancel(row["job_id"])          # only affects queued / running jobs
    _delete_from_index(doc_id)
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))

    data_dir = _data_dir()
    ir_paths = {data_dir / "ir" / f"{doc_id}.json"}
    if row["ir_path"]:
        ir_paths.add(data_dir / row["ir_path"])    # absolute ir_path stays absolute
    for p in ir_paths:
        p.unlink(missing_ok=True)
    shutil.rmtree(data_dir / "pages" / doc_id, ignore_errors=True)
    _remove_file_if_unused(row["path"])
    log.info("document %s deleted", doc_id[:8])
