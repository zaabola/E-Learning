"""Document IR storage (P1-T04): one JSON file per document in data/ir/, plus block ID helpers.

save_ir() only writes the file. Recording `documents.ir_path` is the ingest job's job (P1-T20).
"""

import logging
import os
import uuid
from pathlib import Path

from assistant.core.config import get_settings
from assistant.core.models import DocumentIR

log = logging.getLogger(__name__)


class IRNotFound(FileNotFoundError):
    pass


def _check_doc_id(doc_id: str) -> None:
    # doc_id becomes part of a file path: never let it leave data/ir/.
    if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise ValueError(f"Invalid doc_id: {doc_id!r}")


def ir_path(doc_id: str) -> Path:
    """data/ir/<doc_id>.json"""
    _check_doc_id(doc_id)
    return get_settings().data_dir / "ir" / f"{doc_id}.json"


def save_ir(ir: DocumentIR) -> Path:
    """Write data/ir/<doc_id>.json atomically (temp file in the same folder, then os.replace).
    UTF-8, accents kept as is (no \\u escapes)."""
    path = ir_path(ir.doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(ir.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log.debug("IR saved for document %s (%d blocks)", ir.doc_id[:8], len(ir.blocks))
    return path


def load_ir(doc_id: str) -> DocumentIR:
    path = ir_path(doc_id)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise IRNotFound(f"No IR for document {doc_id}: {path} does not exist (not extracted yet, or deleted)") from None
    return DocumentIR.model_validate_json(raw)


def block_id(doc_id: str, page: int | None, n: int) -> str:
    """"{doc}:p{page}:b{n}", or "{doc}:b{n}" for documents without pages."""
    return f"{doc_id}:b{n}" if page is None else f"{doc_id}:p{page}:b{n}"
