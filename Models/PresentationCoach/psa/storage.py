"""Local recording storage and retention (spec 5.2 'deletion and retention policy', spec 14).

Policy: recordings and their analysis stay on this computer only, under
``StorageConfig.uploads_dir/<session id>/``. They are deleted when the student presses
"Delete my recording", and any session folder older than ``retention_hours`` is removed
automatically when the app starts. Nothing is uploaded anywhere.
"""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from psa.config import StorageConfig

ROOT = Path(__file__).resolve().parents[1]


def uploads_root(cfg: StorageConfig | None = None) -> Path:
    p = Path((cfg or StorageConfig()).uploads_dir)
    return p if p.is_absolute() else ROOT / p


def new_session_dir(cfg: StorageConfig | None = None) -> Path:
    d = uploads_root(cfg) / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def delete_session(path: str | Path, cfg: StorageConfig | None = None) -> bool:
    """Delete one session folder (only inside the uploads root)."""
    p, root = Path(path).resolve(), uploads_root(cfg).resolve()
    if root not in p.parents or not p.exists():
        return False
    shutil.rmtree(p, ignore_errors=True)
    return True


def cleanup_old(cfg: StorageConfig | None = None) -> int:
    cfg = cfg or StorageConfig()
    root = uploads_root(cfg)
    if not root.exists():
        return 0
    cutoff = time.time() - cfg.retention_hours * 3600
    n = 0
    for d in root.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n
