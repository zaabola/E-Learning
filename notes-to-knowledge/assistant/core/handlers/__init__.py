"""Importing this package registers every job handler. Each phase adds its handler modules here."""

from assistant.core.handlers import demo  # noqa: F401
from assistant.core.ingestion import jobs  # noqa: F401,E402  (P1-T20: ingest_file)
from assistant.core.resume import job as resume_job  # noqa: F401,E402  (Phase 5 light: resume)
from assistant.core.revision import job as revision_job  # noqa: F401,E402  (decision 011: revision)
