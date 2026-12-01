-- Phase 1 (P1-T01): documents, pages, chunks, chat messages.
-- IF NOT EXISTS like 001: init_db() runs the script before recording the version, so a crash
-- between the two must not make the next run fail on "table already exists".

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  notebook_id TEXT NOT NULL REFERENCES notebooks(id),
  filename TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  kind TEXT NOT NULL,                -- pdf | text | markdown | image | audio | docx | pptx
  mime TEXT,
  size_bytes INTEGER,
  path TEXT NOT NULL,                -- data/files/<sha256>.<ext>
  status TEXT NOT NULL,              -- queued | extracting | partial | indexed | failed
  language TEXT,
  page_count INTEGER,
  duration_s REAL,
  ir_path TEXT,
  job_id TEXT,
  error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(notebook_id, sha256)
);

CREATE TABLE IF NOT EXISTS pages (
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page_no INTEGER NOT NULL,
  page_class TEXT,
  status TEXT NOT NULL,              -- pending | text_ready | enriched | failed
  report_json TEXT,
  preview_path TEXT,                 -- data/pages/<doc_id>/p<n>.png
  PRIMARY KEY (doc_id, page_no)
);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,               -- same as Qdrant point id
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  notebook_id TEXT NOT NULL,
  ord INTEGER NOT NULL,
  json TEXT NOT NULL                 -- full Chunk model
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, ord);

CREATE TABLE IF NOT EXISTS chat_messages (
  id TEXT PRIMARY KEY,
  notebook_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL,                -- user | assistant
  content TEXT NOT NULL,
  citations_json TEXT,
  debug_json TEXT,                   -- retrieval details, latency, tokens
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages(session_id, created_at);
