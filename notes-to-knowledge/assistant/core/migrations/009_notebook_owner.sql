-- 2026-12-01 (P1-UI, D6): one owner per notebook, for the student interface (no login yet: the student id comes
-- from the URL ?etudiant=… or student.default_owner). NULL = the default student (student.default_owner): the
-- existing notebooks belong to it without writing its id here. The dev UI ignores the owner (it sees everything).
ALTER TABLE notebooks ADD COLUMN owner_id TEXT;
CREATE INDEX IF NOT EXISTS idx_notebooks_owner ON notebooks(owner_id);
