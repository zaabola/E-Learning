from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.config import settings
from app.models.schemas import (
    CourseDetail,
    CourseSource,
    EducationalKnowledgeGraph,
    EpisodeManifest,
    ExtractedUnit,
    FusedKnowledgeCluster,
    FusionMetrics,
    Modality,
    utc_now_iso,
)


class Database:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or settings.sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS courses (
                    course_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS course_sources (
                    source_id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    extracted_unit_count INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS extracted_units (
                    unit_id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS fusion_outputs (
                    course_id TEXT PRIMARY KEY,
                    clusters_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS knowledge_graphs (
                    course_id TEXT PRIMARY KEY,
                    graph_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    language TEXT NOT NULL,
                    depth TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ablation_runs (
                    run_id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE
                );
                """
            )

    # ---- Courses & Sources ----

    def create_course(self, course_id: str, title: str, description: str = "") -> CourseDetail:
        created_at = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO courses (course_id, title, description, created_at) VALUES (?, ?, ?, ?)",
                (course_id, title, description, created_at),
            )
        return CourseDetail(
            course_id=course_id,
            title=title,
            description=description,
            created_at=created_at,
            sources=[],
            episode_ids=[],
        )

    def list_courses(self) -> List[CourseDetail]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM courses ORDER BY created_at DESC").fetchall()
        return [self.get_course(r["course_id"]) for r in rows if self.get_course(r["course_id"])]

    def get_course(self, course_id: str) -> Optional[CourseDetail]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM courses WHERE course_id = ?", (course_id,)).fetchone()
            if not row:
                return None
            src_rows = conn.execute(
                "SELECT * FROM course_sources WHERE course_id = ? ORDER BY uploaded_at ASC",
                (course_id,),
            ).fetchall()
            ep_rows = conn.execute(
                "SELECT episode_id FROM episodes WHERE course_id = ? ORDER BY created_at DESC",
                (course_id,),
            ).fetchall()
        sources = [
            CourseSource(
                source_id=r["source_id"],
                course_id=r["course_id"],
                filename=r["filename"],
                modality=Modality(r["modality"]),
                file_path=r["file_path"],
                file_size_bytes=r["file_size_bytes"],
                extracted_unit_count=r["extracted_unit_count"],
                uploaded_at=r["uploaded_at"],
            )
            for r in src_rows
        ]
        return CourseDetail(
            course_id=row["course_id"],
            title=row["title"],
            description=row["description"],
            created_at=row["created_at"],
            sources=sources,
            episode_ids=[r["episode_id"] for r in ep_rows],
        )

    def delete_course(self, course_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM courses WHERE course_id = ?", (course_id,))
            return cur.rowcount > 0

    def add_source(self, source: CourseSource) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO course_sources
                (source_id, course_id, filename, modality, file_path, file_size_bytes, extracted_unit_count, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source.source_id,
                    source.course_id,
                    source.filename,
                    source.modality.value,
                    source.file_path,
                    source.file_size_bytes,
                    source.extracted_unit_count,
                    source.uploaded_at,
                ),
            )

    def get_source(self, source_id: str) -> Optional[CourseSource]:
        with self.connect() as conn:
            r = conn.execute("SELECT * FROM course_sources WHERE source_id = ?", (source_id,)).fetchone()
        if not r:
            return None
        return CourseSource(
            source_id=r["source_id"],
            course_id=r["course_id"],
            filename=r["filename"],
            modality=Modality(r["modality"]),
            file_path=r["file_path"],
            file_size_bytes=r["file_size_bytes"],
            extracted_unit_count=r["extracted_unit_count"],
            uploaded_at=r["uploaded_at"],
        )

    def update_source_unit_count(self, source_id: str, count: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE course_sources SET extracted_unit_count = ? WHERE source_id = ?",
                (count, source_id),
            )

    # ---- Stage 1 Units ----

    def save_extracted_units(self, course_id: str, source_id: str, units: List[ExtractedUnit]) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM extracted_units WHERE course_id = ? AND source_id = ?",
                (course_id, source_id),
            )
            for u in units:
                conn.execute(
                    """
                    INSERT INTO extracted_units (unit_id, course_id, source_id, modality, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (u.unit_id, course_id, source_id, u.modality.value, u.model_dump_json()),
                )
            conn.execute(
                "UPDATE course_sources SET extracted_unit_count = ? WHERE source_id = ?",
                (len(units), source_id),
            )

    def get_extracted_units(self, course_id: str) -> List[ExtractedUnit]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM extracted_units WHERE course_id = ? ORDER BY rowid ASC",
                (course_id,),
            ).fetchall()
        return [ExtractedUnit.model_validate_json(r["payload_json"]) for r in rows]

    # ---- Stage 2 Fusion ----

    def save_fusion_output(
        self,
        course_id: str,
        clusters: List[FusedKnowledgeCluster],
        metrics: FusionMetrics,
    ) -> None:
        clusters_json = json.dumps([c.model_dump() for c in clusters], ensure_ascii=False)
        metrics_json = metrics.model_dump_json()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO fusion_outputs (course_id, clusters_json, metrics_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(course_id) DO UPDATE SET
                    clusters_json = excluded.clusters_json,
                    metrics_json = excluded.metrics_json,
                    updated_at = excluded.updated_at
                """,
                (course_id, clusters_json, metrics_json, utc_now_iso()),
            )

    def get_fusion_output(
        self, course_id: str
    ) -> Optional[tuple[List[FusedKnowledgeCluster], FusionMetrics]]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT clusters_json, metrics_json FROM fusion_outputs WHERE course_id = ?",
                (course_id,),
            ).fetchone()
        if not r:
            return None
        clusters = [FusedKnowledgeCluster.model_validate(item) for item in json.loads(r["clusters_json"])]
        metrics = FusionMetrics.model_validate_json(r["metrics_json"])
        return clusters, metrics

    # ---- Stage 3 Knowledge Graph ----

    def save_knowledge_graph(self, kg: EducationalKnowledgeGraph) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_graphs (course_id, graph_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(course_id) DO UPDATE SET
                    graph_json = excluded.graph_json,
                    updated_at = excluded.updated_at
                """,
                (kg.course_id, kg.model_dump_json(), utc_now_iso()),
            )

    def get_knowledge_graph(self, course_id: str) -> Optional[EducationalKnowledgeGraph]:
        with self.connect() as conn:
            r = conn.execute(
                "SELECT graph_json FROM knowledge_graphs WHERE course_id = ?",
                (course_id,),
            ).fetchone()
        if not r:
            return None
        return EducationalKnowledgeGraph.model_validate_json(r["graph_json"])

    # ---- Stage 6 Episodes ----

    def save_episode(self, manifest: EpisodeManifest) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (episode_id, course_id, title, language, depth, manifest_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    title = excluded.title,
                    manifest_json = excluded.manifest_json
                """,
                (
                    manifest.episode_id,
                    manifest.course_id,
                    manifest.title,
                    manifest.language.value,
                    manifest.depth.value,
                    manifest.model_dump_json(),
                    manifest.created_at,
                ),
            )

    def get_episode(self, episode_id: str) -> Optional[EpisodeManifest]:
        with self.connect() as conn:
            r = conn.execute("SELECT manifest_json FROM episodes WHERE episode_id = ?", (episode_id,)).fetchone()
        if not r:
            return None
        return EpisodeManifest.model_validate_json(r["manifest_json"])

    def list_episodes(self, course_id: Optional[str] = None) -> List[EpisodeManifest]:
        with self.connect() as conn:
            if course_id:
                rows = conn.execute(
                    "SELECT manifest_json FROM episodes WHERE course_id = ? ORDER BY created_at DESC",
                    (course_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT manifest_json FROM episodes ORDER BY created_at DESC"
                ).fetchall()
        return [EpisodeManifest.model_validate_json(r["manifest_json"]) for r in rows]

    # ---- Ablation Runs ----

    def save_ablation_run(self, run_id: str, course_id: str, payload: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO ablation_runs (run_id, course_id, created_at, payload_json) VALUES (?, ?, ?, ?)",
                (run_id, course_id, utc_now_iso(), json.dumps(payload, ensure_ascii=False)),
            )

    def list_ablation_runs(self, course_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if course_id:
                rows = conn.execute(
                    "SELECT payload_json FROM ablation_runs WHERE course_id = ? ORDER BY created_at DESC",
                    (course_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM ablation_runs ORDER BY created_at DESC LIMIT 20"
                ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]


db = Database()
