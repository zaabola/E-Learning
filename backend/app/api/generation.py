from __future__ import annotations

import asyncio
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from app.models.schemas import (
    EducationalKnowledgeGraph,
    EpisodeManifest,
    GenerationConfig,
    PipelineProgressEvent,
)
from app.pipeline.orchestrator import run_full_pipeline
from app.pipeline.stage5_tts.synthesizer import VOICE_CATALOG
from app.services.job_manager import job_manager
from app.storage.db import db

router = APIRouter(prefix="/api", tags=["generation"])


@router.get("/voices")
async def get_voice_catalog() -> dict:
    return {lang.value: profiles for lang, profiles in VOICE_CATALOG.items()}


@router.post("/courses/{course_id}/generate")
async def trigger_generation(
    course_id: str,
    config: GenerationConfig,
    background_tasks: BackgroundTasks,
) -> dict:
    course = db.get_course(course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    if not course.sources:
        raise HTTPException(status_code=400, detail="Upload at least one file or note first.")

    job_id = job_manager.create_job(course_id)
    background_tasks.add_task(run_full_pipeline, job_id, course_id, config, True)
    return {"job_id": job_id, "course_id": course_id, "status": "queued"}


@router.get("/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str) -> EventSourceResponse:
    async def event_gen():
        async for ev in job_manager.subscribe(job_id):
            yield {
                "event": "progress",
                "data": ev.model_dump_json(),
            }
            await asyncio.sleep(0.01)

    return EventSourceResponse(event_gen())


@router.get("/jobs/{job_id}/history", response_model=List[PipelineProgressEvent])
async def get_job_history(job_id: str) -> List[PipelineProgressEvent]:
    return job_manager.get_history(job_id)


@router.get("/episodes", response_model=List[EpisodeManifest])
async def list_episodes(course_id: Optional[str] = Query(None)) -> List[EpisodeManifest]:
    return db.list_episodes(course_id=course_id)


@router.get("/episodes/{episode_id}", response_model=EpisodeManifest)
async def get_episode(episode_id: str) -> EpisodeManifest:
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(status_code=404, detail="Episode not found")
    return ep


@router.get("/courses/{course_id}/knowledge-graph", response_model=EducationalKnowledgeGraph)
async def get_course_kg(course_id: str) -> EducationalKnowledgeGraph:
    kg = db.get_knowledge_graph(course_id)
    if not kg:
        raise HTTPException(status_code=404, detail="Knowledge graph not built yet for this course")
    return kg


@router.get("/courses/{course_id}/fusion")
async def get_course_fusion(course_id: str) -> dict:
    res = db.get_fusion_output(course_id)
    if not res:
        raise HTTPException(status_code=404, detail="Stage 2 fusion not computed yet for this course")
    clusters, metrics = res
    return {
        "metrics": metrics.model_dump(),
        "clusters": [c.model_dump() for c in clusters],
    }
