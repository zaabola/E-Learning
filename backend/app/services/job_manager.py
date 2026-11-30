from __future__ import annotations

import asyncio
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from app.models.schemas import PipelineProgressEvent


class JobManager:
    """
    Tracks asynchronous pipeline jobs and fans out real-time Stage 1 -> Stage 6
    progress events to Server-Sent Events (SSE) subscribers.
    """

    def __init__(self) -> None:
        self._history: Dict[str, List[PipelineProgressEvent]] = {}
        self._queues: Dict[str, List[asyncio.Queue[Optional[PipelineProgressEvent]]]] = {}
        self._finished: Dict[str, bool] = {}

    def create_job(self, course_id: str) -> str:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        self._history[job_id] = []
        self._queues[job_id] = []
        self._finished[job_id] = False
        self.emit(
            PipelineProgressEvent(
                job_id=job_id,
                course_id=course_id,
                stage=0,
                stage_name="Queued",
                status="queued",
                progress_pct=0.0,
                message="Pipeline job queued.",
            )
        )
        return job_id

    def emit(self, event: PipelineProgressEvent) -> None:
        job_id = event.job_id
        self._history.setdefault(job_id, []).append(event)
        for q in self._queues.get(job_id, []):
            q.put_nowait(event)
        if event.status in ("completed", "failed") and (event.stage == 6 or event.status == "failed"):
            self._finished[job_id] = True
            for q in self._queues.get(job_id, []):
                q.put_nowait(None)

    def get_history(self, job_id: str) -> List[PipelineProgressEvent]:
        return list(self._history.get(job_id, []))

    async def subscribe(self, job_id: str) -> AsyncGenerator[PipelineProgressEvent, None]:
        # Replay already-emitted events first so late SSE clients catch up cleanly
        for past in self._history.get(job_id, []):
            yield past
        if self._finished.get(job_id, False):
            return

        queue: asyncio.Queue[Optional[PipelineProgressEvent]] = asyncio.Queue()
        self._queues.setdefault(job_id, []).append(queue)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if job_id in self._queues and queue in self._queues[job_id]:
                self._queues[job_id].remove(queue)


job_manager = JobManager()
