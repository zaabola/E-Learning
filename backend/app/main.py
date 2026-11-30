from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import courses, evaluation, generation, rag
from app.config import settings
from app.services.llm_client import qwen_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def _warmup_ollama() -> None:
    """
    Silently pre-loads qwen2.5:3b into GPU VRAM on backend startup so the first
    podcast generation does not pay a ~130s disk-load penalty.
    """
    if "11434" not in settings.llm_base_url:
        return
    try:
        await asyncio.sleep(0.5)
        await qwen_client.chat_text(
            system_prompt="Reply OK.",
            user_prompt="ping",
            temperature=0.0,
            max_tokens=1,
        )
        logger.info("Ollama model '%s' pre-warmed and ready in VRAM.", settings.llm_model)
    except Exception as exc:
        logger.warning("Ollama background warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warmup_task = asyncio.create_task(_warmup_ollama())
    try:
        yield
    finally:
        warmup_task.cancel()


app = FastAPI(
    title="EduCast AI — Multimodal Agentic Educational Podcast Engine",
    version="1.0.0",
    lifespan=lifespan,
    description=(
        "Production-grade 6-stage Multimodal Agentic AI platform transforming heterogeneous "
        "learning materials into grounded, multilingual, interactive 16-bit GBA podcasts."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount generated audio and extracted video keyframe artifacts
app.mount("/media/audio", StaticFiles(directory=str(settings.audio_dir)), name="audio")
app.mount("/media/artifacts", StaticFiles(directory=str(settings.artifacts_dir)), name="artifacts")

app.include_router(courses.router)
app.include_router(generation.router)
app.include_router(rag.router)
app.include_router(evaluation.router)


@app.get("/api/health")
async def health_check() -> dict:
    device = settings.resolve_torch_device()
    display_device = "GTX 1650 Ti (Ollama GPU) + CPU" if "11434" in settings.llm_base_url else device
    return {
        "status": "ok",
        "device": display_device,
        "llm_configured": qwen_client.is_llm_configured(),
        "vlm_configured": qwen_client.is_vlm_configured(),
        "audio_llm_configured": qwen_client.is_audio_llm_configured(),
        "llm_model": settings.llm_model,
        "vlm_model": settings.vlm_model,
        "audio_llm_model": settings.audio_llm_model,
        "embedding_model": settings.embedding_model,
        "nli_model": settings.nli_model,
        "tts_provider": settings.tts_provider,
    }
