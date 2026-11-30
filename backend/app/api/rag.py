from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.models.schemas import AskPodcastRequest, AskPodcastResponse, LanguageCode
from app.rag.ask_podcast import answer_podcast_question, answer_podcast_voice_question
from app.services.llm_client import LLMConfigurationError

router = APIRouter(prefix="/api/rag", tags=["rag"])

MAX_VOICE_UPLOAD_BYTES = 25 * 1024 * 1024


@router.post("/ask", response_model=AskPodcastResponse)
async def ask_podcast(req: AskPodcastRequest) -> AskPodcastResponse:
    try:
        return await answer_podcast_question(req)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/ask-voice", response_model=AskPodcastResponse)
async def ask_podcast_voice(
    audio: UploadFile = File(...),
    course_id: str = Form(...),
    episode_id: Optional[str] = Form(None),
    language: LanguageCode = Form(LanguageCode.EN),
    active_turn_id: Optional[str] = Form(None),
    speak_answer: bool = Form(True),
) -> AskPodcastResponse:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_VOICE_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Uploaded audio exceeds 25 MB limit.")

    try:
        return await answer_podcast_voice_question(
            course_id=course_id,
            audio_bytes=audio_bytes,
            filename=audio.filename or "voice_question.webm",
            language=language,
            episode_id=episode_id,
            active_turn_id=active_turn_id,
            speak_answer=speak_answer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
