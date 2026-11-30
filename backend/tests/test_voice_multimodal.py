from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.stage1_perception.audio_video import extract_audio, extract_audio_track
from app.storage.db import db


def _synthesize_speech_wav(tmp_path: Path, text: str, voice: str = "fr-FR-HenriNeural") -> Path:
    mp3_path = tmp_path / "speech.mp3"
    wav_path = tmp_path / "speech_16k.wav"

    async def _gen() -> None:
        comm = edge_tts.Communicate(text=text, voice=voice, connect_timeout=10, receive_timeout=18)
        await asyncio.wait_for(comm.save(str(mp3_path)), timeout=22.0)

    asyncio.run(_gen())
    extract_audio_track(mp3_path, wav_path)
    return wav_path


def test_stage1_native_audio_perception_real_wav(tmp_path: Path) -> None:
    wav_path = _synthesize_speech_wav(
        tmp_path,
        "Un vecteur gaussien possède une moyenne mu et une matrice de covariance sigma.",
    )
    units = asyncio.run(
        extract_audio(
            course_id="crs_voice_test",
            source_id="src_voice_test",
            file_path=wav_path,
            source_file="lecture_clip.wav",
        )
    )
    assert len(units) >= 1
    first = units[0]
    assert first.provenance.timestamp_start == 0.0
    assert first.provenance.timestamp_end is not None and first.provenance.timestamp_end > 0.0
    assert first.metadata.get("audio_encoder") == "USM-Conformer"
    assert any(tok in first.text.lower() for tok in ("vecteur", "gaussien", "moyenne", "covariance"))


def test_ask_podcast_voice_end_to_end(tmp_path: Path) -> None:
    wav_path = _synthesize_speech_wav(
        tmp_path,
        "Explique-moi simplement ce qu'est un vecteur gaussien et ses paramètres.",
    )

    # Prefer indexed probabilities course if present, else fall back to any indexed course
    course_id = None
    for candidate in ("crs_64bf2ff71d", "crs_a036825e2e"):
        if db.get_course(candidate) and db.get_fusion_output(candidate):
            course_id = candidate
            break
    if course_id is None:
        for c in db.list_courses():
            if db.get_fusion_output(c.course_id):
                course_id = c.course_id
                break
    assert course_id is not None, "No indexed course available in DB for voice RAG test"

    client = TestClient(app)
    r_ask = client.post(
        "/api/rag/ask-voice",
        files=[("audio", ("question.wav", wav_path.read_bytes(), "audio/wav"))],
        data={
            "course_id": course_id,
            "language": "fr",
            "speak_answer": "true",
        },
    )
    assert r_ask.status_code == 200, r_ask.text
    payload = r_ask.json()
    assert payload["input_modality"] == "voice"
    assert payload["audio_model"] == "gemma4:e2b"
    assert len(payload["answer"].strip()) >= 20
    assert len(payload["citations"]) >= 1
    assert payload["groundedness_score"] >= 0.55

    q_url = payload.get("question_audio_url")
    a_url = payload.get("answer_audio_url")
    assert q_url and q_url.startswith("/media/artifacts/")
    assert a_url and a_url.startswith("/media/audio/rag/")

    r_q_audio = client.get(q_url)
    assert r_q_audio.status_code == 200
    assert len(r_q_audio.content) > 1000

    r_a_audio = client.get(a_url)
    assert r_a_audio.status_code == 200
    assert len(r_a_audio.content) > 1000
