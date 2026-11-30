from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import edge_tts
from mutagen.mp3 import MP3

from app.config import settings
from app.models.schemas import EmotionTag, LanguageCode, SpeakerRole, VerifiedDialogueTurn

logger = logging.getLogger(__name__)

# Curated multilingual neural voice profiles (all verified compatible with Edge-TTS)
VOICE_CATALOG: Dict[LanguageCode, Dict[str, List[Dict[str, str]]]] = {
    LanguageCode.EN: {
        "teacher": [
            {"id": "en-US-GuyNeural", "label": "Prof. Guy (Warm Mentor, US)"},
            {"id": "en-GB-RyanNeural", "label": "Prof. Ryan (Articulate Mentor, UK)"},
            {"id": "en-US-AriaNeural", "label": "Prof. Aria (Clear Educator, US)"},
        ],
        "student": [
            {"id": "en-US-JennyNeural", "label": "Maya (Curious Student, US)"},
            {"id": "en-US-ChristopherNeural", "label": "Leo (Inquisitive Student, US)"},
            {"id": "en-GB-SoniaNeural", "label": "Chloe (Bright Learner, UK)"},
        ],
    },
    LanguageCode.FR: {
        "teacher": [
            {"id": "fr-FR-HenriNeural", "label": "Prof. Henri (Mentor Chaleureux, FR)"},
            {"id": "fr-FR-DeniseNeural", "label": "Prof. Denise (Pédagogue, FR)"},
        ],
        "student": [
            {"id": "fr-FR-EloiseNeural", "label": "Éloïse (Étudiante Curieuse, FR)"},
            {"id": "fr-CA-AntoineNeural", "label": "Antoine (Étudiant Curieux, FR)"},
        ],
    },
    LanguageCode.AR: {
        "teacher": [
            {"id": "ar-SA-HamedNeural", "label": "الأستاذ حامد (معلم واضح، SA)"},
            {"id": "ar-EG-ShakirNeural", "label": "الأستاذ شاكر (محاضر، EG)"},
        ],
        "student": [
            {"id": "ar-SA-ZariyahNeural", "label": "زارية (طالبة فضولية، SA)"},
            {"id": "ar-EG-SalmaNeural", "label": "سلمى (طالبة متفاعلة، EG)"},
        ],
    },
}

# Expressive prosody conditioning per speaker emotion
EMOTION_PROSODY: Dict[EmotionTag, Tuple[str, str]] = {
    EmotionTag.EXPLAINING: ("+0%", "+0Hz"),
    EmotionTag.CURIOUS: ("+4%", "+2Hz"),
    EmotionTag.EXCITED: ("+6%", "+3Hz"),
    EmotionTag.THINKING: ("-5%", "-1Hz"),
}


def resolve_voices(
    language: LanguageCode,
    teacher_voice: Optional[str] = None,
    student_voice: Optional[str] = None,
) -> Tuple[str, str]:
    catalog = VOICE_CATALOG[language]
    t_voice = teacher_voice or catalog["teacher"][0]["id"]
    s_voice = student_voice or catalog["student"][0]["id"]
    return t_voice, s_voice


def _clean_for_speech(text: str) -> str:
    """
    Normalizes raw LaTeX/markdown/SSML-unsafe characters so Edge-TTS speaks
    naturally and never rejects a turn with NoAudioReceived.
    """
    cleaned = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    cleaned = cleaned.replace("$", "")
    cleaned = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1 over \2", cleaned)
    cleaned = re.sub(r"\\(?:alpha|beta|gamma|theta|lambda|sigma|delta|omega)", lambda m: m.group(0)[1:], cleaned)
    cleaned = re.sub(r"\\[A-Za-z]+", " ", cleaned)
    # Strip XML/SSML-breaking symbols and control characters
    cleaned = cleaned.replace("<", " ").replace(">", " ").replace("&", " and ")
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _measure_mp3_duration(path: Path) -> float:
    audio = MP3(str(path))
    return round(max(float(audio.info.length), 0.4), 3)


def _detect_fallback_voice(text: str, language: LanguageCode, speaker: SpeakerRole) -> str:
    # If text contains Arabic script, ensure an Arabic voice is used
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar-SA-HamedNeural" if speaker == SpeakerRole.TEACHER else "ar-SA-ZariyahNeural"
    if language == LanguageCode.FR:
        return "fr-FR-HenriNeural" if speaker == SpeakerRole.TEACHER else "fr-FR-DeniseNeural"
    return "en-US-GuyNeural" if speaker == SpeakerRole.TEACHER else "en-US-JennyNeural"


async def _synthesize_edge_tts(
    text: str,
    voice: str,
    emotion: EmotionTag,
    output_path: Path,
    language: LanguageCode,
    speaker: SpeakerRole,
) -> float:
    rate, pitch = EMOTION_PROSODY.get(emotion, ("+0%", "+0Hz"))
    spoken = _clean_for_speech(text)
    if not spoken or not re.search(r"[A-Za-z0-9\u00C0-\u024F\u0600-\u06FF]", spoken):
        spoken = "Continuons." if language == LanguageCode.FR else ("لنكمل." if language == LanguageCode.AR else "Let us continue.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fallback_voice = _detect_fallback_voice(spoken, language, speaker)

    attempts = [
        (voice, rate, pitch),
        (voice, "+0%", "+0Hz"),
        (fallback_voice, "+0%", "+0Hz"),
    ]
    last_err: Optional[Exception] = None

    for idx, (v_id, r_val, p_val) in enumerate(attempts):
        try:
            communicate = edge_tts.Communicate(
                text=spoken,
                voice=v_id,
                rate=r_val,
                pitch=p_val,
                connect_timeout=10,
                receive_timeout=18,
            )
            await asyncio.wait_for(communicate.save(str(output_path)), timeout=22.0)
            if output_path.exists() and output_path.stat().st_size > 100:
                return _measure_mp3_duration(output_path)
        except Exception as exc:
            last_err = exc
            logger.warning(
                "Edge-TTS attempt %d failed (voice=%s, rate=%s, pitch=%s): %s",
                idx + 1,
                v_id,
                r_val,
                p_val,
                exc,
            )
            await asyncio.sleep(0.3)

    raise RuntimeError(f"Edge-TTS synthesis failed after 3 attempts: {last_err}")


async def synthesize_episode_turns(
    episode_id: str,
    turns: List[VerifiedDialogueTurn],
    language: LanguageCode,
    teacher_voice: Optional[str] = None,
    student_voice: Optional[str] = None,
    on_progress: Optional[callable] = None,
) -> List[Tuple[VerifiedDialogueTurn, str, float]]:
    """
    Stage 5: Synthesizes per-turn multilingual expressive audio segments in
    parallel (up to 4 concurrent Edge-TTS streams) with hard 22s timeouts and
    live per-turn progress callbacks.
    Returns ordered list of (turn, audio_url, exact_duration_sec).
    """
    t_voice, s_voice = resolve_voices(language, teacher_voice, student_voice)
    ep_audio_dir = settings.audio_dir / episode_id
    ep_audio_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(4)
    completed = 0
    total = max(len(turns), 1)

    async def _synth_one(idx: int, turn: VerifiedDialogueTurn) -> Tuple[int, VerifiedDialogueTurn, str, float]:
        nonlocal completed
        voice = t_voice if turn.speaker == SpeakerRole.TEACHER else s_voice
        filename = f"{idx:03d}_{turn.turn_id}.mp3"
        out_path = ep_audio_dir / filename

        async with sem:
            if settings.tts_provider == "edge_tts":
                duration = await _synthesize_edge_tts(
                    turn.text, voice, turn.emotion, out_path, language, turn.speaker
                )
            else:
                raise RuntimeError(
                    f"TTS provider '{settings.tts_provider}' is not initialized on this host. "
                    "Set TTS_PROVIDER=edge_tts in .env for neural EN/FR/AR synthesis."
                )

        completed += 1
        if on_progress is not None:
            on_progress(completed, total)

        audio_url = f"/media/audio/{episode_id}/{filename}"
        return idx, turn, audio_url, duration

    raw_results = await asyncio.gather(*(_synth_one(i, t) for i, t in enumerate(turns)))
    raw_results.sort(key=lambda item: item[0])
    return [(turn, url, dur) for _, turn, url, dur in raw_results]


async def synthesize_rag_answer_audio(
    course_id: str,
    qa_id: str,
    text: str,
    language: LanguageCode,
) -> Optional[str]:
    """
    Synthesizes an optional spoken Tutor reply for Voice RAG Q&A using the
    Teacher neural voice profile. Returns the static media URL or None on failure.
    """
    try:
        t_voice, _ = resolve_voices(language)
        out_path = settings.audio_dir / "rag" / course_id / f"{qa_id}.mp3"
        await _synthesize_edge_tts(
            text=text,
            voice=t_voice,
            emotion=EmotionTag.EXPLAINING,
            output_path=out_path,
            language=language,
            speaker=SpeakerRole.TEACHER,
        )
        return f"/media/audio/rag/{course_id}/{qa_id}.mp3"
    except Exception as exc:
        logger.warning("RAG voice reply TTS skipped for %s/%s: %s", course_id, qa_id, exc)
        return None
