from __future__ import annotations

import io
import logging
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.models.schemas import ExtractedUnit, Modality, ProvenancePointer
from app.pipeline.stage1_perception.common import (
    detect_formula,
    estimate_token_count,
    make_unit_id,
)
from app.pipeline.stage1_perception.visual_ocr import extract_image
from app.services.llm_client import qwen_client

logger = logging.getLogger(__name__)


def resolve_ffmpeg_exe() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg executable not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def extract_audio_track(
    video_or_audio_path: Path,
    output_wav: Path,
    max_duration_sec: Optional[float] = None,
) -> Path:
    """
    Demuxes and normalizes audio to 16 kHz mono 16-bit PCM WAV for native
    audio-multimodal perception (USM Conformer, direct waveform encoding).
    """
    ffmpeg = resolve_ffmpeg_exe()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_or_audio_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if max_duration_sec is not None and max_duration_sec > 0:
        cmd.extend(["-t", f"{float(max_duration_sec):.2f}"])
    cmd.extend(["-f", "wav", str(output_wav)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr[-500:]}")
    return output_wav


def _encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encodes a mono float32 [-1, 1] array into standard PCM16 WAV bytes in memory."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _segment_audio_windows(
    wav_path: Path,
    max_window_sec: float = 28.0,
    min_speech_sec: float = 0.4,
) -> Tuple[List[Tuple[float, float, bytes]], float]:
    """
    Splits a 16 kHz mono WAV track into pause-aligned acoustic windows up to
    `max_window_sec` seconds so each chunk preserves exact timestamp provenance
    and skips silent intervals before native audio-multimodal perception.
    """
    import soundfile as sf

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr <= 0:
        return [], 0.0

    total_duration = float(len(audio) / sr)
    if total_duration < 0.2:
        return [], total_duration

    overall_rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    if overall_rms < 0.003:
        return [], total_duration

    frame_sec = 0.05
    frame_len = max(int(frame_sec * sr), 1)
    n_frames = max(len(audio) // frame_len, 1)
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)

    windows: List[Tuple[float, float, bytes]] = []
    cursor = 0.0
    max_win = max(float(max_window_sec), 6.0)

    while cursor < total_duration - 1e-3:
        remaining = total_duration - cursor
        if remaining <= max_win:
            split_t = total_duration
        else:
            search_start_t = cursor + max(5.0, max_win - 5.0)
            search_end_t = min(total_duration, cursor + max_win)
            lo_f = min(max(int(search_start_t / frame_sec), 0), n_frames - 1)
            hi_f = min(max(int(search_end_t / frame_sec), lo_f + 1), n_frames)
            if hi_f > lo_f:
                rel_min = int(np.argmin(frame_rms[lo_f:hi_f]))
                best_f = lo_f + rel_min
                split_t = min(total_duration, (best_f + 0.5) * frame_sec)
            else:
                split_t = cursor + max_win

            if split_t <= cursor + 0.5:
                split_t = min(total_duration, cursor + max_win)

        s_idx = max(0, int(round(cursor * sr)))
        e_idx = min(len(audio), int(round(split_t * sr)))
        chunk = audio[s_idx:e_idx]
        chunk_dur = split_t - cursor
        if len(chunk) > 0 and chunk_dur >= min_speech_sec:
            chunk_rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
            if chunk_rms >= 0.003:
                windows.append((round(cursor, 2), round(split_t, 2), _encode_wav_bytes(chunk, sr)))

        cursor = split_t

    return windows, total_duration


def _assign_speaker_diarization(segments: List[Dict[str, Any]], wav_path: Path) -> List[Dict[str, Any]]:
    """
    Lightweight acoustic pitch/spectral-centroid + pause-based speaker diarization
    so multi-speaker lectures/interviews get real speaker tags without requiring a
    gated HuggingFace token. Uses zero-crossing rate & spectral centroid clustering
    via KMeans (k=2) when substantial speaker shift is detected.
    """
    if len(segments) <= 1:
        for s in segments:
            s["speaker"] = "SPEAKER_00"
        return segments

    try:
        import soundfile as sf
        from sklearn.cluster import KMeans

        audio, sr = sf.read(str(wav_path))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        feats = []
        valid_indices = []
        for idx, seg in enumerate(segments):
            start_i = max(0, int(seg["start"] * sr))
            end_i = min(len(audio), int(seg["end"] * sr))
            chunk = audio[start_i:end_i]
            if len(chunk) < int(0.25 * sr):
                continue
            rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-9))
            zcr = float(np.mean(np.abs(np.diff(np.sign(chunk)))) / 2.0)
            spec = np.abs(np.fft.rfft(chunk))
            freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sr)
            centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-9))
            feats.append([centroid / 4000.0, zcr * 10.0, rms * 10.0])
            valid_indices.append(idx)

        if len(feats) >= 4:
            arr = np.array(feats, dtype=np.float32)
            centroid_std = float(np.std(arr[:, 0]))
            if centroid_std > 0.14:
                km = KMeans(n_clusters=2, n_init=5, random_state=42)
                labels = km.fit_predict(arr)
                label_map = {valid_indices[i]: f"SPEAKER_0{int(labels[i])}" for i in range(len(valid_indices))}
                for idx, seg in enumerate(segments):
                    seg["speaker"] = label_map.get(idx, "SPEAKER_00")
                return segments
    except Exception as exc:
        logger.debug("Acoustic diarization fallback to single speaker: %s", exc)

    for s in segments:
        s["speaker"] = "SPEAKER_00"
    return segments


async def perceive_audio_wav(
    course_id: str,
    source_id: str,
    wav_path: Path,
    source_file: str,
    modality: Modality = Modality.AUDIO,
) -> List[ExtractedUnit]:
    """
    Performs genuine native audio-multimodal speech & lecture perception using
    Google Gemma 4 E2B (USM Conformer audio encoder, no separate STT) on pause-aligned
    acoustic windows with exact timestamp provenance and speaker diarization.
    """
    windows, total_duration = _segment_audio_windows(
        wav_path,
        max_window_sec=settings.audio_chunk_max_sec,
    )
    if not windows:
        return []

    system_prompt = (
        "You are a precise academic native audio perception assistant. Listen directly to the lecture "
        "audio segment and faithfully capture all spoken concepts, explanations, definitions, examples, "
        "and mathematical formulas (in LaTeX $...$ when spoken) in the exact language spoken (English, "
        "French, or Arabic). Do not invent anything not heard. If there is no intelligible speech, "
        "reply ONLY with [SILENCE]."
    )
    user_prompt = (
        "Capture the educational speech content from this audio segment verbatim/faithfully "
        "in its original spoken language."
    )

    raw_segments: List[Dict[str, Any]] = []
    for t_start, t_end, chunk_wav_bytes in windows:
        text = await qwen_client.chat_audio(
            audio_wav_bytes=chunk_wav_bytes,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=512,
            keep_alive="10s",
        )
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        if "[SILENCE]" in cleaned.upper() and len(cleaned) < 24:
            continue
        raw_segments.append(
            {
                "start": round(float(t_start), 2),
                "end": round(float(t_end), 2),
                "text": cleaned,
                "words": [],
            }
        )

    if not raw_segments:
        return []

    total_duration = max(total_duration, raw_segments[-1]["end"], 1.0)
    raw_segments = _assign_speaker_diarization(raw_segments, wav_path)

    # Group adjacent same-speaker acoustic windows up to ~45s or ~110 words for cohesive semantic alignment
    units: List[ExtractedUnit] = []
    group: List[Dict[str, Any]] = []

    def flush_group() -> None:
        nonlocal group
        if not group:
            return
        t_start = group[0]["start"]
        t_end = group[-1]["end"]
        speaker = group[0].get("speaker", "SPEAKER_00")
        text = " ".join(g["text"] for g in group).strip()
        norm_pos = min(max(t_start / total_duration, 0.0), 1.0)

        units.append(
            ExtractedUnit(
                unit_id=make_unit_id("aud"),
                course_id=course_id,
                text=text,
                modality=modality,
                provenance=ProvenancePointer(
                    source_id=source_id,
                    source_file=source_file,
                    modality=modality,
                    timestamp_start=t_start,
                    timestamp_end=t_end,
                    speaker_label=speaker,
                ),
                normalized_position=round(norm_pos, 4),
                token_count=estimate_token_count(text),
                has_formula=detect_formula(text),
                word_timestamps=[],
                metadata={
                    "audio_model": settings.audio_llm_model,
                    "audio_encoder": "USM-Conformer",
                    "total_duration": round(total_duration, 2),
                },
            )
        )
        group = []

    for seg in raw_segments:
        if not group:
            group.append(seg)
            continue
        same_speaker = seg["speaker"] == group[0]["speaker"]
        span_sec = seg["end"] - group[0]["start"]
        word_count = sum(len(g["text"].split()) for g in group)
        if same_speaker and span_sec <= 45.0 and word_count <= 110:
            group.append(seg)
        else:
            flush_group()
            group.append(seg)
    flush_group()

    return units


def extract_video_keyframes(
    video_path: Path,
    output_dir: Path,
) -> List[Tuple[Path, float, float]]:
    """
    OpenCV scene-change keyframe extractor using HSV histogram correlation +
    pixel-difference change score. Returns list of (frame_path, timestamp_sec, total_duration_sec).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_duration = max(frame_count / fps, 1.0)

    # Sample 1 frame per second for fast scene-change detection
    step_frames = max(int(round(fps)), 1)
    prev_hist: Optional[np.ndarray] = None
    last_saved_ts = -999.0
    saved: List[Tuple[Path, float, float]] = []

    frame_idx = 0
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            ts = round(frame_idx / fps, 2)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

            is_scene_change = False
            if prev_hist is None:
                is_scene_change = True
            else:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                change_score = 1.0 - max(0.0, corr)
                if (
                    change_score >= settings.keyframe_scene_threshold
                    and (ts - last_saved_ts) >= settings.keyframe_min_interval_sec
                ):
                    is_scene_change = True

            if is_scene_change:
                out_file = output_dir / f"kf_{len(saved):03d}_{int(ts)}s.jpg"
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                saved.append((out_file, ts, total_duration))
                last_saved_ts = ts
                prev_hist = hist
                if len(saved) >= settings.keyframe_max_per_video:
                    break

            frame_idx += step_frames
            if frame_count > 0 and frame_idx >= frame_count:
                break
    finally:
        cap.release()

    return saved


async def extract_audio(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
) -> List[ExtractedUnit]:
    work_dir = settings.artifacts_dir / course_id / source_id
    wav_path = extract_audio_track(file_path, work_dir / "audio_16k.wav")
    return await perceive_audio_wav(
        course_id=course_id,
        source_id=source_id,
        wav_path=wav_path,
        source_file=source_file,
        modality=Modality.AUDIO,
    )


async def extract_video(
    course_id: str,
    source_id: str,
    file_path: Path,
    source_file: str,
) -> List[ExtractedUnit]:
    """
    Dual-track video perception:
    1. Demux audio track -> Gemma 4 E2B native audio-multimodal perception + acoustic diarization
    2. OpenCV scene-change keyframes -> RapidOCR + Qwen2.5-VL visual analysis
    """
    work_dir = settings.artifacts_dir / course_id / source_id
    units: List[ExtractedUnit] = []

    # 1. Audio track (gracefully handle silent screen recordings)
    try:
        wav_path = extract_audio_track(file_path, work_dir / "audio_16k.wav")
        speech_units = await perceive_audio_wav(
            course_id=course_id,
            source_id=source_id,
            wav_path=wav_path,
            source_file=source_file,
            modality=Modality.VIDEO,
        )
        units.extend(speech_units)
    except Exception as exc:
        logger.warning("Video audio track extraction/perception skipped for %s: %s", source_file, exc)

    # 2. Scene-change keyframes -> OCR + VLM
    kf_dir = work_dir / "keyframes"
    keyframes = extract_video_keyframes(file_path, kf_dir)
    for kf_path, ts, total_dur in keyframes:
        rel_url = f"/media/artifacts/{course_id}/{source_id}/keyframes/{kf_path.name}"
        vis_units = await extract_image(
            course_id=course_id,
            source_id=source_id,
            image_path=kf_path,
            source_file=source_file,
            modality=Modality.VIDEO_KEYFRAME,
            timestamp_start=ts,
            timestamp_end=min(ts + settings.keyframe_min_interval_sec, total_dur),
            normalized_position=min(max(ts / max(total_dur, 1.0), 0.0), 1.0),
            keyframe_rel_path=rel_url,
        )
        units.extend(vis_units)

    return units
