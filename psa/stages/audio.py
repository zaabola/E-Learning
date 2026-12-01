"""Stage 1 (audio): decode, normalise, validate, VAD.

Microphone recordings and uploads go through exactly this function; the only
difference is the ``capture_mode`` label on the result.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from psa.config import QualityConfig
from psa.schemas import AudioObject, CaptureMode, ValidationStatus

TARGET_SR = 16_000
SUPPORTED_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac", ".mp4"}


def _ffprobe_channels(path: Path) -> int | None:
    if not shutil.which("ffprobe"):
        return None
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=channels", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        streams = json.loads(out).get("streams", [])
        return int(streams[0]["channels"]) if streams else None
    except Exception:
        return None


def normalise_to_wav(src: Path, dst_dir: Path | None = None) -> Path:
    """Convert any supported input to 16 kHz mono 16-bit PCM WAV with ffmpeg."""
    dst_dir = Path(dst_dir or tempfile.mkdtemp(prefix="psa_audio_"))
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (src.stem + "_16k.wav")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to decode audio but was not found on PATH.")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(TARGET_SR),
         "-sample_fmt", "s16", str(dst)],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        raise ValueError(f"Audio could not be decoded: {proc.stderr.strip()[:300]}")
    return dst


@lru_cache(maxsize=1)
def _silero():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def detect_speech(samples: np.ndarray, sr: int = TARGET_SR) -> list[tuple[float, float]]:
    """Silero VAD speech regions in seconds. Pauses inside speech are kept, not discarded."""
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(
        torch.from_numpy(samples.astype(np.float32)), _silero(), sampling_rate=sr,
        min_silence_duration_ms=150, speech_pad_ms=30, return_seconds=True,
    )
    return [(float(t["start"]), float(t["end"])) for t in ts]


def _dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    return 20 * np.log10(rms) if rms > 0 else -120.0


def _snr(samples: np.ndarray, segs: list[tuple[float, float]], sr: int) -> float | None:
    if not segs:
        return None
    mask = np.zeros(samples.size, dtype=bool)
    for s, e in segs:
        mask[int(s * sr): int(e * sr)] = True
    speech, noise = samples[mask], samples[~mask]
    if noise.size < sr * 0.2 or speech.size == 0:
        return None  # not enough non-speech to estimate noise
    return _dbfs(speech) - _dbfs(noise)


def preprocess_audio(
    src: str | Path,
    capture_mode: CaptureMode,
    cfg: QualityConfig | None = None,
    work_dir: str | Path | None = None,
) -> AudioObject:
    cfg = cfg or QualityConfig()
    src = Path(src)
    warnings: list[str] = []
    if not src.exists():
        return AudioObject(path=str(src), duration_s=0, sample_rate=0, channels=0,
                           capture_mode=capture_mode,
                           validation_status=ValidationStatus.INSUFFICIENT,
                           warnings=["The audio file could not be found."])
    if src.suffix.lower() not in SUPPORTED_EXT:
        warnings.append(f"Unusual file type '{src.suffix}'; attempting to decode anyway.")
    channels = _ffprobe_channels(src) or 1
    try:
        wav = normalise_to_wav(src, Path(work_dir) if work_dir else None)
        samples, sr = sf.read(wav, dtype="float32")
    except Exception as exc:  # unreadable file
        return AudioObject(path=str(src), duration_s=0, sample_rate=0, channels=channels,
                           capture_mode=capture_mode,
                           validation_status=ValidationStatus.INSUFFICIENT,
                           warnings=[f"The audio could not be read ({exc})."])

    duration = samples.size / sr
    rms = _dbfs(samples)
    clipping = float(np.mean(np.abs(samples) >= 0.999)) if samples.size else 0.0
    segs = detect_speech(samples, sr) if samples.size else []
    speech_time = sum(e - s for s, e in segs)
    speech_ratio = speech_time / duration if duration > 0 else 0.0
    snr = _snr(samples, segs, sr)

    fatal = False
    if duration < cfg.min_duration_s:
        warnings.append(f"The recording is very short ({duration:.1f}s); "
                        f"at least {cfg.min_duration_s:.0f}s is needed.")
        fatal = True
    if duration > cfg.max_duration_s:
        warnings.append(f"The recording is longer than {cfg.max_duration_s/60:.0f} minutes.")
        fatal = True
    if speech_time == 0:
        warnings.append("No speech was detected in the recording.")
        fatal = True
    elif speech_ratio < cfg.min_speech_ratio:
        warnings.append(f"Only {speech_ratio:.0%} of the recording contains speech.")
    if rms < cfg.min_rms_dbfs:
        warnings.append("The recording volume is very low; move closer to the microphone.")
    if clipping > cfg.max_clipping_ratio:
        warnings.append("The recording is clipped (too loud); some words may be distorted.")
    if snr is not None and snr < cfg.min_snr_db:
        warnings.append("There seems to be strong background noise.")

    status = (ValidationStatus.INSUFFICIENT if fatal
              else ValidationStatus.WARNING if warnings else ValidationStatus.OK)
    return AudioObject(
        path=str(wav), original_path=str(src), duration_s=round(duration, 3), sample_rate=sr,
        channels=channels, capture_mode=capture_mode, validation_status=status,
        warnings=warnings, speech_segments=segs, speech_ratio=round(speech_ratio, 3),
        rms_dbfs=round(rms, 1), clipping_ratio=round(clipping, 5),
        snr_db=None if snr is None else round(snr, 1),
    )
