"""Live microphone capture with a live transcript PREVIEW (spec 5.2 Mode A + streaming extension).

Rules (spec 5.2 "Microphone privacy and user control"):
- The microphone opens only on an explicit ``start()``; it closes on ``stop()``, on the
  maximum duration, or when the object is garbage-collected. Nothing records in the background.
- Audio stays in this process (local laptop microphone) until the student submits it.
- The live text is a PREVIEW for the student only. It is never scored. After Stop, the full
  recording is written as a WAV and goes through exactly the same pipeline as an uploaded
  file (``capture_mode=microphone`` is metadata only). The final transcript comes from the
  main ASR model on the complete audio, so partial/final inconsistencies cannot leak into
  the assessment.

Streaming strategy (simple, stable): every ``live_interval_s`` the not-yet-committed audio
tail is transcribed with a small model. All Whisper segments except the last are committed
(they will not change any more); the last segment is shown as tentative text. The tail is
also committed when it grows longer than ``live_commit_s``, so each call stays short.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from psa.config import ASRConfig, QualityConfig

TARGET_SR = 16_000


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == TARGET_SR or x.size == 0:
        return x.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, TARGET_SR)
    return resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)


class MicRecorder:
    """Local microphone -> in-memory float32 buffer at the device rate."""

    def __init__(self, device: int | str | None = None, max_duration_s: float | None = None):
        import sounddevice as sd

        self._sd = sd
        info = sd.query_devices(device, kind="input")
        self.device = device
        self.device_name = info["name"]
        self.samplerate = int(info["default_samplerate"])
        self.max_duration_s = max_duration_s or QualityConfig().max_duration_s
        self._chunks: list[np.ndarray] = []
        self._n = 0
        self._lock = threading.Lock()
        self._stream = None
        self._t0: float | None = None
        self._t1: float | None = None
        self._level = -120.0
        self.status_messages: list[str] = []

    # --------------------------------------------------------------- control
    def start(self) -> None:
        if self._stream is not None:
            return
        self._chunks, self._n, self._t1 = [], 0, None
        self._stream = self._sd.InputStream(samplerate=self.samplerate, channels=1,
                                            dtype="float32", device=self.device,
                                            callback=self._callback, blocksize=0)
        self._stream.start()
        self._t0 = time.time()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
                self._t1 = time.time()

    def __del__(self):  # never leave the microphone open
        try:
            self.stop()
        except Exception:
            pass

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.status_messages.append(str(status))
        x = indata[:, 0].copy()
        with self._lock:
            self._chunks.append(x)
            self._n += x.size
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        self._level = 20 * np.log10(rms) if rms > 0 else -120.0
        if self._n / self.samplerate >= self.max_duration_s:
            # cannot close the stream from inside its own callback
            threading.Thread(target=self.stop, daemon=True).start()

    # --------------------------------------------------------------- state
    @property
    def recording(self) -> bool:
        return self._stream is not None

    @property
    def elapsed_s(self) -> float:
        return self._n / self.samplerate

    @property
    def level_dbfs(self) -> float:
        return self._level if self.recording else -120.0

    def samples(self, start_s: float = 0.0) -> np.ndarray:
        """Audio from ``start_s`` to now, resampled to 16 kHz."""
        with self._lock:
            x = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        return _resample(x[int(start_s * self.samplerate):], self.samplerate)

    def save_wav(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, self.samples(), TARGET_SR, subtype="PCM_16")
        return path


class ReplayRecorder:
    """Same interface as MicRecorder, fed from a WAV file in real time (tests and demos;
    lets the live path be exercised without opening anyone's microphone)."""

    def __init__(self, wav_path: str | Path, speed: float = 1.0):
        x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        self._x = _resample(x.mean(axis=1), sr)
        self.samplerate = TARGET_SR
        self.device_name = f"replay:{Path(wav_path).name}"
        self.speed = speed
        self._t0: float | None = None
        self._stopped_at: float | None = None
        self.status_messages: list[str] = []
        self._chunks = [self._x]  # discard() clears this

    def start(self) -> None:
        self._t0, self._stopped_at = time.time(), None

    def stop(self) -> None:
        if self._t0 is not None and self._stopped_at is None:
            self._stopped_at = self.elapsed_s

    @property
    def recording(self) -> bool:
        return self._t0 is not None and self._stopped_at is None and \
            self.elapsed_s < self._x.size / TARGET_SR

    @property
    def elapsed_s(self) -> float:
        if self._t0 is None:
            return 0.0
        if self._stopped_at is not None:
            return self._stopped_at
        return min((time.time() - self._t0) * self.speed, self._x.size / TARGET_SR)

    @property
    def level_dbfs(self) -> float:
        n = int(self.elapsed_s * TARGET_SR)
        w = self._x[max(0, n - 1600): n]
        rms = float(np.sqrt(np.mean(w * w))) if w.size else 0.0
        return 20 * np.log10(rms) if rms > 0 else -120.0

    def samples(self, start_s: float = 0.0) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, np.float32)
        return self._x[int(start_s * TARGET_SR): int(self.elapsed_s * TARGET_SR)]

    def save_wav(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, self.samples(), TARGET_SR, subtype="PCM_16")
        return path


@dataclass
class LiveText:
    committed: str = ""
    tentative: str = ""
    updated_at: float = 0.0
    calls: int = 0
    mean_latency_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return (self.committed + " " + self.tentative).strip()


class LiveTranscriber:
    """MicRecorder + background preview thread. ``stop()`` returns the full WAV path."""

    def __init__(self, cfg: ASRConfig | None = None, device: int | str | None = None,
                 max_duration_s: float | None = None, recorder=None):
        self.cfg = cfg or ASRConfig()
        self.recorder = recorder or MicRecorder(device=device, max_duration_s=max_duration_s)
        self.live = LiveText()
        self._committed_s = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self.live = LiveText()
        self._committed_s = 0.0
        self._stop.clear()
        self.recorder.start()
        self._thread = threading.Thread(target=self._loop, name="psa-live-asr", daemon=True)
        self._thread.start()

    def stop(self, wav_path: str | Path) -> Path:
        self.recorder.stop()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        return self.recorder.save_wav(wav_path)

    def discard(self) -> None:
        """Stop and drop the audio without saving (student chose to re-record)."""
        self.recorder.stop()
        self._stop.set()
        self.recorder._chunks.clear()
        self.live = LiveText()

    @property
    def recording(self) -> bool:
        return self.recorder.recording

    # --------------------------------------------------------------- preview loop
    def _model(self):
        from psa.stages.asr import _load_fw

        return _load_fw(self.cfg.live_model, self.cfg.device, self.cfg.compute_type)

    def _loop(self) -> None:
        try:
            model = self._model()
        except Exception as exc:  # preview is optional; recording continues without it
            self.live.errors.append(f"Live preview unavailable: {exc}")
            return
        while not self._stop.wait(self.cfg.live_interval_s):
            if self.recorder.elapsed_s - self._committed_s < 1.0:
                continue
            self._step(model)

    def _step(self, model) -> None:
        audio = self.recorder.samples(self._committed_s)
        if audio.size < TARGET_SR:
            return
        t0 = time.time()
        try:
            segs, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, without_timestamps=False,
                                       initial_prompt=self.cfg.disfluent_prompt
                                       if self.cfg.keep_disfluencies else None)
            segs = [s for s in segs if s.text.strip()]
        except Exception as exc:  # noqa: BLE001 - keep recording even if a preview call fails
            self.live.errors.append(str(exc)[:200])
            return
        dt = time.time() - t0
        tail_s = audio.size / TARGET_SR
        commit = segs[:-1]
        if segs and tail_s > self.cfg.live_commit_s:
            commit = segs                           # long tail: commit everything
        with self._lock:
            if commit:
                self.live.committed = (self.live.committed + " " +
                                       " ".join(s.text.strip() for s in commit)).strip()
                self._committed_s += float(commit[-1].end)
            rest = segs[len(commit):]
            self.live.tentative = " ".join(s.text.strip() for s in rest)
            n = self.live.calls
            self.live.mean_latency_s = round((self.live.mean_latency_s * n + dt) / (n + 1), 2)
            self.live.calls = n + 1
            self.live.updated_at = time.time()
