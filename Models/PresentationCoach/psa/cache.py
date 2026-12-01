"""Per-session result cache (P7 in docs/limitations_and_optimization.md).

"Re-run with my corrections" used to repeat the whole pipeline, including the audio model
(24 min on a 161-idea script). Two slow, deterministic results are cached in the session
folder, next to the recording, so they are deleted with it (privacy: same retention):

- ``transcript_cache.json``  Whisper transcript, keyed by audio fingerprint + ASR settings
- ``audio_judge_cache.json`` audio-model answers, keyed by audio fingerprint + model and
  prompt settings, then by the TEXT of each script idea (ids change when the script changes)

Only exact repeats are served from the cache: a different recording, model, prompt or
setting gives a different key. The fast steps (NLI, fusion, grounding check, scoring) are
always recomputed, because they depend on the corrected transcript.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

TRANSCRIPT_FILE = "transcript_cache.json"
AUDIO_JUDGE_FILE = "audio_judge_cache.json"


def file_fingerprint(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:32]


def settings_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


class SessionCache:
    """A small JSON file in the session folder: {key: value}. ``None`` folder = no caching."""

    def __init__(self, folder: str | Path | None, filename: str):
        self.path = Path(folder) / filename if folder else None
        self.data: dict = {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.path)
