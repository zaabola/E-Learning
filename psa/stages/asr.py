"""Stage 2: timestamped ASR.

Backends:
- ``FasterWhisperASR``: Whisper checkpoints via CTranslate2 (word timestamps + raw
  word probabilities). The production backend.
- ``TransformersASR``: any HF ``automatic-speech-recognition`` model (e.g. Moonshine).
  Used as the *alternative ASR* in the benchmark; no word timestamps are assumed.

``retime_transcript`` maps a user-corrected transcript back onto the original word
timings so timestamps survive correction (spec Phase A step 3).
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache

from psa.config import ASRConfig
from psa.schemas import Transcript, WordToken

FILLERS = {"um", "umm", "uh", "uhh", "erm", "er", "ah", "eh", "hmm", "hm", "mm", "mhm", "uhm"}
_PUNCT = re.compile(r"^[^\w']+|[^\w']+$")


def norm_word(w: str) -> str:
    return _PUNCT.sub("", w.lower())


def is_filler(w: str) -> bool:
    return norm_word(w) in FILLERS


def load_16k(path: str):
    """Mono float32 samples at 16 kHz (Stage 1 already normalises; resample defensively)."""
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16_000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, 16_000)
        x = resample_poly(x, 16_000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def merge_word_pieces(raw: list[tuple[str, float, float, float]]) -> list[WordToken]:
    """Whisper word pieces -> words. A new word starts with a space (" face"); a piece without
    one continues the previous word ("-to", "-face", "'s"). Stripping and space-joining
    every piece turned "face-to-face" into "face -to -face", which lowered embedding
    similarity enough to hide a contradiction (eval/e2e_check.py, 2026-11-22). A merged
    word keeps the first start, the last end and the lowest raw probability."""
    words: list[WordToken] = []
    for k, (piece, start, end, prob) in enumerate(raw):
        text = piece.strip()
        if not text:
            continue
        if words and k > 0 and not piece[:1].isspace():
            prev = words[-1]
            merged = prev.text + text
            words[-1] = prev.model_copy(update={
                "text": merged, "end": round(end, 3), "is_filler": is_filler(merged),
                "raw_probability": round(min(prev.raw_probability, prob), 4)})
            continue
        words.append(WordToken(text=text, start=round(start, 3), end=round(end, 3),
                               raw_probability=round(prob, 4), is_filler=is_filler(text)))
    return words


@lru_cache(maxsize=4)
def _load_fw(model: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model, device=device, compute_type=compute_type)


class FasterWhisperASR:
    def __init__(self, cfg: ASRConfig | None = None):
        self.cfg = cfg or ASRConfig()
        self.model_id = f"faster-whisper/{self.cfg.model}({self.cfg.compute_type})"

    def transcribe(self, wav_path: str, hotwords: str | None = None) -> Transcript:
        """``hotwords``: optional script terms (``script_terms``) that bias recognition of
        rare words such as acronyms. Off by default (ASRConfig.script_hints)."""
        model = _load_fw(self.cfg.model, self.cfg.device, self.cfg.compute_type)
        segments, info = model.transcribe(
            load_16k(wav_path),  # samples, not a path: faster-whisper's PyAV decoder breaks on av>=16
            language="en",
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            vad_filter=False,                 # never silently drop hesitant speech
            condition_on_previous_text=False,  # reduces repetition loops
            initial_prompt=self.cfg.disfluent_prompt if self.cfg.keep_disfluencies else None,
            hallucination_silence_threshold=self.cfg.hallucination_silence_s,
            hotwords=hotwords or None,
        )
        raw = [(w.word, w.start, w.end, w.probability) for seg in segments for w in seg.words or []]
        words = merge_word_pieces(raw)
        return Transcript(language=info.language or "en",
                          text=" ".join(w.text for w in words),
                          words=words, model_id=self.model_id)


_COMMON_CAPS = {"I", "A", "OK", "AI", "THE"}


def script_terms(texts: list[str], max_terms: int = 30) -> list[str]:
    """Rare terms of a script that Whisper tends to mishear (P5). Always kept: acronyms
    ("AIS", "SAR", "P-256"), mixed-case names ("AquaSense"), words with digits or symbols
    ("S³"). Ordinary capitalised words only when they occur >= 2 times mid-sentence, never
    in lower case, and are not function words (sentence starts and title words are noise).
    On the real upload Whisper wrote AIS -> "IIS", SAR -> "SIR" (2026-11-22)."""
    import re as _re
    from collections import Counter

    from psa.stages.compare import _STOP

    strong: Counter = Counter()
    proper: Counter = Counter()
    first: dict[str, int] = {}
    lower_seen: set[str] = set()
    for text in texts:
        toks = text.split()
        for i, raw in enumerate(toks):
            t = _re.sub(r"^[^\w³²]+|[^\w³²]+$", "", raw)
            if len(t) < 2:
                continue
            if t.islower():
                lower_seen.add(t)
                continue
            first.setdefault(t, len(first))
            acronym = t.isupper() and sum(c.isalpha() for c in t) >= 2 and t not in _COMMON_CAPS
            mixed = any(c.isupper() for c in t[1:]) and any(c.islower() for c in t) and "-" not in t
            symbol = bool(_re.search(r"[\d³²]", t)) and any(c.isalpha() for c in t)
            if acronym or mixed or symbol:
                strong[t] += 1
            elif (t[:1].isupper() and i > 0 and not toks[i - 1].endswith((".", ":", "!", "?"))
                  and t.lower() not in _STOP):
                proper[t] += 1
    keep = list(strong) + [t for t, n in proper.items() if n >= 2 and t.lower() not in lower_seen]
    ranked = sorted(keep, key=lambda t: (-(strong[t] * 2 + proper[t]), first[t]))
    return ranked[:max_terms]


@lru_cache(maxsize=2)
def _load_hf_pipe(model: str):
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model=model, device="cpu")


class TransformersASR:
    """Text-only alternative ASR (benchmarking). Words get evenly spread pseudo-times."""

    def __init__(self, model: str = "UsefulSensors/moonshine-base"):
        self.model = model
        self.model_id = f"hf/{model}"

    def transcribe(self, wav_path: str) -> Transcript:
        audio, sr = load_16k(wav_path), 16_000   # resample here: the HF pipeline may need torchaudio
        out = _load_hf_pipe(self.model)({"raw": audio, "sampling_rate": sr})
        text = out["text"].strip()
        toks = text.split()
        dur = len(audio) / sr
        step = dur / max(len(toks), 1)
        words = [WordToken(text=t, start=i * step, end=(i + 1) * step, raw_probability=None,
                           is_filler=is_filler(t)) for i, t in enumerate(toks)]
        return Transcript(text=text, words=words, model_id=self.model_id)


HALLUCINATION_PHRASES = ("thanks for watching", "thank you for watching", "see you in the next video",
                         "subscribe to", "like and subscribe", "subtitles by")


def drop_hallucinations(tr: Transcript, speech_segments: list[tuple[float, float]],
                        pad_s: float = 0.3) -> tuple[Transcript, int]:
    """Remove words Whisper produced outside any VAD speech region (+/- pad), and stock
    'video outro' phrases. base.en produced e.g. "Thanks for watching, and I'll see you in the
    next video" on short clips (eval/results/asr_benchmark.json); left in, such text would
    become fake 'additional ideas'. Returns (transcript, number of words removed)."""
    if tr.corrected_by_user:
        return tr, 0
    keep = list(tr.words)
    if speech_segments:
        segs = [(s - pad_s, e + pad_s) for s, e in speech_segments]
        keep = [w for w in keep if any(w.end > s and w.start < e for s, e in segs)]
    text = " ".join(w.text for w in keep).lower()
    for ph in HALLUCINATION_PHRASES:
        while ph in text:
            n = len(ph.split())
            low = [norm_word(w.text) for w in keep]
            target = ph.split()
            idx = next((i for i in range(len(low) - n + 1) if low[i:i + n] == target), None)
            if idx is None:
                break
            del keep[idx: idx + n]
            text = " ".join(w.text for w in keep).lower()
    removed = len(tr.words) - len(keep)
    if not removed:
        return tr, 0
    return tr.model_copy(update={"words": keep, "text": " ".join(w.text for w in keep)}), removed


def retime_transcript(original: Transcript, corrected_text: str) -> Transcript:
    """Keep timestamps for words the user did not change; interpolate edited ones.

    Corrected words are trusted text, so their raw_probability is set to 1.0
    only where the user changed them (the human verified those words).
    """
    new_toks = corrected_text.split()
    old = [norm_word(w.text) for w in original.words]
    new = [norm_word(t) for t in new_toks]
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    out: list[WordToken] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                ow = original.words[i1 + k]
                out.append(ow.model_copy(update={"text": new_toks[j1 + k]}))
            continue
        if j2 == j1:
            continue  # deletion
        # replaced/inserted span: spread over the old span's time (or a point if insertion)
        if i2 > i1:
            t0, t1 = original.words[i1].start, original.words[i2 - 1].end
        else:
            anchor = original.words[i1 - 1].end if i1 > 0 else (
                original.words[0].start if original.words else 0.0)
            t0 = t1 = anchor
        step = (t1 - t0) / (j2 - j1)
        for k in range(j2 - j1):
            tok = new_toks[j1 + k]
            out.append(WordToken(text=tok, start=round(t0 + k * step, 3),
                                 end=round(t0 + (k + 1) * step, 3), raw_probability=1.0,
                                 is_filler=is_filler(tok)))
    return Transcript(language=original.language, text=" ".join(w.text for w in out),
                      words=out, model_id=original.model_id + "+user-correction",
                      corrected_by_user=True)
