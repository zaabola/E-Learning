"""Text normalization, language detection and accent folding (P1-T05)."""

import logging
import re
import unicodedata
from functools import cache

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

from assistant.core.config import get_settings
from assistant.core.models import Block, Lang

log = logging.getLogger(__name__)

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}  # œ, æ kept
APOSTROPHES = {c: "'" for c in "’‘‚ʼ′"}
DOUBLE_QUOTES = {c: '"' for c in "“”„″"}              # « » are kept: normal French typography
HYPHENS = {c: "-" for c in "‐‑‒−"}  # – and — are kept: punctuation
SPACES = {c: " " for c in "           　"}
INVISIBLE = {c: "" for c in "​‌‍⁠﻿­"}
_TABLE = str.maketrans({**LIGATURES, **APOSTROPHES, **DOUBLE_QUOTES, **HYPHENS, **SPACES, **INVISIBLE})
_FOLD = str.maketrans({**APOSTROPHES, "œ": "oe", "æ": "ae"})

_INNER_SPACES = re.compile(r"(?<=\S)[ \t]+")      # runs of spaces after text (leading indentation is kept)
_BLANK_LINES = re.compile(r"\n{3,}")

LINGUA = {Language.FRENCH: "fr", Language.ENGLISH: "en"}


def normalize_text(s: str) -> str:
    """NFC; ligatures (ﬁ→fi, ﬂ→fl, œ kept); unify quotes/dashes; NBSP → space; strip control chars;
    collapse spaces inside lines. Every newline and the leading indentation are kept (lists, tables)."""
    s = unicodedata.normalize("NFC", s).replace("\r\n", "\n").replace("\r", "\n").translate(_TABLE)
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch) != "Cc")
    lines = [_INNER_SPACES.sub(" ", line).rstrip() for line in s.split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip("\n")


@cache
def _detector() -> LanguageDetector:
    """Built once per process, on first use (it takes about a second)."""
    return LanguageDetectorBuilder.from_languages(*LINGUA).build()


def detect_language(text: str) -> Lang:
    """lingua with only FRENCH + ENGLISH loaded. Too few letters or low confidence → 'unknown'."""
    cfg = get_settings().section("language")
    if sum(ch.isalpha() for ch in text) < cfg.get("min_letters", 20):
        return "unknown"
    best = _detector().compute_language_confidence_values(text)[0]
    if best.value < cfg.get("min_confidence", 0.6):
        return "unknown"
    return LINGUA[best.language]  # type: ignore[return-value]


def document_language(blocks: list[Block]) -> Lang:
    """Weighted by text length: ≥ language.document_majority in one language → that one; else 'mixed'.
    Uses each block's language when set, otherwise detects it. No recognized text → 'unknown'."""
    weights: dict[str, int] = {}
    for b in blocks:
        lang = b.language if b.language != "unknown" else detect_language(b.text)
        if lang != "unknown":
            weights[lang] = weights.get(lang, 0) + len(b.text)
    total = sum(weights.values())
    if total == 0:
        return "unknown"
    majority = get_settings().section("language").get("document_majority", 0.8)
    for lang in ("fr", "en"):
        if weights.get(lang, 0) / total >= majority:
            return lang  # type: ignore[return-value]
    return "mixed"


def fold(s: str) -> str:
    """Lowercase + strip accents (œ→oe, æ→ae, ’→'). Used for BM25 tokens and fuzzy matching."""
    # casefold first, so Œ/Æ become œ/æ before they are expanded.
    decomposed = unicodedata.normalize("NFD", s.casefold().translate(_FOLD))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
