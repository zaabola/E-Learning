"""Guarded OCR cleanup (P3-T05, brought forward for P1-T15; reused later by photos and audio).

A light `fast` LLM pass fixes obvious OCR errors (accents, broken words). An LLM can also "fix" text by
adding or rewording content, so the result is only kept when a deterministic check says it stayed close to
the raw text: fuzzy ratio on folded text ≥ ocr_cleanup.min_ratio and length within ±max_length_change.
Otherwise the raw OCR is kept. Never raises on a model error: the raw text is kept with the reason.
"""

import logging

import httpx
import openai
from pydantic import BaseModel
from rapidfuzz import fuzz

from assistant.core.config import get_settings
from assistant.core.ingestion.normalize import fold
from assistant.core.ingestion.prompts import OCR_CLEANUP, OCR_CLEANUP_VERSION, language_name
from assistant.core.models import Lang
from assistant.core.providers import llm
from assistant.core.providers.base import ProviderError

log = logging.getLogger(__name__)

# what a model call can raise once retries and fallbacks are exhausted (non-retryable errors pass through)
MODEL_ERRORS = (ProviderError, openai.OpenAIError, httpx.HTTPError)


class CleanupResult(BaseModel):
    text: str                    # cleaned text if accepted, else the raw text
    applied: bool                # the cleaned text was kept
    attempted: bool              # the LLM was called (confidence below the threshold)
    ratio: float | None = None   # fuzzy ratio (0-100) between folded raw and cleaned text
    length_change: float | None = None
    reason: str | None = None    # why the cleanup was skipped or rejected


def _cfg() -> dict:
    return get_settings().section("ocr_cleanup")


def check(raw: str, cleaned: str) -> tuple[bool, float, float]:
    """(accepted, ratio 0-100, relative length change) of a cleanup."""
    cfg = _cfg()
    ratio = float(fuzz.ratio(fold(raw), fold(cleaned)))
    change = abs(len(cleaned) - len(raw)) / max(len(raw), 1)
    ok = ratio >= float(cfg["min_ratio"]) and change <= float(cfg["max_length_change"])
    return ok, ratio, change


async def guarded_cleanup(raw: str, *, lang: Lang, confidence: float | None = None,
                          job_id: str | None = None) -> CleanupResult:
    """Clean `raw` OCR text when `confidence` is below ocr_cleanup.below_confidence (None → always try).
    Cached and rate-limited through llm.chat (role `fast`, temperature 0)."""
    cfg = _cfg()
    if not raw.strip():
        return CleanupResult(text=raw, applied=False, attempted=False, reason="texte vide")
    below = float(cfg["below_confidence"])
    if confidence is not None and confidence >= below:
        return CleanupResult(text=raw, applied=False, attempted=False,
                             reason=f"confiance {confidence:.2f} ≥ {below}")
    prompt = OCR_CLEANUP.format(language=language_name(lang), text=raw)
    try:
        cleaned = await llm.chat([{"role": "user", "content": prompt}], role="fast", temperature=0.0,
                                 prompt_version=OCR_CLEANUP_VERSION, job_id=job_id)
    except MODEL_ERRORS as e:
        log.warning("OCR cleanup failed: %s", type(e).__name__)
        return CleanupResult(text=raw, applied=False, attempted=True, reason=f"erreur du modèle ({type(e).__name__})")
    cleaned = cleaned.strip()
    ok, ratio, change = check(raw, cleaned)
    if not ok:
        log.info("OCR cleanup rejected (ratio %.0f, length change %.0f %%)", ratio, change * 100)
        return CleanupResult(text=raw, applied=False, attempted=True, ratio=ratio, length_change=change,
                             reason=f"refusé : trop différent du texte OCR (ratio {ratio:.0f}, "
                                    f"longueur {change:+.0%})")
    return CleanupResult(text=cleaned, applied=cleaned != raw.strip(), attempted=True, ratio=ratio,
                         length_change=change)
