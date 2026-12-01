"""Stage 8: evidence -> project rubric bands (1-4) + reliability (spec Stage 8, 10.B).

- Each dimension's band = floor(median) of its indicator bands; every indicator band comes
  from cut-offs in ``ScoringConfig`` (PLACEHOLDERS until calibrated; ``calibrated`` stays
  False and is shown in the report).
- Reliability: INSUFFICIENT -> no band (enforced by the schema), LIMITED -> band shown with a
  caution, SUFFICIENT -> band shown.
- Pronunciation never gets a band unless it is calibrated against human ratings.
- No rule reads ``capture_mode``.
"""

from __future__ import annotations

import math
from statistics import median

from psa.config import QualityConfig, ScoringConfig
from psa.schemas import (AudioObject, Dimension, DimensionAssessment, Reliability, Transcript,
                         ValidationStatus)
from psa.stages.proficiency import ProficiencyEvidence

BAND_LABELS = {1: "emerging", 2: "developing", 3: "secure", 4: "strong"}
RUBRIC = {
    "bands": ["1 = emerging", "2 = developing", "3 = secure", "4 = strong"],
    "note": ["Project rubric for feedback, not an official proficiency level; cut-offs are not "
             "yet calibrated against human ratings."],
}


def band_up(x: float | None, cuts: list[float]) -> int | None:
    """Higher is better: band = 1 + number of cut-offs reached."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return 1 + sum(x >= c for c in cuts)


def band_down(x: float | None, cuts: list[float]) -> int | None:
    """Lower is better: cut-offs are descending upper bounds for bands 2, 3, 4."""
    if x is None:
        return None
    return 1 + sum(x <= c for c in cuts)


def combine(bands: list[int | None]) -> int | None:
    b = [x for x in bands if x is not None]
    return int(math.floor(median(b))) if b else None


def transcript_quality(tr: Transcript, low_prob: float) -> float:
    """Share of content words with a raw ASR probability below ``low_prob`` (0 if unknown)."""
    ws = [w for w in tr.words if not w.is_filler and w.raw_probability is not None]
    if not ws or tr.corrected_by_user:
        return 0.0
    return sum(w.raw_probability < low_prob for w in ws) / len(ws)


def assess(pe: ProficiencyEvidence, tr: Transcript, audio: AudioObject | None,
           cfg: ScoringConfig | None = None, qcfg: QualityConfig | None = None
           ) -> list[DimensionAssessment]:
    cfg, qcfg = cfg or ScoringConfig(), qcfg or QualityConfig()
    f = pe.features
    n_words = f["fluency"].get("n_words", 0) or 0
    unclear = transcript_quality(tr, qcfg.low_word_prob)
    audio_warn = audio is not None and audio.validation_status == ValidationStatus.WARNING
    ids = {d: [e.id for e in pe.evidence if e.dimension == d] for d in Dimension}

    def reliability(min_words: int, extra_limited: bool = False) -> tuple[Reliability, list[str]]:
        why = []
        if n_words < min_words:
            return Reliability.INSUFFICIENT, [f"Fewer than {min_words} words were recognised."]
        if n_words < cfg.limited_below_words:
            why.append("The talk is short, so this result is based on little evidence.")
        if unclear > cfg.limited_low_prob_share:
            why.append("Many words were not clearly recognised.")
        if audio_warn:
            why.append("The recording has quality warnings.")
        if extra_limited:
            why.append("Some of the needed measurements were unavailable.")
        return (Reliability.LIMITED if why else Reliability.SUFFICIENT), why

    out: list[DimensionAssessment] = []

    def add(dim: Dimension, band: int | None, rel: Reliability, notes: list[str]):
        if rel == Reliability.INSUFFICIENT:
            band = None
        calibrated = cfg.calibrated.get(dim.value, False)
        if not calibrated and band is not None:
            notes = notes + ["Band from the project rubric; not yet calibrated against human "
                             "ratings."]
        out.append(DimensionAssessment(dimension=dim, band=band,
                                       band_label=BAND_LABELS.get(band) if band else None,
                                       reliability=rel, calibrated=calibrated,
                                       evidence_ids=ids[dim][:4], notes=notes))

    # fluency
    fl = f["fluency"]
    rate = fl.get("speech_rate_wpm")
    rate_band = band_up(rate, cfg.speech_rate_wpm)
    if rate is not None and rate > cfg.fast_wpm:
        rate_band = min(rate_band, 3)
    fb = combine([rate_band, band_down(fl.get("mid_clause_pauses_per_min"), cfg.mid_clause_pauses_per_min),
                  band_down(fl.get("long_pauses_per_min"), cfg.long_pauses_per_min),
                  band_down(fl.get("filled_pauses_per_100w"), cfg.filled_pauses_per_100w),
                  band_up(fl.get("mean_length_of_run"), cfg.mean_length_of_run)])
    rel, why = reliability(qcfg.min_speech_words)
    add(Dimension.FLUENCY, fb, rel, pe.notes.get("fluency", []) + why)

    # grammar
    gr = f["grammar_accuracy"]
    rel, why = reliability(qcfg.min_speech_words, extra_limited=gr.get("issues") is None)
    if gr.get("issues") is None:
        rel, why = Reliability.INSUFFICIENT, why + ["The grammar checker was not available."]
    add(Dimension.GRAMMAR, band_down(gr.get("issues_per_100w"), cfg.grammar_issues_per_100w), rel,
        pe.notes.get("grammar_accuracy", []) + why)

    # vocabulary
    vo = f["vocabulary_range"]
    rel, why = reliability(cfg.min_words_vocabulary)
    add(Dimension.VOCABULARY, band_up(vo.get("mtld"), cfg.mtld), rel,
        pe.notes.get("vocabulary_range", []) + why)

    # coherence
    co = f["coherence_organisation"]
    cb = band_up(co.get("connector_categories"), cfg.connector_categories)
    co_notes: list[str] = []
    if cb is not None:
        if not co.get("intro_marker") and not co.get("conclusion_marker"):
            if n_words >= cfg.coherence_short_talk_words:
                cb -= 1
            else:
                co_notes.append("Short talk: no clear opening or closing phrase was found, "
                                "but this was not counted against the band.")
        if (co.get("abrupt_shifts") or 0) >= 2:
            cb -= 1
        cb = max(1, min(4, cb))
    rel, why = reliability(qcfg.min_speech_words)
    add(Dimension.COHERENCE, cb, rel, pe.notes.get("coherence_organisation", []) + co_notes + why)

    # pronunciation: no band. There is no calibrated pronunciation model; unclear ASR words
    # are only listed for human review (CLAUDE.md hard rule).
    rel = Reliability.LIMITED if n_words >= qcfg.min_speech_words else Reliability.INSUFFICIENT
    add(Dimension.PRONUNCIATION, None, rel, pe.notes.get("pronunciation_intelligibility", []))
    return out
