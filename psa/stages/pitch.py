"""Comparison focus: full talk vs pitch (P4 in docs/limitations_and_optimization.md).

A pitch is not a paraphrase of the script, it is a COMPRESSION: one pitch sentence ("it
detects dark ships, monitors oil spills and protects subsea infrastructure") stands for
whole sections of the full presentation. Idea-by-idea matching then reports most details
as "not detected", which is true but is the wrong question for a pitch. The right question
is: which SECTIONS of the presentation did the pitch cover?

Idea matching itself is unchanged (text path + audio path). This module only decides the
focus and aggregates the fused idea labels per script section:

    covered       at least one idea of the section is equivalent
    contradicted  no equivalent, but an idea is contradicted
    partly        only partial matches
    uncertain     only uncertain ideas (cannot tell)
    not_covered   nothing of the section was detected

Sections come from psa.stages.structure (headings of a structured document; one paragraph
per section for a prose script). The focus is "auto" by default: the expected speaking
time of the script is compared with the recording; the user can override it in the app.
"""

from __future__ import annotations

from collections import defaultdict

from psa.config import FocusConfig
from psa.schemas import (FocusDecision, IdeaUnit, MatchLabel, MatchResult, PitchCoverage,
                         SectionCoverage)

PITCH_FRAMING_NOTE = (
    "Compared as a pitch: a pitch summarises a longer presentation, so the details of each "
    "section are not expected. Each section counts as covered when the pitch communicates "
    "at least one of its ideas.")


def script_words(ideas: list[IdeaUnit]) -> int:
    return sum(len(u.text.split()) for u in ideas if u.weight > 0)


def decide_focus(cfg: FocusConfig, ideas: list[IdeaUnit], audio_s: float,
                 requested: str | None = None) -> FocusDecision:
    mode = requested or cfg.mode
    words = script_words(ideas)
    script_min = words / cfg.words_per_minute if cfg.words_per_minute else 0.0
    rec_min = audio_s / 60.0
    ratio = script_min / rec_min if rec_min > 0 else 0.0
    if mode in ("full", "pitch"):
        return FocusDecision(mode=mode, chosen_by="user", script_minutes=round(script_min, 1),
                             recording_minutes=round(rec_min, 1), ratio=round(ratio, 1))
    chosen = "pitch" if ratio >= cfg.pitch_ratio else "full"
    return FocusDecision(mode=chosen, chosen_by="auto", script_minutes=round(script_min, 1),
                         recording_minutes=round(rec_min, 1), ratio=round(ratio, 1))


_ORDER = ["covered", "contradicted", "partly", "uncertain", "not_covered"]


def _status(labels: list[MatchLabel]) -> str:
    if MatchLabel.EQUIVALENT in labels:
        return "covered"
    if MatchLabel.CONTRADICTION in labels:
        return "contradicted"
    if MatchLabel.PARTIAL in labels:
        return "partly"
    if MatchLabel.UNCERTAIN in labels:
        return "uncertain"
    return "not_covered"


def section_coverage(matches: list[MatchResult], ideas: list[IdeaUnit], titles: list[str],
                     cfg: FocusConfig) -> PitchCoverage:
    by_id = {m.script_id: m for m in matches if m.script_id}
    groups: dict[int, list[IdeaUnit]] = defaultdict(list)
    for u in ideas:
        if u.weight > 0 and u.section is not None:
            groups[u.section].append(u)
    sections = []
    for sec in sorted(groups):
        us = groups[sec]
        labels = [by_id[u.id].label for u in us if u.id in by_id]
        status = _status(labels)
        hit = [u.id for u in us if u.id in by_id and by_id[u.id].label in
               (MatchLabel.EQUIVALENT, MatchLabel.PARTIAL, MatchLabel.CONTRADICTION)]
        sections.append(SectionCoverage(
            section=sec, title=titles[sec] if sec < len(titles) else f"Section {sec + 1}",
            status=status, n_ideas=len(us), matched_ids=hit))
    n = len(sections)
    count = {s: sum(x.status == s for x in sections) for s in _ORDER}
    covered_rate = round(count["covered"] / n, 3) if n else 0.0
    if not n:
        label = "Insufficient evidence"
    elif covered_rate >= cfg.most_sections:
        label = "Covers most sections of the presentation"
    elif covered_rate >= cfg.several_sections:
        label = "Covers several sections of the presentation"
    else:
        label = "Covers few sections of the presentation"
    return PitchCoverage(n_sections=n, covered=count["covered"], partly=count["partly"],
                         contradicted=count["contradicted"], uncertain=count["uncertain"],
                         not_covered=count["not_covered"], covered_rate=covered_rate,
                         label=label, sections=sections, framing_note=PITCH_FRAMING_NOTE)
