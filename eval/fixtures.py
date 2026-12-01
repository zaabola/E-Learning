"""Report-payload fixtures for benchmarking the Stage 9 writer before Stage 7 exists.

Adherence comes from the GOLD labels of a synthetic case. The proficiency dimensions and
evidence are SYNTHETIC placeholders (marked model_id="fixture"); every excerpt is a verbatim
substring of the case's spoken units, so grounding checks are meaningful. Replace with real
Stage 7-8 output once psa/stages/proficiency.py and psa/scoring.py land.
"""

from __future__ import annotations

from psa.schemas import (Dimension, DimensionAssessment, EvidenceRecord, MatchLabel, MatchResult,
                         MatchView, Reliability, ReportPayload, Tone)
from psa.stages.adherence import compute_adherence
from eval.common import oracle_units

RUBRIC = {
    "bands": ["1 = emerging", "2 = developing", "3 = secure", "4 = strong"],
    "note": ["Project rubric for feedback, not an official proficiency level."],
}
BAND_LABELS = {1: "emerging", 2: "developing", 3: "secure", 4: "strong"}


def _words(text: str, k: int) -> str:
    return " ".join(text.split()[:k])


def payload_from_case(case: dict, var: dict, tone: Tone = Tone.NEUTRAL,
                      reliable: bool = True) -> tuple[ReportPayload, str]:
    S = oracle_units(case["script_units"], "script", "S")
    O = oracle_units(var["spoken_units"], "speech", "O")
    t = 0.0
    for o in O:                                   # fake but monotonic timestamps
        o.start, o.end = round(t, 1), round(t + 1.0 + 0.35 * len(o.text.split()), 1)
        t = o.end + 0.4
    matches, used = [], set()
    for g in var["gold"]:
        lab = MatchLabel(g["label"])
        matches.append(MatchResult(script_id=S[g["s"]].id, spoken_ids=[O[j].id for j in g["o"]],
                                   label=lab))
        used.update(g["o"])
    matches += [MatchResult(script_id=None, spoken_ids=[o.id], label=MatchLabel.ADDITIONAL)
                for j, o in enumerate(O) if j not in used]
    adh = compute_adherence(matches, S, O)
    stext, obyid = {u.id: u.text for u in S}, {u.id: u for u in O}
    views = []
    for m in matches:
        sp = [obyid[i] for i in m.spoken_ids]
        views.append(MatchView(script_id=m.script_id, script_text=stext.get(m.script_id),
                               label=m.label, spoken_text=" ".join(o.text for o in sp) or None,
                               start=sp[0].start if sp else None, end=sp[-1].end if sp else None))

    transcript = " ".join(o.text for o in O)
    n_words = len(transcript.split())
    dur = O[-1].end
    o0, o1 = O[0], O[min(1, len(O) - 1)]
    ev = [
        EvidenceRecord(id="E1", dimension=Dimension.FLUENCY, kind="speech_rate",
                       description="Speech rate over the whole talk", value=round(60 * n_words / dur),
                       unit="words per minute", source="transcript+timestamps", model_id="fixture"),
        EvidenceRecord(id="E2", dimension=Dimension.FLUENCY, kind="long_pause",
                       description="Long silent pause (over 1 second) before this phrase",
                       excerpt=_words(o1.text, 4), start=o1.start, end=o1.end,
                       source="audio", model_id="fixture"),
        EvidenceRecord(id="E3", dimension=Dimension.GRAMMAR, kind="grammar_issue",
                       description="Possible verb-form issue flagged by the grammar checker",
                       excerpt=_words(o0.text, 5), start=o0.start, end=o0.end,
                       source="transcript", model_id="fixture", uncertain=not reliable,
                       observed=reliable),
        EvidenceRecord(id="E4", dimension=Dimension.VOCABULARY, kind="lexical_diversity",
                       description="Lexical diversity (MTLD) of the transcript", value=52.0,
                       unit="MTLD", source="transcript", model_id="fixture"),
        EvidenceRecord(id="E5", dimension=Dimension.COHERENCE, kind="connectors",
                       description="Linking words used between ideas", value=2.0, unit="connectors",
                       source="transcript", model_id="fixture"),
        EvidenceRecord(id="E6", dimension=Dimension.PRONUNCIATION, kind="low_asr_probability",
                       description="Word the recogniser was unsure about; needs human review",
                       excerpt=o1.text.split()[-1].strip(".,!?"), start=o1.start, end=o1.end,
                       source="audio", model_id="fixture", uncertain=True, human_review=True,
                       observed=False),
    ]
    rel = Reliability.SUFFICIENT if reliable else Reliability.LIMITED
    dims = [
        DimensionAssessment(dimension=Dimension.FLUENCY, band=3, band_label=BAND_LABELS[3],
                            reliability=rel, evidence_ids=["E1", "E2"]),
        DimensionAssessment(dimension=Dimension.GRAMMAR, band=2, band_label=BAND_LABELS[2],
                            reliability=rel, evidence_ids=["E3"]),
        DimensionAssessment(dimension=Dimension.VOCABULARY, band=3, band_label=BAND_LABELS[3],
                            reliability=rel, evidence_ids=["E4"]),
        DimensionAssessment(dimension=Dimension.COHERENCE, band=2, band_label=BAND_LABELS[2],
                            reliability=rel, evidence_ids=["E5"]),
        DimensionAssessment(dimension=Dimension.PRONUNCIATION, band=None,
                            reliability=Reliability.LIMITED if reliable else Reliability.INSUFFICIENT,
                            evidence_ids=["E6"], notes=["Not calibrated against human ratings."]),
    ]
    from psa.llm.tasks import joke_allowed

    warnings = [] if reliable else ["Background noise was detected in the recording."]
    payload = ReportPayload(title=case["topic"], tone=tone,
                            joke_allowed=joke_allowed(tone, dims, adh, warnings),
                            adherence=adh, matches=views, dimensions=dims, evidence=ev,
                            warnings=warnings, rubric=RUBRIC)
    return payload, transcript
