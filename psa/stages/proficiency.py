"""Stage 7: English oral proficiency EVIDENCE (spec 7, Stage 7). No intonation analysis.

This module only measures. It returns raw features and ``EvidenceRecord``s with timestamps
and verbatim transcript excerpts. Bands and reliability are assigned in ``psa.scoring``.

Safeguards (spec Stage 2/7):
- An ASR error is not a student error: grammar matches overlapping low-probability ASR words
  are marked uncertain / "possible"; Whisper can also silently correct grammar, so grammar
  evidence may be under-reported (stated in the limitations).
- Pauses are measured from word timestamps AND confirmed against Silero VAD non-speech.
  A pause is not automatically a weakness: pauses at sentence boundaries are reported
  separately from pauses inside a clause.
- Pronunciation: raw ASR word probabilities only flag words for HUMAN review. They are never
  a pronunciation score and never shown as confidence.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from psa.config import FluencyConfig, ProficiencyConfig, QualityConfig
from psa.schemas import AudioObject, Dimension, EvidenceRecord, IdeaUnit, Transcript, WordToken
from psa.stages.asr import norm_word
from psa.stages.compare import _STOP

_SENT_END = re.compile(r"[.?!]+[\"')\]]*$")
_CLAUSE_END = re.compile(r"[,;:]+[\"')\]]*$")

CONNECTORS: dict[str, list[str]] = {
    "addition": ["also", "moreover", "in addition", "furthermore", "as well", "besides", "another"],
    "contrast": ["but", "however", "on the other hand", "although", "though", "whereas",
                 "nevertheless", "instead", "yet"],
    "cause_effect": ["because", "so", "therefore", "as a result", "that's why", "this means",
                     "thus", "since", "due to"],
    "sequence": ["first", "firstly", "second", "secondly", "then", "next", "finally", "after that",
                 "lastly", "to begin with"],
    "example": ["for example", "for instance", "such as", "like when"],
    "conclusion": ["in conclusion", "to sum up", "to conclude", "overall", "in summary",
                   "all in all", "to summarise", "to summarize"],
}
INTRO_MARKERS = re.compile(
    r"\b(today|in this (presentation|talk)|i('m| am) going to (talk|present|explain|speak)|"
    r"i (will|would like to|want to) (talk|present|explain|speak)|my (topic|presentation) is|"
    r"let me (start|begin))\b", re.I)
CONCLUSION_MARKERS = re.compile(
    r"\b(in conclusion|to (sum up|conclude|summari[sz]e)|overall|in summary|all in all|"
    r"to finish|finally)\b", re.I)


@dataclass
class ProficiencyEvidence:
    features: dict[str, dict[str, float | int | None]]          # dimension -> raw features
    evidence: list[EvidenceRecord] = field(default_factory=list)
    notes: dict[str, list[str]] = field(default_factory=dict)  # dimension -> caveats
    model_ids: dict[str, str] = field(default_factory=dict)


class _Ev:
    """Evidence builder with stable sequential ids (E1, E2, ...)."""

    def __init__(self):
        self.items: list[EvidenceRecord] = []

    def add(self, **kw) -> str:
        eid = f"E{len(self.items) + 1}"
        self.items.append(EvidenceRecord(id=eid, **kw))
        return eid


def _excerpt(words: list[WordToken], i: int, j: int) -> str:
    return " ".join(w.text for w in words[max(i, 0): max(j, 0)]).strip()


def _in_nonspeech(a: float, b: float, segs: list[tuple[float, float]]) -> float:
    """Share of the interval [a, b] that VAD marks as non-speech (1.0 if no VAD available)."""
    if b <= a or not segs:
        return 1.0
    speech = sum(max(0.0, min(b, e) - max(a, s)) for s, e in segs)
    return 1.0 - speech / (b - a)


# --------------------------------------------------------------------------- fluency


def fluency(tr: Transcript, audio: AudioObject | None, ev: _Ev, cfg: FluencyConfig,
            low_prob: float) -> tuple[dict, list[str]]:
    W = tr.words
    content = [w for w in W if not w.is_filler]
    notes: list[str] = []
    if len(content) < 2:
        return {"n_words": len(content)}, ["Too few words to measure fluency."]
    t0, t1 = W[0].start, W[-1].end
    span = max(t1 - t0, 1e-6)
    segs = audio.speech_segments if audio else []
    if not segs:
        notes.append("Voice activity detection was not available; pauses come from word "
                     "timestamps only.")

    pauses = []  # (gap_start, gap_end, index_of_next_word, at_boundary)
    for k in range(1, len(W)):
        a, b = W[k - 1].end, W[k].start
        if b - a >= cfg.pause_min_s and _in_nonspeech(a, b, segs) >= 0.5:
            boundary = bool(_SENT_END.search(W[k - 1].text) or _CLAUSE_END.search(W[k - 1].text))
            pauses.append((a, b, k, boundary))
    minutes = span / 60
    long_p = [p for p in pauses if p[1] - p[0] >= cfg.long_pause_s]
    mid = [p for p in pauses if not p[3]]

    # mean length of run: content words between silent pauses
    cut = {p[2] for p in pauses}
    runs, cur = [], 0
    for k, w in enumerate(W):
        if k in cut and cur:
            runs.append(cur)
            cur = 0
        cur += not w.is_filler
    runs.append(cur)
    runs = [r for r in runs if r]

    fillers = [k for k, w in enumerate(W) if w.is_filler]
    reps = [k for k in range(1, len(W)) if not W[k].is_filler and not W[k - 1].is_filler
            and norm_word(W[k].text) == norm_word(W[k - 1].text).rstrip("-")
            and norm_word(W[k].text) and not _SENT_END.search(W[k - 1].text)]
    reps += [k for k in range(1, len(W)) if W[k - 1].text.endswith("-")]  # "I- I"
    reps = sorted(set(reps))
    if segs:
        phon = sum(max(0.0, min(t1, e) - max(t0, s)) for s, e in segs)
    else:
        phon = sum(w.end - w.start for w in W)
    f = {
        "n_words": len(content),
        "speaking_time_s": round(span, 2),
        "speech_rate_wpm": round(60 * len(content) / span, 1),
        "articulation_rate_wpm": round(60 * len(content) / max(phon, 1e-6), 1),
        "phonation_ratio": round(min(phon / span, 1.0), 3),
        "pauses_per_min": round(len(pauses) / minutes, 2),
        "mid_clause_pauses_per_min": round(len(mid) / minutes, 2),
        "long_pauses": len(long_p),
        "long_pauses_per_min": round(len(long_p) / minutes, 2),
        "mean_pause_s": round(float(np.mean([b - a for a, b, _, _ in pauses])), 2) if pauses else 0.0,
        "mean_length_of_run": round(float(np.mean(runs)), 2) if runs else None,
        "filled_pauses": len(fillers),
        "filled_pauses_per_100w": round(100 * len(fillers) / len(content), 2),
        "repetitions": len(reps),
        "repetitions_per_100w": round(100 * len(reps) / len(content), 2),
    }
    mid_id = "faster-whisper word timestamps + silero-vad"
    ev.add(dimension=Dimension.FLUENCY, kind="speech_rate",
           description="Speech rate over the whole talk (words per minute, fillers excluded)",
           value=f["speech_rate_wpm"], unit="words per minute", start=t0, end=t1,
           source="transcript+timestamps", model_id=mid_id)
    ev.add(dimension=Dimension.FLUENCY, kind="pause_summary",
           description=(f"{len(pauses)} silent pauses of at least {cfg.pause_min_s} s; "
                        f"{len(mid)} inside a sentence, {len(long_p)} longer than "
                        f"{cfg.long_pause_s:g} s"),
           value=float(len(pauses)), unit="pauses", source="audio", model_id=mid_id)
    for a, b, k, boundary in sorted(long_p, key=lambda p: p[0] - p[1])[:3]:
        ev.add(dimension=Dimension.FLUENCY, kind="long_pause",
               description=(f"Silent pause of {b - a:.1f} s "
                            + ("between sentences" if boundary else "inside a sentence")
                            + " before this phrase"),
               value=round(b - a, 1), unit="seconds", excerpt=_excerpt(W, k, k + 4), start=a, end=b,
               source="audio", model_id=mid_id,
               uncertain=any((w.raw_probability or 1) < low_prob for w in W[k:k + 4]))
    if fillers:
        ev.add(dimension=Dimension.FLUENCY, kind="filled_pauses",
               description=f"Filled pauses (um, uh ...): {len(fillers)} in the talk",
               value=f["filled_pauses_per_100w"], unit="per 100 words",
               excerpt=_excerpt(W, fillers[0] - 2, fillers[0] + 3), start=W[fillers[0]].start,
               end=W[fillers[0]].end, source="transcript", model_id=tr.model_id)
    if reps:
        k = reps[0]
        ev.add(dimension=Dimension.FLUENCY, kind="repetition",
               description=f"Repeated words or restarts: {len(reps)} in the talk",
               value=f["repetitions_per_100w"], unit="per 100 words",
               excerpt=_excerpt(W, k - 1, k + 3), start=W[k - 1].start, end=W[k].end,
               source="transcript", model_id=tr.model_id)
    if not tr.corrected_by_user:
        notes.append("Speech recognisers can drop fillers and restarts, so these counts may be "
                     "too low.")
    return f, notes


# --------------------------------------------------------------------------- grammar


_LT = None


def _language_tool():
    global _LT
    if _LT is None:
        import language_tool_python

        _LT = language_tool_python.LanguageTool("en-US")
    return _LT


def grammar(tr: Transcript, ev: _Ev, cfg: ProficiencyConfig, low_prob: float,
            checker=None) -> tuple[dict, list[str], str]:
    """LanguageTool on the transcript without fillers/stutters; grammar categories only."""
    words = [w for w in tr.words if not w.is_filler]
    kept: list[WordToken] = []
    for w in words:  # drop immediate stutters: they are fluency evidence, not grammar
        if kept and norm_word(kept[-1].text).rstrip("-") == norm_word(w.text) \
                and not _SENT_END.search(kept[-1].text):
            kept[-1] = w
            continue
        kept.append(w)
    text, offs, pos = "", [], 0
    for w in kept:
        if text:
            text += " "
            pos += 1
        offs.append((pos, pos + len(w.text)))
        text += w.text
        pos += len(w.text)
    notes = ["The speech recogniser may silently correct some grammar, so grammar issues can be "
             "under-reported."]
    if len(kept) < 5:
        return {"n_words": len(kept), "issues": 0, "issues_per_100w": None}, notes, "none"
    try:
        tool = checker or _language_tool()
        matches = tool.check(text)
        model_id = "languagetool(en-US)"
    except Exception as exc:  # Java missing, download failed ...
        notes.append(f"Grammar checker unavailable: {str(exc)[:120]}")
        return {"n_words": len(kept), "issues": None, "issues_per_100w": None}, notes, "unavailable"

    issues = []
    for m in matches:
        cat = getattr(m, "category", "") or ""
        rule = getattr(m, "rule_id", None) or getattr(m, "ruleId", "") or ""
        if cat not in cfg.grammar_categories or rule in cfg.grammar_ignore_rules:
            continue
        off = getattr(m, "offset", 0)
        ln = getattr(m, "error_length", None) or getattr(m, "errorLength", 0)
        idx = [i for i, (a, b) in enumerate(offs) if a < off + ln and b > off]
        if not idx:
            continue
        uncertain = any((kept[i].raw_probability or 1.0) < low_prob for i in idx)
        issues.append((idx, m, uncertain))
    certain = [x for x in issues if not x[2]]
    f = {"n_words": len(kept), "issues": len(issues), "issues_certain": len(certain),
         "issues_per_100w": round(100 * len(issues) / len(kept), 2),
         "certain_issues_per_100w": round(100 * len(certain) / len(kept), 2)}
    for idx, m, uncertain in issues[: cfg.max_grammar_evidence]:
        i0, i1 = max(idx[0] - 2, 0), min(idx[-1] + 3, len(kept))
        ev.add(dimension=Dimension.GRAMMAR, kind="grammar_issue",
               description=("Possible grammar issue: " if uncertain else "Grammar issue: ")
               + (getattr(m, "message", "") or "").strip()[:160],
               excerpt=" ".join(w.text for w in kept[i0:i1]), start=kept[idx[0]].start,
               end=kept[idx[-1]].end, source="transcript", model_id=model_id,
               uncertain=uncertain, observed=not uncertain, human_review=uncertain)
    ev.add(dimension=Dimension.GRAMMAR, kind="grammar_summary",
           description=f"Grammar issues found by the checker: {len(issues)} "
                       f"({len(issues) - len(certain)} overlap unclear words)",
           value=f["issues_per_100w"], unit="per 100 words", source="transcript", model_id=model_id)
    return f, notes, model_id


# --------------------------------------------------------------------------- vocabulary


def mtld(tokens: list[str], threshold: float = 0.72) -> float | None:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis 2010), bidirectional mean."""
    if len(tokens) < 10:
        return None

    def one_way(seq):
        factors, types, count = 0.0, set(), 0
        for t in seq:
            count += 1
            types.add(t)
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count:
            ttr = len(types) / count
            factors += (1 - ttr) / (1 - threshold) if ttr < 1 else 0.0
        return len(seq) / factors if factors else float(len(seq))

    return round((one_way(tokens) + one_way(tokens[::-1])) / 2, 1)


GENERAL_WORDS = {"good", "bad", "thing", "things", "stuff", "very", "really", "nice", "big", "lot",
                 "lots", "get", "got", "make", "people", "important", "great", "like", "kind"}


def vocabulary(tr: Transcript, script_text: str, ev: _Ev) -> tuple[dict, list[str]]:
    toks = [norm_word(w.text) for w in tr.words if not w.is_filler]
    toks = [t for t in toks if t and not t.endswith("-")]
    notes = ["Lexical diversity is interpreted cautiously; simple, clear words are not a weakness."]
    content = [t for t in toks if t not in _STOP and len(t) > 2]
    general = Counter(t for t in toks if t in GENERAL_WORDS)
    script_kw = {t for t in (norm_word(x) for x in script_text.split())
                 if t and t not in _STOP and len(t) > 3}
    used_kw = sorted(script_kw & set(content))
    f = {"n_tokens": len(toks), "mtld": mtld(toks),
         "general_word_share": round(sum(general.values()) / len(toks), 3) if toks else None,
         "topic_words_used": len(used_kw), "topic_words_in_script": len(script_kw)}
    if f["mtld"] is not None:
        ev.add(dimension=Dimension.VOCABULARY, kind="lexical_diversity",
               description="Lexical diversity of the talk (MTLD; higher = more varied words)",
               value=f["mtld"], unit="MTLD", source="transcript", model_id="mtld-0.72")
    top = [(w, n) for w, n in general.most_common(3) if n >= 3]
    if top:
        w, n = top[0]
        ev.add(dimension=Dimension.VOCABULARY, kind="repeated_general_word",
               description=f"The general word \"{w}\" was used {n} times",
               value=float(n), unit="times", excerpt=w, source="transcript", model_id="counts")
    if script_kw:
        ev.add(dimension=Dimension.VOCABULARY, kind="topic_vocabulary",
               description=f"Topic words from the script used in the talk: {len(used_kw)} of "
                           f"{len(script_kw)}", value=float(len(used_kw)), unit="words",
               source="transcript", model_id="counts")
    return f, notes


# --------------------------------------------------------------------------- coherence


def coherence(tr: Transcript, spoken: list[IdeaUnit], ev: _Ev, cfg: FluencyConfig,
              embed=None) -> tuple[dict, list[str]]:
    words = [w for w in tr.words if not w.is_filler]
    low = [norm_word(w.text) for w in words]
    text = " " + " ".join(low) + " "
    found: dict[str, list[tuple[str, int]]] = {}
    for cat, items in CONNECTORS.items():
        for c in items:
            for m in re.finditer(rf" {re.escape(c)} ", text):
                k = text[: m.start() + 1].count(" ") - 1   # word index of the connector
                found.setdefault(cat, []).append((c, max(k, 0)))
    n = len(words)
    head = " ".join(w.text for w in words[: max(25, n // 6)])
    tail = " ".join(w.text for w in words[-max(25, n // 6):])
    intro, concl = bool(INTRO_MARKERS.search(head)), bool(CONCLUSION_MARKERS.search(tail))
    shifts = []
    units = [u for u in spoken if u.weight > 0]
    if embed is not None and len(units) >= 3:
        E = embed([u.text for u in units])
        sims = [float(E[i] @ E[i + 1]) for i in range(len(units) - 1)]
        shifts = [(i, s) for i, s in enumerate(sims) if s < cfg.abrupt_topic_similarity]
    f = {"connector_categories": len(found),
         "connectors_distinct": len({c for v in found.values() for c, _ in v}),
         "connectors_total": sum(len(v) for v in found.values()),
         "intro_marker": int(intro), "conclusion_marker": int(concl),
         "abrupt_shifts": len(shifts) if embed is not None else None}
    if found:
        cats = ", ".join(f"{cat.replace('_', '/')} ({', '.join(sorted({c for c, _ in v}))})"
                         for cat, v in found.items())
        c, k = next(iter(found.values()))[0]
        ev.add(dimension=Dimension.COHERENCE, kind="connectors",
               description=f"Linking words used: {cats}", value=float(f["connectors_total"]),
               unit="connectors", excerpt=_excerpt(words, k, k + 4), start=words[k].start,
               end=words[min(k + 3, n - 1)].end, source="transcript", model_id="connector-list-v1")
    else:
        ev.add(dimension=Dimension.COHERENCE, kind="connectors",
               description="No linking words (however, because, for example ...) were found",
               value=0.0, unit="connectors", source="transcript", model_id="connector-list-v1")
    ev.add(dimension=Dimension.COHERENCE, kind="structure_markers",
           description=("Introduction phrase: " + ("found" if intro else "not found")
                        + "; conclusion phrase: " + ("found" if concl else "not found")),
           source="transcript", model_id="marker-regex-v1")
    for i, s in shifts[:2]:
        b = units[i + 1]
        ev.add(dimension=Dimension.COHERENCE, kind="abrupt_topic_shift",
               description="Possible abrupt change of topic between two consecutive ideas",
               excerpt=b.text, start=b.start, end=b.end, source="transcript",
               model_id="sentence-embedding", observed=False)
    return f, []


# --------------------------------------------------------------------------- pronunciation


def pronunciation(tr: Transcript, ev: _Ev, low_prob: float, max_items: int) -> tuple[dict, list[str]]:
    words = [w for w in tr.words if not w.is_filler and len(norm_word(w.text)) > 2]
    flagged = [w for w in words if w.raw_probability is not None and w.raw_probability < low_prob]
    f = {"n_words": len(words), "flagged_for_review": len(flagged)}
    for w in sorted(flagged, key=lambda w: w.raw_probability)[:max_items]:
        ev.add(dimension=Dimension.PRONUNCIATION, kind="review_word",
               description="The speech recogniser was unsure about this word; a teacher can "
                           "listen to check it (this is not a pronunciation score)",
               excerpt=w.text.strip(), start=w.start, end=w.end, source="audio",
               model_id=tr.model_id, uncertain=True, human_review=True, observed=False)
    return f, ["Pronunciation is not scored automatically. Unclear words may come from the "
               "microphone, noise or the recogniser, not from the speaker."]


# --------------------------------------------------------------------------- entry point


def analyse_proficiency(tr: Transcript, audio: AudioObject | None, spoken: list[IdeaUnit],
                        script_text: str, cfg: ProficiencyConfig | None = None,
                        fcfg: FluencyConfig | None = None, qcfg: QualityConfig | None = None,
                        embed=None, grammar_checker=None) -> ProficiencyEvidence:
    cfg, fcfg, qcfg = cfg or ProficiencyConfig(), fcfg or FluencyConfig(), qcfg or QualityConfig()
    ev = _Ev()
    feats, notes, models = {}, {}, {}
    feats["fluency"], notes["fluency"] = fluency(tr, audio, ev, fcfg, qcfg.low_word_prob)
    feats["grammar_accuracy"], notes["grammar_accuracy"], models["grammar"] = grammar(
        tr, ev, cfg, qcfg.low_word_prob, grammar_checker)
    feats["vocabulary_range"], notes["vocabulary_range"] = vocabulary(tr, script_text, ev)
    feats["coherence_organisation"], notes["coherence_organisation"] = coherence(
        tr, spoken, ev, fcfg, embed)
    feats["pronunciation_intelligibility"], notes["pronunciation_intelligibility"] = pronunciation(
        tr, ev, qcfg.low_word_prob, cfg.max_review_words)
    models["asr"] = tr.model_id
    return ProficiencyEvidence(features=feats, evidence=ev.items, notes=notes, model_ids=models)
