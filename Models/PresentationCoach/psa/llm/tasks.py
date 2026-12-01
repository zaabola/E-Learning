"""LLM tasks: the Stage 5 match judge and the Stage 9 report writer.

Measurement vs explanation (spec 7.2, Stage 9):
- ``LLMJudge`` decides only the *relationship label* of an ambiguous script idea against
  passages that retrieval and NLI already selected. It never scores proficiency.
- The report writer sees only the ``ReportPayload`` (no audio, no raw model scores).
  Its JSON output is constrained by a grammar (evidence IDs can only be IDs that exist),
  then checked by ``validate_report``: evidence IDs exist, examples are verbatim,
  ≤ max_improvements, no banned judgements, no numbers absent from the payload, no joke
  unless allowed. One retry, then the deterministic ``template_report`` fallback.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from psa.config import ReportConfig
from psa.schemas import (ADHERENCE_FRAMING_NOTE, AdherenceIndicators, Dimension, DimensionAssessment,
                         Improvement, MatchLabel, Reliability, Report, ReportItem, ReportPayload,
                         Tone)
from psa.stages.compare import JudgeDecision, group_by_script, verdicts_from_judge

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
JUDGE_PROMPT_VERSION = "judge-v2"
# report-v1 (dev fixtures, eval/results/llm_benchmark.json): first-attempt pass 44 % for both
# qwen3-4b and phi-4-mini. Errors: non-verbatim examples, "confidence"/"effort" in the
# encouragement, uncertain evidence not phrased as "possible", and a joke about the student's
# pauses. v2: examples constrained to an enum of real excerpts, deterministic "Possible issue:"
# prefix, explicit encouragement rule, and jokes from a vetted list (the LLM writes none).
# v3: insufficient dims hidden; v4: example repaired deterministically; v5: pitch mode
# (rule 4b + script_comparison.focus/sections in the brief)
REPORT_PROMPT_VERSION = "report-v5"

# =========================================================================== Stage 5 judge

JUDGE_SYSTEM = """You compare a student's spoken presentation with the script they wrote before.
You judge MEANING only. Ignore grammar, pronunciation, filler words and wording.
Answer with JSON only."""

JUDGE_LABELS = ["equivalent", "partial", "contradiction", "not_detected"]

# judge-v1 (dev, qwen3-4b): macro-F1 0.38; 10/12 gold not_detected came back "partial" because a
# passage on the same topic was accepted as partial, and the label came before the reason.
# v2: reason first (compare, then decide), and topic overlap alone is explicitly not_detected.
JUDGE_TEMPLATE = """Topic: {topic}

Whole script, for context:
{script}

Script idea to check: "{idea}"

Spoken passages (numbered):
{passages}

Does any passage state THIS script idea? First compare, then decide:
- equivalent: a passage states the same central claim. Different words, a hedge ("I think"),
  a change of intensity, or a dropped minor detail are still equivalent.
- partial: a passage states a specific part of this claim, but an important element
  (who, what, why, or one of two items) is missing.
- contradiction: a passage states the opposite of this claim.
- not_detected: no passage states this claim. Being about the same topic, sharing words, or
  stating a DIFFERENT point of the script is not enough: that is not_detected.

Reply as {{"reason": at most 25 words comparing the idea with the closest passage,
"label": one of {labels}, "passage": the passage number (0 if not_detected)}}."""


def _fmt_list(items: list[str], prefix: str = "") -> str:
    return "\n".join(f"{prefix}{n}. {t}" for n, t in enumerate(items, 1))


class _DiskCache:
    """Small JSON cache so benchmark re-runs and threshold grids do not repeat LLM calls."""

    _lock = threading.Lock()

    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict = {}
        if path and path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        if self.path:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, indent=0), encoding="utf-8")
                tmp.replace(self.path)


class LLMJudge:
    """One local-LLM call per ambiguous script unit, over all its candidates."""

    def __init__(self, llm, max_tokens: int = 120, cache: bool | Path = True):
        self.llm = llm
        self.max_tokens = max_tokens
        self.model_id = llm.model_id
        path = (CACHE_DIR / f"llm_judge_{llm.model}.json") if cache is True else (cache or None)
        self.cache = _DiskCache(path)
        self.script: list[str] = []
        self.topic: str | None = None
        self.log: list[dict] = []        # per-call record for eval/bench_llm.py

    def set_context(self, script_texts: list[str], topic: str | None) -> None:
        self.script, self.topic = list(script_texts), topic

    def prompt(self, script_text: str, candidates: list[str]) -> str:
        return JUDGE_TEMPLATE.format(
            topic=self.topic or "(not given)", script=_fmt_list(self.script, "S"),
            idea=script_text, passages=_fmt_list([f'"{c}"' for c in candidates]),
            labels=" | ".join(JUDGE_LABELS))

    @staticmethod
    def schema(n_candidates: int) -> dict:
        # property order = generation order: reason first, so the model compares before deciding
        return {"type": "object",
                "properties": {"reason": {"type": "string", "maxLength": 200},
                               "label": {"enum": JUDGE_LABELS},
                               "passage": {"enum": list(range(n_candidates + 1))}},
                "required": ["reason", "label", "passage"]}

    @staticmethod
    def parse(obj: dict, n_candidates: int) -> JudgeDecision | None:
        label, passage = obj.get("label"), obj.get("passage")
        if label not in JUDGE_LABELS or not isinstance(passage, int):
            return None
        if label == "not_detected":
            return JudgeDecision(MatchLabel.NOT_DETECTED, None, str(obj.get("reason", ""))[:200])
        if not 1 <= passage <= n_candidates:
            return None                 # a match label must name a passage
        return JudgeDecision(MatchLabel(label), passage - 1, str(obj.get("reason", ""))[:200])

    def judge(self, script_text: str, candidates: list[str]) -> JudgeDecision | None:
        from psa.llm.providers import LLMUnavailable, parse_json

        if not candidates:
            return None
        user = self.prompt(script_text, candidates)
        key = hashlib.sha256("|".join([self.model_id, JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, user])
                             .encode("utf-8")).hexdigest()
        rec = self.cache.get(key)
        cached = rec is not None
        if rec is None:
            try:
                resp = self.llm.chat(JUDGE_SYSTEM, user, json_schema=self.schema(len(candidates)),
                                     max_tokens=self.max_tokens)
            except LLMUnavailable:
                return None
            try:
                obj = parse_json(resp.text)
            except (json.JSONDecodeError, ValueError):
                obj = None
            rec = {"obj": obj, "text": resp.text, "seconds": resp.seconds,
                   "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens}
            self.cache.put(key, rec)
        obj = rec.get("obj")
        decision = self.parse(obj, len(candidates)) if isinstance(obj, dict) else None
        self.log.append({"script": script_text, "candidates": candidates, "raw": rec.get("text"),
                         "valid": decision is not None, "seconds": rec.get("seconds"),
                         "prompt_tokens": rec.get("prompt_tokens"),
                         "completion_tokens": rec.get("completion_tokens"), "cached": cached,
                         "label": decision.label.value if decision else None,
                         "candidate": decision.candidate if decision else None})
        if decision is not None:
            decision.seconds, decision.cached = rec.get("seconds") or 0.0, cached
        return decision


class LLMVerifier:
    """Embedding retrieval + LLM judge on EVERY script unit (spec 13.4 comparison arm)."""

    def __init__(self, llm_or_judge, max_tokens: int = 120):
        self.judge = llm_or_judge if isinstance(llm_or_judge, LLMJudge) else LLMJudge(
            llm_or_judge, max_tokens=max_tokens)
        self.model_id = f"llm-judge({self.judge.model_id})"

    def set_context(self, script_texts, topic):
        self.judge.set_context(script_texts, topic)

    def verify(self, pairs):
        from psa.stages.compare import Verdict

        out = [Verdict(None, p[2]) for p in pairs]
        for group in group_by_script(pairs):
            d = self.judge.judge(pairs[group[0]][0], [pairs[n][1] for n in group])
            if d is not None:
                for n, v in verdicts_from_judge(group, pairs, d, None).items():
                    out[n] = v
        return out


# =========================================================================== Stage 9 report

DIMENSION_NAMES = {
    Dimension.GRAMMAR: "Grammar and accuracy",
    Dimension.VOCABULARY: "Vocabulary and range",
    Dimension.FLUENCY: "Fluency",
    Dimension.PRONUNCIATION: "Pronunciation and intelligibility",
    Dimension.COHERENCE: "Coherence and organisation",
}

# Deterministic hints for the template fallback (generic, evidence-independent advice).
DIMENSION_HINTS = {
    Dimension.GRAMMAR: ("Grammar slips can make a point harder to follow.",
                        "Record one key sentence again slowly and check the verb forms."),
    Dimension.VOCABULARY: ("Varied words keep listeners interested and make ideas precise.",
                           "Pick one word you repeated and find two alternatives to use next time."),
    Dimension.FLUENCY: ("Smooth delivery helps listeners keep track of your ideas.",
                        "Practise your opening in short phrases, pausing only between ideas."),
    Dimension.PRONUNCIATION: ("Clear words help every listener understand you.",
                              "Ask a teacher to listen to the flagged words with you."),
    Dimension.COHERENCE: ("Linking words show listeners how your ideas connect.",
                          "Add one linking phrase such as \"on the other hand\" or \"as a result\"."),
}

DIMENSION_CHALLENGES = {
    Dimension.GRAMMAR: "Tell a friend your main idea in three sentences, then check each verb.",
    Dimension.VOCABULARY: "Explain your topic in one minute without using its main word twice.",
    Dimension.FLUENCY: "Explain your main idea in 30 seconds, pausing only at full stops.",
    Dimension.PRONUNCIATION: "Read your key words aloud to a classmate and ask which were unclear.",
    Dimension.COHERENCE: "Retell your talk using \"first\", \"however\" and \"in conclusion\".",
}

REPORT_SYSTEM = """You write a short, friendly feedback report on a student's English presentation.
Rules:
1. Use ONLY the facts in the JSON evidence. Never add errors, examples, scores, numbers or
   evidence that are not there. Cite the ids (E.. or S..) that support each point.
2. At most {max_impr} improvements, the most important first. "example" must be the
   "excerpt" of an evidence item you cite (or the "spoken" text of a cited idea), or "".
   Only write about dimensions that have evidence listed.
3. If a dimension's reliability is limited or insufficient, say the evidence is limited.
4. The script comparison describes how the talk relates to the written script. It is not a
   judgement of the student. Never mention or imply preparation, effort, honesty,
   memorisation, intelligence, personality, confidence, motivation or accent. No CEFR levels,
   no percentages.
4b. If script_comparison.focus is "pitch", the talk was a short pitch of a longer
   presentation: describe which sections it covered, using the section counts and titles.
   Missing details are expected in a pitch: never present them as a problem.
5. Simple, kind English. Prefer "You could improve..." to "You are bad at...". Each text
   at most 35 words.
   "encouragement" is about the next presentation (what to keep doing, what to try). Never
   use the words confident, confidence, effort, hard work or prepared.
6. {tone_rule}
Answer with JSON only."""

TONE_NEUTRAL = "Tone: neutral and encouraging."
TONE_PLAYFUL = ("Tone: warm and lightly playful, school-appropriate. Never make fun of accent, "
                "identity, ability or mistakes.")

# Humour is never LLM-written (report-v1 produced a joke about the student's pauses). When
# joke_allowed, one of these vetted lines (spec 12 "Good examples" style) is added.
SAFE_JOKES = [
    "Your ideas made it to the stage, even if a few words took a different route!",
    "Your introduction is doing its job. Next time, let's give the conclusion the same energy!",
    "Your vocabulary toolbox is growing. Time to add a few new tools!",
    "Every great speaker started with a first draft. Yours is already on stage!",
]


def pick_joke(p: ReportPayload) -> str | None:
    if not (p.joke_allowed and p.tone == Tone.PLAYFUL):
        return None
    paraphrased = p.adherence.label_counts.get("equivalent", 0) > 0
    key = sum(ord(c) for c in (p.title or "")) + p.adherence.n_script_ideas
    return SAFE_JOKES[0] if paraphrased and key % 2 == 0 else SAFE_JOKES[key % len(SAFE_JOKES)]


def example_choices(p: ReportPayload, max_len: int = 160) -> list[str]:
    """Verbatim transcript excerpts the report may quote (enum in the schema)."""
    skip = _insufficient(p)
    out = [e.excerpt for e in p.evidence if e.excerpt and e.dimension not in skip]
    out += [m.spoken_text for m in p.matches if m.spoken_text]
    return [x for x in dict.fromkeys(x.strip() for x in out) if x and len(x) <= max_len][:40]


def joke_allowed(tone: Tone, dimensions: list[DimensionAssessment],
                 adherence: AdherenceIndicators | None, warnings: list[str]) -> bool:
    """Humour only if the playful style is selected AND every result is reliable (spec 12).

    "Reliable" = no warnings, sufficient adherence evidence, every *banded* dimension has
    sufficient reliability and none is insufficient. An unbanded, uncalibrated dimension
    (pronunciation by design) is "not assessed", not "unreliable", so it does not block humour.
    """
    if tone != Tone.PLAYFUL or warnings:
        return False
    if adherence is None or adherence.reliability != Reliability.SUFFICIENT:
        return False
    if any(d.reliability == Reliability.INSUFFICIENT for d in dimensions):
        return False
    return all(d.reliability == Reliability.SUFFICIENT for d in dimensions if d.band is not None)


def _ts(t: float | None) -> str | None:
    if t is None:
        return None
    m, s = divmod(int(round(t)), 60)
    return f"{m:02d}:{s:02d}"


def _span(a: float | None, b: float | None) -> str | None:
    return f"{_ts(a)}-{_ts(b)}" if a is not None and b is not None else _ts(a)


def build_brief(p: ReportPayload) -> dict:
    """Compact view of the payload for the prompt (integers and labels, no raw scores)."""
    a = p.adherence
    ideas = []
    for m in p.matches:
        d = {"id": m.script_id, "script": m.script_text, "result": m.label.value}
        if m.spoken_text:
            d["spoken"] = m.spoken_text
        if _span(m.start, m.end):
            d["time"] = _span(m.start, m.end)
        ideas.append({k: v for k, v in d.items() if v is not None})
    ev = []
    skip = _insufficient(p)
    for e in p.evidence:
        if e.dimension in skip:      # not reliable enough to assess: never offered to the LLM
            continue
        d = {"id": e.id, "dimension": e.dimension.value, "finding": e.description,
             "excerpt": e.excerpt, "time": _span(e.start, e.end),
             "value": e.value, "unit": e.unit}
        d = {k: v for k, v in d.items() if v is not None}
        d.update(observed=e.observed, uncertain=e.uncertain, human_review=e.human_review)
        ev.append(d)
    sc = {"summary": a.adherence_label.value, "note": a.framing_note,
          "script_ideas": a.n_script_ideas, "spoken_ideas": a.n_spoken_ideas,
          "counts": {k: v for k, v in a.label_counts.items() if v},
          "organisation": a.organisation.value, "reliability": a.reliability.value}
    if p.pitch is not None:
        pc = p.pitch
        sc = {"focus": "pitch", "summary": pc.label, "note": a.framing_note,
              "pitch_note": pc.framing_note,
              "sections": {"total": pc.n_sections, "covered": pc.covered, "partly": pc.partly,
                           "contradicted": pc.contradicted, "not_covered": pc.not_covered,
                           "uncertain": pc.uncertain},
              "section_status": [{"title": s.title, "status": s.status} for s in pc.sections],
              "reliability": a.reliability.value}
    return {
        "title": p.title,
        "script_comparison": sc,
        "ideas": ideas,
        "dimensions": [{"dimension": d.dimension.value, "name": DIMENSION_NAMES[d.dimension],
                        "band": d.band, "band_label": d.band_label,
                        "reliability": d.reliability.value, "calibrated": d.calibrated,
                        "evidence_ids": d.evidence_ids, "notes": d.notes} for d in p.dimensions],
        "evidence": ev,
        "warnings": p.warnings,
        "rubric": p.rubric,
    }


def _insufficient(p: ReportPayload) -> set:
    return {d.dimension for d in p.dimensions if d.reliability == Reliability.INSUFFICIENT}


def citable_ids(p: ReportPayload) -> list[str]:
    skip = _insufficient(p)
    ids = [e.id for e in p.evidence if e.dimension not in skip]
    ids += [m.script_id for m in p.matches if m.script_id]
    return list(dict.fromkeys(ids))


def report_schema(p: ReportPayload) -> dict:
    ids = citable_ids(p)

    def id_list(min_items: int) -> dict:
        if not ids:
            return {"type": "array", "maxItems": 0}
        return {"type": "array", "items": {"enum": ids}, "minItems": min_items, "maxItems": 4}

    text = {"type": "string"}
    item = {"type": "object", "properties": {"text": text, "evidence_ids": id_list(0)},
            "required": ["text", "evidence_ids"]}
    example = {"enum": [""] + example_choices(p)}
    impr = {"type": "object",
            "properties": {"issue": text, "example": example, "why_it_matters": text, "hint": text,
                           "evidence_ids": id_list(1 if ids else 0)},
            "required": ["issue", "example", "why_it_matters", "hint", "evidence_ids"]}
    props = {"headline": text, "script_comparison": item,
             "strengths": {"type": "array", "items": item, "minItems": 0, "maxItems": 3},
             "improvements": {"type": "array", "items": impr, "minItems": 0,
                              "maxItems": p.max_improvements},
             "mini_challenge": text, "encouragement": text}
    return {"type": "object", "properties": props, "required": list(props)}


# --------------------------------------------------------------------------- validation

_PREP_OK = re.compile(r"\bprepared (script|text|speech|version|ideas?)\b", re.I)
BANNED = [
    (r"\bun?prepar\w*|\bprepar\w*", "judgement about preparation"),
    (r"\beffort\w*", "judgement about effort"),
    (r"\bhonest\w*|\bdishonest\w*|\bcheat\w*", "judgement about honesty"),
    (r"\bmemori[sz]\w*|\bby heart\b", "judgement about memorisation"),
    (r"\blazy\b|\bbad speaker\b|\bweak student\b|\bpoor student\b", "insulting label"),
    (r"\bintelligen\w*|\bpersonality\b|\bmotivat\w*|\bconfiden\w*|\bshy\b|\bnervous\b",
     "inference about the person"),
    (r"\baccent\w*|\bnationality\b|\bnative speaker\b", "reference to accent or identity"),
    (r"\bCEFR\b|\b[ABC][12]\b(?! ?:)", "CEFR level"),
    (r"%|\bpercent\b", "percentage / false precision"),
]
_HEDGE = re.compile(r"\b(possible|possibly|may|might|seems?|could|perhaps|likely|unclear)\b", re.I)
_ID = re.compile(r"\b[ESOM]\d+\b")
_NUM = re.compile(r"\d+(?:[.:]\d+)?")


def _norm(t: str) -> str:
    t = t.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[^\w' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _from_sources(text: str, m: re.Match, sources: list[str]) -> bool:
    """True if the banned word sits inside wording copied from the script/transcript/title
    (e.g. the topic "Artificial intelligence"), which is not a judgement by the report."""
    before = text[: m.start()].split()[-2:]
    after = text[m.end():].split()[:2]
    for left in range(len(before), -1, -1):
        for right in range(len(after), -1, -1):
            if left + right < 1:
                continue
            window = _norm(" ".join(before[len(before) - left:] + [m.group(0)] + after[:right]))
            if len(window.split()) >= 2 and any(f" {window} " in f" {s} " for s in sources):
                return True
    return False


def _allowed_numbers(p: ReportPayload, brief: dict) -> set[str]:
    blob = json.dumps(brief, ensure_ascii=False)
    nums = set(_NUM.findall(_ID.sub(" ", blob)))
    for x in list(nums):
        try:
            f = float(x)
        except ValueError:
            continue
        nums.update({str(int(f)), str(round(f)), f"{f:.1f}", f"{f:g}"})
    nums.update(str(n) for n in range(0, 4))  # "one or two", "3 improvements" phrasing
    return nums


def report_texts(r: Report) -> list[tuple[str, str]]:
    out = [("headline", r.headline), ("script_comparison", r.script_comparison.text),
           ("mini_challenge", r.mini_challenge), ("encouragement", r.encouragement)]
    out += [(f"strengths[{i}]", s.text) for i, s in enumerate(r.strengths)]
    for i, m in enumerate(r.improvements):
        out += [(f"improvements[{i}].{k}", getattr(m, k) or "")
                for k in ("issue", "example", "why_it_matters", "hint")]
    if r.joke:
        out.append(("joke", r.joke))
    return out


def validate_report(r: Report, p: ReportPayload, transcript_text: str | None = None) -> list[str]:
    """Return a list of problems; empty = the report is grounded in the payload."""
    errs: list[str] = []
    ids = set(citable_ids(p))
    ev = {e.id: e for e in p.evidence}
    brief = build_brief(p)

    for where, item_ids in ([("script_comparison", r.script_comparison.evidence_ids)]
                            + [(f"strengths[{i}]", s.evidence_ids) for i, s in enumerate(r.strengths)]
                            + [(f"improvements[{i}]", m.evidence_ids)
                               for i, m in enumerate(r.improvements)]):
        bad = [x for x in item_ids if x not in ids]
        if bad:
            errs.append(f"{where}: unknown evidence ids {bad}")

    insufficient = {d.dimension for d in p.dimensions if d.reliability == Reliability.INSUFFICIENT}
    for i, s_ in enumerate(r.strengths):
        cited = [ev[x] for x in s_.evidence_ids if x in ev]
        if cited and all(e.dimension in insufficient for e in cited):
            errs.append(f"strengths[{i}]: cites only {cited[0].dimension.value} evidence, which is "
                        "not reliable enough to assess")
    if len(r.improvements) > p.max_improvements:
        errs.append(f"more than {p.max_improvements} improvements")
    sources = [_norm(transcript_text or "")]
    sources += [_norm(e.excerpt) for e in p.evidence if e.excerpt]
    sources += [_norm(m.spoken_text) for m in p.matches if m.spoken_text]
    wording = sources + [_norm(m.script_text) for m in p.matches if m.script_text]
    wording += [_norm(p.title or "")]
    for i, m in enumerate(r.improvements):
        if not m.evidence_ids and ids:
            errs.append(f"improvements[{i}]: no evidence cited")
        if m.example and not any(_norm(m.example) and _norm(m.example) in s for s in sources if s):
            errs.append(f"improvements[{i}].example is not a verbatim transcript excerpt")
        cited = [ev[x] for x in m.evidence_ids if x in ev]
        own = {_norm(e.excerpt) for e in cited if e.excerpt}
        own |= {_norm(v.spoken_text) for v in p.matches
                if v.script_id in m.evidence_ids and v.spoken_text}
        if m.example and _norm(m.example) not in own:
            errs.append(f"improvements[{i}].example does not come from the evidence it cites")
        if cited and all(e.dimension in insufficient for e in cited):
            errs.append(f"improvements[{i}]: cites only {cited[0].dimension.value} evidence, which "
                        "is not reliable enough to assess")
        if cited and all((not e.observed) or e.uncertain for e in cited) \
                and not _HEDGE.search(m.issue + " " + m.why_it_matters):
            errs.append(f"improvements[{i}]: evidence is uncertain but the issue is not "
                        "phrased as a possible issue")

    allowed = _allowed_numbers(p, brief)
    for where, text in report_texts(r):
        scan = _PREP_OK.sub(" ", text)
        for pat, why in BANNED:
            for hit in re.finditer(pat, scan, flags=0 if "CEFR" in pat else re.I):
                if not _from_sources(scan, hit, wording):
                    errs.append(f"{where}: {why} ('{hit.group(0)}')")
                    break
        if where.endswith((".hint",)) or where in ("mini_challenge", "encouragement", "joke"):
            continue  # instructions ("in 30 seconds"), not claims about the student
        for n in _NUM.findall(_ID.sub(" ", text)):
            if n not in allowed:
                errs.append(f"{where}: number '{n}' is not in the evidence")

    if r.joke and not (p.joke_allowed and p.tone == Tone.PLAYFUL):
        errs.append("joke given although humour is not allowed for this result")
    if r.joke and r.joke not in SAFE_JOKES:
        errs.append("joke is not one of the vetted lines")
    return errs


# --------------------------------------------------------------------------- generation


def limitations(p: ReportPayload) -> list[str]:
    """Deterministic, never LLM-written."""
    out = list(p.warnings)
    for d in p.dimensions:
        name = DIMENSION_NAMES[d.dimension]
        if d.reliability == Reliability.INSUFFICIENT:
            out.append(f"{name}: not enough reliable evidence to assess.")
        elif d.reliability == Reliability.LIMITED:
            out.append(f"{name}: evidence is limited; treat this result with care.")
        if d.dimension == Dimension.PRONUNCIATION and not d.calibrated:
            out.append("Pronunciation is not scored automatically; flagged words need a "
                       "teacher's review.")
    if any(e.uncertain for e in p.evidence):
        out.append("Some findings overlap words the speech recogniser was unsure about.")
    out.append("Bands are a project rubric, not an official proficiency level.")
    return list(dict.fromkeys(out))


def hedge_issue(issue: str, evidence_ids: list[str], p: ReportPayload) -> str:
    """Deterministic: if every cited record is unobserved/uncertain, say "Possible issue"."""
    ev = {e.id: e for e in p.evidence}
    cited = [ev[x] for x in evidence_ids if x in ev]
    if cited and all((not e.observed) or e.uncertain for e in cited) and not _HEDGE.search(issue):
        return "Possible issue: " + issue[:1].lower() + issue[1:]
    return issue


def repair_example(example: str | None, evidence_ids: list[str], p: ReportPayload) -> str | None:
    """Deterministic: the quoted example must belong to the evidence the item cites.
    report-v3 (dev fixtures): all 15 validator errors were examples taken from other
    evidence. Keep the LLM's choice if it belongs, else use the first cited excerpt, else none."""
    ev = {e.id: e for e in p.evidence}
    own = [ev[x].excerpt for x in evidence_ids if x in ev and ev[x].excerpt]
    own += [v.spoken_text for v in p.matches if v.script_id in evidence_ids and v.spoken_text]
    if example and _norm(example) in {_norm(o) for o in own}:
        return example
    return own[0] if own else None


def _to_report(obj: dict, p: ReportPayload, generator_id: str) -> Report:
    impr = [Improvement(issue=hedge_issue(m["issue"], list(m.get("evidence_ids", [])), p),
                        example=repair_example((m.get("example") or "").strip() or None,
                                               list(m.get("evidence_ids", [])), p),
                        why_it_matters=m["why_it_matters"], hint=m["hint"],
                        evidence_ids=list(m.get("evidence_ids", [])))
            for m in obj.get("improvements", [])]
    return Report(
        headline=obj["headline"],
        script_comparison=ReportItem(**obj["script_comparison"]),
        strengths=[ReportItem(**s) for s in obj.get("strengths", [])],
        improvements=impr,  # > 3 fails the Report model -> counted as invalid output
        mini_challenge=obj["mini_challenge"], encouragement=obj["encouragement"],
        joke=pick_joke(p), limitations=limitations(p), generator_id=generator_id)


def generate_report(p: ReportPayload, llm=None, transcript_text: str | None = None,
                    cfg: ReportConfig | None = None) -> tuple[Report, dict]:
    """LLM report with validation + retry; deterministic template on any failure.

    Returns (report, info). ``info`` records attempts, validation errors and timings, and is
    stored with the pipeline result for transparency.
    """
    from psa.llm.providers import LLMUnavailable, parse_json

    cfg = cfg or ReportConfig()
    info: dict = {"attempts": [], "fallback": None}
    if llm is None or not getattr(llm, "is_ready", lambda: False)():
        info["fallback"] = "LLM not used (turned off or not available)"
        return template_report(p), info

    brief = build_brief(p)
    playful = p.tone == Tone.PLAYFUL and p.joke_allowed
    system = REPORT_SYSTEM.format(max_impr=p.max_improvements,
                                  tone_rule=TONE_PLAYFUL if playful else TONE_NEUTRAL)
    base_user = "Evidence (JSON):\n" + json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
    user, schema = base_user, report_schema(p)
    for attempt in range(1 + cfg.retries):
        rec: dict = {"attempt": attempt}
        try:
            resp = llm.chat(system, user, json_schema=schema, max_tokens=cfg.max_tokens)
        except LLMUnavailable as exc:
            info["fallback"] = f"LLM unavailable: {exc}"
            break
        rec.update(seconds=resp.seconds, prompt_tokens=resp.prompt_tokens,
                   completion_tokens=resp.completion_tokens, finish_reason=resp.finish_reason)
        try:
            report = _to_report(parse_json(resp.text), p, f"{llm.model_id}/{REPORT_PROMPT_VERSION}")
            errs = validate_report(report, p, transcript_text)
            rec["valid_json"] = True
        except Exception as exc:  # invalid JSON, missing keys, pydantic errors
            report, errs = None, [f"invalid output: {type(exc).__name__}: {str(exc)[:200]}"]
            rec["valid_json"] = False
        rec["errors"] = errs
        info["attempts"].append(rec)
        if report is not None and not errs:
            return report, info
        user = (base_user + "\n\nYour previous answer had these problems. Fix all of them:\n- "
                + "\n- ".join(errs))
    info["fallback"] = info["fallback"] or "validation failed after retries"
    return template_report(p), info


def template_report(p: ReportPayload) -> Report:
    """Deterministic report built only from the payload. Always valid; humour only via pick_joke."""
    a = p.adherence
    c = a.label_counts
    n = a.n_script_ideas
    eq = [m for m in p.matches if m.script_id and m.label == MatchLabel.EQUIVALENT]
    missing = [m for m in p.matches if m.script_id and m.label == MatchLabel.NOT_DETECTED]
    contra = [m for m in p.matches if m.script_id and m.label == MatchLabel.CONTRADICTION]

    parts = [f"{c.get('equivalent', 0)} of {n} script ideas were clearly communicated"]
    if c.get("partial"):
        parts.append(f"{c['partial']} partly")
    if c.get("not_detected"):
        parts.append(f"{c['not_detected']} not detected")
    if c.get("uncertain"):
        parts.append(f"{c['uncertain']} could not be checked reliably")
    sc_text = ", ".join(parts) + "."
    if contra:
        k = len(contra)
        sc_text += (f" {k} spoken statement{'s seem' if k != 1 else ' seems'} to differ in "
                    "meaning from the script.")
    if a.additional_count:
        k = a.additional_count
        sc_text += f" You also added {k} idea{'s' if k != 1 else ''} of your own."
    if a.organisation.value != "not assessable":
        sc_text += f" The order of ideas was {a.organisation.value}."
    script_comparison = ReportItem(text=f"{a.adherence_label.value}. {sc_text}",
                                   evidence_ids=[m.script_id for m in (missing + contra)][:4])
    if p.pitch is not None:      # pitch mode: sections, not missing details
        pc = p.pitch
        bits = [f"Your pitch covered {pc.covered} of the {pc.n_sections} sections of your presentation"]
        if pc.partly:
            bits.append(f"{pc.partly} partly")
        if pc.uncertain:
            bits.append(f"{pc.uncertain} could not be checked reliably")
        txt = ", ".join(bits) + "."
        done = [s.title for s in pc.sections if s.status == "covered"][:3]
        if done:
            txt += " Covered: " + "; ".join(done) + "."
        if pc.contradicted:
            k = pc.contradicted
            txt += (f" In {k} section{'s' if k != 1 else ''}, a statement seems to differ in "
                    "meaning from the script.")
        ids = [i for s in pc.sections if s.status in ("covered", "contradicted")
               for i in s.matched_ids][:4]
        script_comparison = ReportItem(text=f"{pc.label}. {txt}", evidence_ids=ids)

    strengths: list[ReportItem] = []
    if eq:
        strengths.append(ReportItem(text="You communicated these script ideas clearly: "
                                    + "; ".join(f'"{m.script_text}"' for m in eq[:2]) + ".",
                                    evidence_ids=[m.script_id for m in eq[:4]]))
    for d in sorted(p.dimensions, key=lambda d: -(d.band or 0)):
        if d.band and d.band >= 3 and d.reliability == Reliability.SUFFICIENT and len(strengths) < 3:
            strengths.append(ReportItem(
                text=f"{DIMENSION_NAMES[d.dimension]}: {d.band_label or f'band {d.band}'}.",
                evidence_ids=d.evidence_ids[:4]))

    improvements: list[Improvement] = []
    if missing or contra:
        ids = [m.script_id for m in (contra + missing)][:4]
        improvements.append(Improvement(
            issue=("Some script ideas were not detected in the recording"
                   + (", and some statements seem to differ from the script" if contra else "")
                   + ", for example: " + "; ".join(f'"{m.script_text}"'
                                                   for m in (contra + missing)[:2]) + "."),
            example=None, why_it_matters="Listeners only receive the ideas you say aloud.",
            hint="Before you speak, list your key points on a card and tick each one as you go.",
            evidence_ids=ids))
    ev = {e.id: e for e in p.evidence}
    weak = sorted((d for d in p.dimensions if d.band is not None and d.band <= 2
                   and d.reliability != Reliability.INSUFFICIENT and d.evidence_ids),
                  key=lambda d: d.band)
    for d in weak:
        if len(improvements) >= p.max_improvements:
            break
        cited = [ev[i] for i in d.evidence_ids if i in ev]
        example = next((e.excerpt for e in cited if e.excerpt and e.observed and not e.uncertain),
                       None)
        hedge = "" if any(e.observed and not e.uncertain for e in cited) else "Possible issue: "
        why, hint = DIMENSION_HINTS[d.dimension]
        improvements.append(Improvement(
            issue=f"{hedge}{DIMENSION_NAMES[d.dimension]} could be improved"
                  + (f" ({d.band_label})." if d.band_label else "."),
            example=example, why_it_matters=why, hint=hint, evidence_ids=d.evidence_ids[:4]))

    first = next((d for d in weak), None)
    challenge = (DIMENSION_CHALLENGES[first.dimension] if first else
                 "Explain your main idea and one supporting point in your own words, "
                 "without looking at your notes.")
    return Report(
        headline="Here is your presentation feedback.",
        script_comparison=script_comparison, strengths=strengths[:3],
        improvements=improvements[: p.max_improvements], mini_challenge=challenge,
        encouragement="Keep practising: each presentation is a chance to make your ideas clearer.",
        joke=pick_joke(p), limitations=limitations(p), generator_id="template/v1")


# --------------------------------------------------------------------------- rendering


def render_markdown(r: Report, p: ReportPayload) -> str:
    def cite(ids: list[str]) -> str:
        return f" <sub>({', '.join(ids)})</sub>" if ids else ""

    lines = ["# Your Presentation Report", "", f"**{r.headline}**", "",
             f"**Script comparison:** {r.script_comparison.text}{cite(r.script_comparison.evidence_ids)}",
             "", f"*{ADHERENCE_FRAMING_NOTE}*", ""]
    if p.pitch is not None:
        lines[-1:] = [f"*{p.pitch.framing_note}*", ""]
    lines += ["## What went well", ""]
    lines += [f"- {s.text}{cite(s.evidence_ids)}" for s in r.strengths] or \
             ["- Not enough reliable evidence to name specific strengths this time."]
    lines += ["", "## Your next improvements", ""]
    if r.improvements:
        for m in r.improvements:
            lines.append(f"- **{m.issue}**{cite(m.evidence_ids)}")
            if m.example:
                lines.append(f"  - Example from your talk: \"{m.example}\"")
            lines.append(f"  - Why it matters: {m.why_it_matters}")
            lines.append(f"  - Try this: {m.hint}")
    else:
        lines.append("- No priority improvement was found in the available evidence.")
    lines += ["", f"**Mini challenge:** {r.mini_challenge}", "", f"**{r.encouragement}**"]
    if r.joke:
        lines += ["", f"_{r.joke}_"]
    if p.dimensions:
        lines += ["", "## Speaking profile", "", "| Dimension | Band (1-4) | Reliability |",
                  "|---|---|---|"]
        for d in p.dimensions:
            band = (f"{d.band} - {d.band_label}" if d.band_label else str(d.band)) \
                if d.band is not None else "not assessed"
            lines.append(f"| {DIMENSION_NAMES[d.dimension]} | {band} | {d.reliability.value} |")
    if r.limitations:
        lines += ["", "## Limitations", ""] + [f"- {x}" for x in r.limitations]
    lines += ["", f"<sub>Report generated by {r.generator_id}.</sub>"]
    return "\n".join(lines)
