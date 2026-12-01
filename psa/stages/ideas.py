"""Stages 3-4: idea-unit extraction (same procedure for script and transcript).

Granularity rule (docs/annotation_guidelines.md): one unit = one proposition with
its own predicate. Coordinated clauses are split; coordinated noun phrases
("teachers and classmates") are not. Procedural lines ("Good morning",
"Thank you") get weight 0 and never count as ideas.

The rule-based extractor is the transparent baseline. ``LLMIdeaExtractor`` in
psa.llm.tasks is the experimental alternative; both return the same type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from collections import Counter

from psa.schemas import IdeaType, IdeaUnit, Transcript
from psa.stages.structure import analyse_structure

_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "prof.", "e.g.", "i.e.", "etc.", "vs.", "st.", "no."}
# "because" is not a split point either: a reason belongs to its claim (annotation rule;
# dev spoken unit recall 0.967 -> 1.0, dev text-path macro-F1 unchanged 0.720, 2026-11-23)
_STRONG_CONJ = {"but", "although", "though", "whereas", "however", "yet", "while"}
# "and" is NOT a split point (correction plan Phase 1, 2026-11-23): it joins noun lists and
# shared-verb phrases far more often than full clauses ("between eight | and ten hours",
# "NISAR, Sentinel-1 and | SWOT data"); dev text-path macro-F1 was the same without it
# (0.720 vs 0.717). "so" still splits after a comma ("..., so we ...").
_WEAK_CONJ = {"so"}
_END = re.compile(r"[.?!]+[\"')\]]*$")

_PROCEDURAL = re.compile(
    # only a bare thanks is procedural: "Thanks to social networks, we ..." is an idea
    r"^(thank(s| you)( (so|very) much)?( (all|everyone|everybody))?"
    r"( for (listening|your attention|watching|coming))?[.!]?|any questions\??|"
    r"good (morning|afternoon|evening)\b.*|"
    r"hello( everyone| everybody)?\b.*|hi( everyone| everybody)?\b.*|my name is\b.*|"
    r"(ok(ay)?|so|right|well)[.,!]?)$",
    re.I,
)
_TYPE_RULES: list[tuple[IdeaType, re.Pattern]] = [
    (IdeaType.CONCLUSION, re.compile(r"^(in conclusion|to (sum|conclude)|overall|to summari[sz]e|in summary|finally)\b", re.I)),
    (IdeaType.EXAMPLE, re.compile(r"\b(for (example|instance)|such as|e\.g\.)\b", re.I)),
    (IdeaType.LIMITATION, re.compile(r"^(however|but|although|on the other hand|unfortunately|nevertheless)\b|\b(may|might|could) (reduce|decrease|limit)\b", re.I)),
    (IdeaType.INTRODUCTION, re.compile(r"^(today|in this (presentation|talk)|i (am|'m) going to (talk|present|explain)|i will (talk|present|explain))\b", re.I)),
]


def norm(tok: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", tok.lower())


@dataclass
class _Tok:
    text: str
    word_index: int | None = None  # index into Transcript.words (spoken only)
    start: float | None = None
    end: float | None = None
    prob: float | None = None


def _split_sentences(toks: list[_Tok], max_len: int = 35,
                     written: bool = False) -> list[list[_Tok]]:
    sents, cur = [], []
    for t in toks:
        cur.append(t)
        if _END.search(t.text) and t.text.lower() not in _ABBREV:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    out: list[list[_Tok]] = []
    for s in sents:  # unpunctuated ASR output: break overly long runs at the longest pause
        out.extend(_break_written(s, max_len) if written else _break_long(s, max_len))
    return out


def _break_written(s: list[_Tok], max_len: int, min_part: int = 8) -> list[list[_Tok]]:
    """A long WRITTEN sentence is cut only at the comma nearest its middle, when both parts
    keep >= min_part tokens; otherwise it stays whole. (Cutting at the middle token, as for
    unpunctuated speech, split "using NISAR, Sentinel-1 and | SWOT data" on 2026-11-23.)"""
    if len(s) <= max_len:
        return [s]
    commas = [i + 1 for i, t in enumerate(s[:-1]) if t.text.endswith((",", ";", ":"))
              and min_part <= i + 1 <= len(s) - min_part]
    if not commas:
        return [s]
    cut = min(commas, key=lambda i: abs(i - len(s) / 2))
    return _break_written(s[:cut], max_len) + _break_written(s[cut:], max_len)


def _break_long(s: list[_Tok], max_len: int) -> list[list[_Tok]]:
    if len(s) <= max_len:
        return [s]
    best, best_gap = len(s) // 2, -1.0
    for i in range(8, len(s) - 8):
        a, b = s[i - 1], s[i]
        gap = (b.start - a.end) if (a.end is not None and b.start is not None) else -1.0
        if gap > best_gap:
            best, best_gap = i, gap
    return _break_long(s[:best], max_len) + _break_long(s[best:], max_len)


def _split_clauses(sent: list[_Tok], min_len: int = 3) -> list[list[_Tok]]:
    cuts: list[int] = []
    last = 0
    for i, t in enumerate(sent):
        w = norm(t.text)
        if t.text.endswith(";") and i + 1 - last >= min_len and len(sent) - (i + 1) >= min_len:
            cuts.append(i + 1)
            last = i + 1
            continue
        if i == 0 or (w not in _STRONG_CONJ and w not in _WEAK_CONJ):
            continue
        prev_comma = sent[i - 1].text.endswith(",")
        if w == "so" and not prev_comma:
            continue  # "so much", "so that" ...
        left = i - last
        right = len(sent) - (i + 1)
        if left >= min_len and right >= min_len:
            cuts.append(i)
            last = i
    parts, prev = [], 0
    for c in cuts:
        parts.append(sent[prev:c])
        prev = c
    parts.append(sent[prev:])
    return [p for p in parts if p]


def _clean_unit_text(toks: list[_Tok]) -> str:
    text = " ".join(t.text for t in toks).strip()
    # a leading "and"/"so" carries no meaning; "but" signals a limitation, keep it
    text = re.sub(r"^(and|so),?\s+", "", text, flags=re.I)
    return text.strip(" ,;")


def _idea_type(text: str, pos_in_para: int) -> IdeaType:
    if _PROCEDURAL.match(text.strip()):
        return IdeaType.PROCEDURAL
    for typ, pat in _TYPE_RULES:
        if pat.search(text):
            return typ
    return IdeaType.MAIN_CLAIM if pos_in_para == 0 else IdeaType.SUPPORTING


def _units_from_tokens(paragraphs: list[list[_Tok]], source: str, prefix: str,
                       written: bool = False) -> list[IdeaUnit]:
    units: list[IdeaUnit] = []
    sent_idx = 0
    for para in paragraphs:
        pos_in_para = 0
        for sent in _split_sentences(para, written=written):
            sent_text = " ".join(t.text for t in sent)
            for clause in _split_clauses(sent):
                text = _clean_unit_text(clause)
                if not re.search(r"[A-Za-z]", text):
                    continue
                typ = _idea_type(text, pos_in_para)
                probs = [t.prob for t in clause if t.prob is not None]
                starts = [t.start for t in clause if t.start is not None]
                ends = [t.end for t in clause if t.end is not None]
                units.append(IdeaUnit(
                    id=f"{prefix}{len(units) + 1}", source=source, text=text, idea_type=typ,
                    position=len(units), sentence_index=sent_idx, sentence_text=sent_text,
                    weight=0.0 if typ == IdeaType.PROCEDURAL else 1.0,
                    start=min(starts) if starts else None, end=max(ends) if ends else None,
                    min_raw_probability=min(probs) if probs else None,
                ))
                if typ != IdeaType.PROCEDURAL:
                    pos_in_para += 1
            sent_idx += 1
    return units


class RuleBasedIdeaExtractor:
    model_id = "rule-based-clauses-v1+structure"

    def __init__(self):
        self.last_structure: dict = {}

    def from_script(self, paragraphs: list[str]) -> list[IdeaUnit]:
        """Idea units of a script. Structured documents (headings, bullet lists, table
        rows) are analysed first (psa.stages.structure): headings and table rows become
        weight-0 units (shown, never counted), bullet runs one idea each, and every unit
        gets its section. A prose script gives exactly the units it gave before."""
        blocks, titles, structured = analyse_structure(paragraphs)
        self.last_structure = {"structured": structured, "sections": titles,
                               "counts": dict(Counter(b.kind for b in blocks))}
        units: list[IdeaUnit] = []
        sent = 0
        for b in blocks:
            if b.weight == 0 or b.kind == "table_row":     # one unit, never split
                typ = IdeaType.TABLE_ROW if b.kind == "table_row" else IdeaType.HEADING
                units.append(IdeaUnit(id="", source="script", text=b.text, idea_type=typ,
                                      position=0, sentence_index=sent, sentence_text=b.text,
                                      weight=b.weight, section=b.section))
                sent += 1
                continue
            part = _units_from_tokens([[_Tok(t) for t in b.text.split()]], "script", "S",
                                      written=True)
            for u in part:
                u.sentence_index += sent
                u.section = b.section
            if part:
                sent = max(u.sentence_index for u in part) + 1
            units.extend(part)
        for i, u in enumerate(units):
            u.id, u.position = f"S{i + 1}", i
        return units

    def from_transcript(self, transcript: Transcript) -> list[IdeaUnit]:
        toks = [_Tok(w.text, i, w.start, w.end, w.raw_probability)
                for i, w in enumerate(transcript.words) if not w.is_filler]
        # drop immediate stutters ("I I think") from idea text; fluency keeps them
        dedup: list[_Tok] = []
        for t in toks:
            if dedup and norm(dedup[-1].text) == norm(t.text) and not _END.search(dedup[-1].text):
                continue
            dedup.append(t)
        return _units_from_tokens([dedup], "speech", "O")

    def from_text(self, text: str, source: str = "speech", prefix: str = "O") -> list[IdeaUnit]:
        """Spoken text without timestamps (oracle-transcript evaluation)."""
        return _units_from_tokens([[_Tok(t) for t in text.split()]], source, prefix)
