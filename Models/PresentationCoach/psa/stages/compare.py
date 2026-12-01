"""Stage 5: semantic comparison = embedding retrieval + pair verification.

Verifiers (all return the same ``Verdict``), matching spec 13.4 comparisons:
- ``LexicalVerifier``   : exact word-overlap baseline
- ``EmbeddingVerifier`` : embedding-similarity baseline
- ``NLIVerifier``       : cross-encoder NLI (bidirectional entailment + contradiction)
- ``CascadeVerifier``    : NLI decides confident cases; ambiguous script units go to
                          one local-LLM call each (``psa.llm.tasks.LLMJudge``)
- ``psa.llm.tasks.LLMVerifier`` : LLM judge on every script unit (no NLI)

Direction matters. If the spoken unit entails the script unit, the script idea
was communicated (EQUIVALENT). If only the script entails the spoken unit, the
student said less than the script (PARTIAL).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

import numpy as np

from psa.config import MatchingConfig
from psa.schemas import IdeaUnit, MatchLabel, MatchResult

_STOP = set("""a an the and or but so to of in on at for from with by is are was were be been
being it its this that these those they them their there you your we our i my me he she his her
can could may might will would should do does did not no as if than then just very really also
much many more most some any all about into up out over such""".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in _STOP and len(w) > 1}


def jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y) if x | y else 0.0


@dataclass
class Verdict:
    label: MatchLabel | None          # None = no relation found
    strength: float                   # ranking score among candidates (higher = better)
    scores: dict[str, float] = field(default_factory=dict)
    rationale: str = ""


class Verifier(Protocol):
    model_id: str

    def verify(self, pairs: list[tuple[str, str, float]]) -> list[Verdict]:
        """pairs = (script_text, spoken_text, cosine_similarity).

        Pairs for the same script unit are contiguous. A verifier may also define
        ``set_context(script_texts, topic)``; the comparator calls it before ``verify``.
        """


@dataclass
class JudgeDecision:
    """One LLM judgement for one script unit over its retrieved candidates."""

    label: MatchLabel                 # EQUIVALENT | PARTIAL | CONTRADICTION | NOT_DETECTED
    candidate: int | None             # 0-based index into the candidates passed in
    reason: str = ""
    seconds: float = 0.0
    cached: bool = False


class Judge(Protocol):
    model_id: str

    def set_context(self, script_texts: list[str], topic: str | None) -> None: ...

    def judge(self, script_text: str, candidates: list[str]) -> JudgeDecision | None:
        """None = the judge failed (invalid output, model missing)."""


def group_by_script(pairs: list[tuple[str, str, float]]) -> list[list[int]]:
    """Indices of contiguous pairs that share a script text."""
    groups: list[list[int]] = []
    for n, (s, _, _) in enumerate(pairs):
        if groups and pairs[groups[-1][0]][0] == s:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


_JUDGE_STRENGTH = {MatchLabel.EQUIVALENT: 3.0, MatchLabel.PARTIAL: 1.5,
                   MatchLabel.CONTRADICTION: 0.6}


def verdicts_from_judge(group: list[int], pairs, decision: JudgeDecision,
                        scores: list[dict] | None) -> dict[int, Verdict]:
    """Turn one judgement into a verdict for the chosen pair (others stay 'no relation')."""
    out: dict[int, Verdict] = {}
    if (decision.label in _JUDGE_STRENGTH and decision.candidate is not None
            and 0 <= decision.candidate < len(group)):
        n = group[decision.candidate]
        sc = dict(scores[n]) if scores else {"cosine": round(pairs[n][2], 3)}
        sc["llm_judged"] = 1.0
        out[n] = Verdict(decision.label, _JUDGE_STRENGTH[decision.label] + pairs[n][2], sc,
                         decision.reason)
    return out


@lru_cache(maxsize=3)
def load_embedder(model_id: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, device="cpu")


@lru_cache(maxsize=2)
def load_cross_encoder(model_id: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_id, device="cpu")


class LexicalVerifier:
    model_id = "lexical-jaccard"

    def __init__(self, eq: float = 0.5, partial: float = 0.25):
        self.eq, self.partial = eq, partial

    def verify(self, pairs):
        out = []
        for s, o, _ in pairs:
            j = jaccard(s, o)
            lab = (MatchLabel.EQUIVALENT if j >= self.eq else
                   MatchLabel.PARTIAL if j >= self.partial else None)
            out.append(Verdict(lab, j, {"jaccard": round(j, 3)}))
        return out


class EmbeddingVerifier:
    def __init__(self, cfg: MatchingConfig):
        self.cfg = cfg
        self.model_id = f"embedding-threshold({cfg.embedding_model})"

    def verify(self, pairs):
        out = []
        for _, _, sim in pairs:
            lab = (MatchLabel.EQUIVALENT if sim >= self.cfg.equivalent_similarity else
                   MatchLabel.PARTIAL if sim >= self.cfg.partial_similarity else None)
            out.append(Verdict(lab, sim, {"cosine": round(sim, 3)}))
        return out


def _contradiction_gate(script_text: str, spoken_text: str, sim: float, c: MatchingConfig) -> bool:
    """A contradiction must be about the same thing: cosine >= contradiction_min_similarity,
    or cosine >= contradiction_anchor_similarity with >= contradiction_anchor_words shared
    content words (NLI alone calls some unrelated pairs contradictory). With
    contradiction_needs_cue it must also show an explicit contrast (psa.stages.contrast)."""
    if sim < c.contradiction_min_similarity and not (
            c.contradiction_anchor_words > 0 and sim >= c.contradiction_anchor_similarity
            and len(content_words(script_text) & content_words(spoken_text)) >= c.contradiction_anchor_words):
        return False
    if c.contradiction_needs_cue:
        # Phase 3 (M3): NLI alone over-reads intensity and wording changes; an explicit
        # contrast (negation on shared content, an opposite pair, different numbers) is required
        from psa.stages.contrast import contrast_cues

        return bool(contrast_cues(script_text, spoken_text))
    return True


_SPOKEN_CUT = re.compile(r"(?<=[.!?;:,])\s+|\s+[-–—]\s+")
_SCRIPT_CUT = re.compile(r"(?<=[;:,])\s+|\s+(?:and|but|while|whereas)\s+|(?<=[.!?])\s+")
_LEAD_CONNECTOR = re.compile(r"^(?:and|but|so|or|then|also)\s+", re.I)


def text_pieces(text: str, spoken: bool, min_words: int) -> list[str]:
    """Sub-parts of a sentence for the clause-piece check (Phase 2, M2).

    Spoken side: cut at , ; : sentence ends and dashes, so the extra details a speaker adds
    ("An automatic alert fires on 22 June, with no sensor on the ground") fall away. Script
    side: cut at , ; : and clause conjunctions (and/but/while/whereas), so one clause of a
    two-clause idea can be matched. Pieces with fewer than ``min_words`` content words are
    dropped (list items such as "fields" carry no proposition); the whole text is never a piece.
    """
    cut = _SPOKEN_CUT if spoken else _SCRIPT_CUT
    whole = text.strip()
    out = []
    for p in cut.split(whole):
        p = _LEAD_CONNECTOR.sub("", p.strip().strip(",;:").strip())
        if p and p != whole and len(content_words(p)) >= min_words:
            out.append(p)
    return list(dict.fromkeys(out))


class NLIVerifier:
    def __init__(self, cfg: MatchingConfig):
        self.cfg = cfg
        self.model_id = cfg.nli_model
        self._cache: dict[tuple[str, str], dict[str, float]] = {}

    def _probs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        todo = list(dict.fromkeys(p for p in pairs if p not in self._cache))
        if todo:
            ce = load_cross_encoder(self.cfg.nli_model)
            logits = np.asarray(ce.predict(todo, batch_size=16, show_progress_bar=False))
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            id2label = {int(k): v.lower() for k, v in ce.model.config.id2label.items()}
            for pair, row in zip(todo, p):
                self._cache[pair] = {id2label[i]: float(row[i]) for i in range(row.size)}
        return [self._cache[p] for p in pairs]

    def verify(self, pairs):
        if not pairs:
            return []
        fwd = self._probs([(o, s) for s, o, _ in pairs])   # spoken  => script ?
        bwd = self._probs([(s, o) for s, o, _ in pairs])   # script  => spoken ?
        out = []
        c = self.cfg
        for (s, o, sim), f, b in zip(pairs, fwd, bwd):
            ef, eb = f.get("entailment", 0.0), b.get("entailment", 0.0)
            contra = max(f.get("contradiction", 0.0), b.get("contradiction", 0.0))
            scores = {"entail_spoken_to_script": round(ef, 3),
                      "entail_script_to_spoken": round(eb, 3),
                      "contradiction": round(contra, 3), "cosine": round(sim, 3)}
            if contra >= c.contradiction_threshold and _contradiction_gate(s, o, sim, c):
                out.append(Verdict(MatchLabel.CONTRADICTION, 0.5 + 0.1 * contra, scores,
                                   "The spoken statement appears to conflict with the script."))
            elif ef >= c.entail_threshold:
                out.append(Verdict(MatchLabel.EQUIVALENT, 2.0 + ef + sim, scores,
                                   "The spoken unit expresses the script idea."))
            elif eb >= c.entail_threshold:
                # script => spoken but not back: the spoken unit says less than the script idea
                out.append(Verdict(MatchLabel.PARTIAL, 1.0 + max(eb, sim), scores,
                                   "Only part of the script idea was expressed."))
            elif sim >= c.partial_similarity:
                # similar wording, but NLI finds no entailment either way: we cannot tell
                if c.ambiguous_label == "partial":
                    out.append(Verdict(MatchLabel.PARTIAL, 1.0 + sim, scores,
                                       "Only part of the script idea was expressed."))
                else:
                    out.append(Verdict(MatchLabel.UNCERTAIN, sim, scores,
                                       "A similar passage exists, but the system cannot tell "
                                       "whether it expresses this idea."))
            else:
                out.append(Verdict(None, sim, scores))
        return self._piece_partials(pairs, out) if c.piece_check else out

    def _piece_partials(self, pairs, out: list[Verdict]) -> list[Verdict]:
        """Clause-piece check: a shorter, reworded spoken passage with extra details entails
        neither way as a whole, so NLI is also run on its pieces (and on the script idea's
        clauses). Only pairs without a whole-sentence decision (no relation / uncertain) can
        change, and only to PARTIAL; a piece pair NLI reads as contradictory is skipped."""
        c = self.cfg
        jobs: dict[int, list[tuple[str, str, str]]] = {}
        for n, ((s, o, sim), v) in enumerate(zip(pairs, out)):
            if v.label not in (None, MatchLabel.UNCERTAIN) or sim < c.piece_min_similarity:
                continue
            js = [(s, p, "script_to_spoken_piece") for p in text_pieces(o, True, c.piece_min_words)]
            js += [(o, q, "spoken_to_script_clause") for q in text_pieces(s, False, c.piece_min_words)]
            if js:
                jobs[n] = js
        flat = [(prem, hyp) for js in jobs.values() for prem, hyp, _ in js]
        probs = iter(self._probs(flat)) if flat else iter(())
        result = list(out)
        for n, js in jobs.items():
            best, kind, piece = 0.0, "", ""
            for (_, hyp, k), p in zip(js, [next(probs) for _ in js]):
                if p.get("contradiction", 0.0) >= c.contradiction_threshold:
                    continue
                if p.get("entailment", 0.0) > best:
                    best, kind, piece = p["entailment"], k, hyp
            if best >= c.entail_threshold:
                v, sim = out[n], pairs[n][2]
                why = (f"Only part of the script idea was expressed: the spoken part \"{piece}\" "
                       "is contained in it." if kind == "script_to_spoken_piece" else
                       f"Only part of the script idea was expressed (its part \"{piece}\").")
                result[n] = Verdict(MatchLabel.PARTIAL, 0.9 + sim,
                                    {**v.scores, f"piece_entail_{kind}": round(best, 3)}, why)
        return result


class CascadeVerifier:
    """NLI first; the LLM only sees script units NLI cannot decide.

    Per script unit (all its candidates together):
    - confident: spoken=>script entailment >= entail_threshold -> EQUIVALENT, or
      contradiction >= contradiction_threshold (and cosine >= contradiction_min_similarity) -> CONTRADICTION.
      Decided by NLI, no LLM call.
    - ambiguous: no confident candidate, but some candidate has one-directional
      script=>spoken entailment (the student said less, or dropped a minor detail) or
      cosine >= llm_min_similarity (hedged / reframed paraphrase that NLI calls neutral).
      -> one LLM call with every candidate; no LLM or LLM failure -> ``cascade_fallback``.
    - otherwise: no relation (NOT_DETECTED / UNCERTAIN is decided by the comparator).
    """

    def __init__(self, cfg: MatchingConfig, judge: "Judge | None" = None,
                 nli: NLIVerifier | None = None):
        self.cfg = cfg
        self.nli = nli or NLIVerifier(cfg)
        self.nli.cfg = cfg
        self.judge = judge
        self.model_id = f"cascade({cfg.nli_model}" + (f" + {judge.model_id})" if judge else ")")
        self.stats = {"units": 0, "nli_decided": 0, "llm_calls": 0, "llm_failed": 0, "fallback": 0}

    def set_context(self, script_texts: list[str], topic: str | None) -> None:
        if self.judge is not None:
            self.judge.set_context(script_texts, topic)

    def verify(self, pairs):
        if not pairs:
            return []
        c = self.cfg
        fwd = self.nli._probs([(o, s) for s, o, _ in pairs])
        bwd = self.nli._probs([(s, o) for s, o, _ in pairs])
        scores, confident, ambiguous = [], {}, set()
        for n, ((s, o, sim), f, b) in enumerate(zip(pairs, fwd, bwd)):
            ef, eb = f.get("entailment", 0.0), b.get("entailment", 0.0)
            contra = max(f.get("contradiction", 0.0), b.get("contradiction", 0.0))
            scores.append({"entail_spoken_to_script": round(ef, 3),
                           "entail_script_to_spoken": round(eb, 3),
                           "contradiction": round(contra, 3), "cosine": round(sim, 3)})
            if ef >= c.entail_threshold:
                confident[n] = Verdict(MatchLabel.EQUIVALENT, 2.0 + ef + sim, scores[n],
                                       "The spoken unit expresses the script idea.")
            elif contra >= c.contradiction_threshold and _contradiction_gate(s, o, sim, c):
                confident[n] = Verdict(MatchLabel.CONTRADICTION, 0.5 + 0.1 * contra, scores[n],
                                       "The spoken statement appears to conflict with the script.")
            elif eb >= c.entail_threshold or sim >= c.llm_min_similarity:
                ambiguous.add(n)

        out: list[Verdict] = [Verdict(None, p[2], scores[n]) for n, p in enumerate(pairs)]
        for group in group_by_script(pairs):
            self.stats["units"] += 1
            if any(n in confident for n in group):
                self.stats["nli_decided"] += 1
                for n in group:
                    if n in confident:
                        out[n] = confident[n]
                continue
            if not any(n in ambiguous for n in group):
                continue
            decision = None
            if self.judge is not None:
                self.stats["llm_calls"] += 1
                decision = self.judge.judge(pairs[group[0]][0], [pairs[n][1] for n in group])
                if decision is None:
                    self.stats["llm_failed"] += 1
            if decision is not None:
                for n, v in verdicts_from_judge(group, pairs, decision, scores).items():
                    out[n] = v
                continue
            self.stats["fallback"] += 1
            n = max((n for n in group if n in ambiguous), key=lambda n: pairs[n][2])
            if c.cascade_fallback == "partial":
                out[n] = Verdict(MatchLabel.PARTIAL, 1.0 + pairs[n][2], scores[n],
                                 "Only part of the script idea may have been expressed.")
            else:
                out[n] = Verdict(MatchLabel.UNCERTAIN, pairs[n][2], scores[n],
                                 "A related passage exists, but the automatic checks could not "
                                 "decide whether it expresses the script idea.")
        return out


_LEAD_PRONOUN = re.compile(
    r"^((?:however|but|also|and|so|yet|still|moreover|furthermore|in addition|unfortunately|"
    r"of course|on the other hand|at the same time)\s*,?\s+)?(it)\b(?!\s+(?:is|was)\s+(?:important|true|clear|possible|necessary|hard|easy|difficult)\b)",
    re.I)


def resolve_pronoun(text: str, topic: str | None) -> str:
    """'However, it may reduce X' + topic 'Online learning' -> 'However, online learning may
    reduce X'. Only a leading 'it'/'this' is replaced, and not the dummy subject
    ('it is important to ...'). Used for matching only; displayed text is unchanged."""
    if not topic or not topic.strip():
        return text
    m = _LEAD_PRONOUN.match(text.strip())
    if not m:
        return text
    t = topic.strip().rstrip(".")
    lead = m.group(1) or ""
    t = t if not lead else t[0].lower() + t[1:]
    return text.strip()[: m.start(2)] + t + text.strip()[m.end(2):]


_PRIORITY = {MatchLabel.EQUIVALENT: 3, MatchLabel.PARTIAL: 2, MatchLabel.CONTRADICTION: 1,
             MatchLabel.UNCERTAIN: 0}
_EMB_CACHE: dict[str, dict[str, np.ndarray]] = {}


class SemanticComparator:
    def __init__(self, cfg: MatchingConfig | None = None, verifier: Verifier | None = None,
                 low_word_prob: float = 0.5):
        self.cfg = cfg or MatchingConfig()
        self.low_word_prob = low_word_prob
        if verifier is None:
            # "cascade" without a judge = NLI + honest UNCERTAIN fallback; the pipeline
            # passes a CascadeVerifier with an LLMJudge when a local model is available.
            verifier = {"nli": NLIVerifier, "none": EmbeddingVerifier,
                        "cascade": CascadeVerifier}.get(self.cfg.verifier, NLIVerifier)(self.cfg)
        self.verifier = verifier

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1))
        key = self.cfg.embedding_model
        cache = _EMB_CACHE.setdefault(key, {})
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        if todo:
            m = load_embedder(key)
            vecs = m.encode(todo, normalize_embeddings=True, show_progress_bar=False)
            cache.update(zip(todo, np.asarray(vecs)))
        return np.stack([cache[t] for t in texts])

    def _pronoun_contradictions(self, S, items, cand, verdicts, topic):
        """Contradiction-only second reading with a leading 'it' resolved to the topic.
        NLI cannot resolve 'However, it may reduce X', so it called "online learning
        increases X" neutral. Feeding the resolved text to every decision inflated
        topic overlap and created false partial matches (dev/test, 2026-11-22). So the
        resolved reading may only turn a pair into CONTRADICTION; nothing else changes."""
        if not (topic and self.cfg.resolve_pronouns_with_topic and cand):
            return verdicts
        s_r = [resolve_pronoun(u.text, topic) for u in S]
        it_r = [resolve_pronoun(t, topic) for _, t in items]
        todo = [n for n, (i, k) in enumerate(cand) if s_r[i] != S[i].text or it_r[k] != items[k][1]]
        if not todo:
            return verdicts
        es, eo = self._embed([s_r[cand[n][0]] for n in todo]), self._embed([it_r[cand[n][1]] for n in todo])
        sims = (es * eo).sum(axis=1)
        second = self.verifier.verify([(s_r[cand[n][0]], it_r[cand[n][1]], float(x))
                                       for n, x in zip(todo, sims)])
        out = list(verdicts)
        if self.cfg.contradiction_needs_cue:
            # the contrast cue is read on the ORIGINAL sentences: the inserted topic words
            # ("CampusLoop recycling app ...") are not something the speaker contrasted
            # (pitch dev p02: a false contradiction through a shared topic word, 2026-11-23)
            from psa.stages.contrast import contrast_cues

            second = [v if v.label != MatchLabel.CONTRADICTION
                      or contrast_cues(S[cand[n][0]].text, items[cand[n][1]][1])
                      else Verdict(None, v.strength, v.scores) for n, v in zip(todo, second)]
        for n, v in zip(todo, second):
            if v.label == MatchLabel.CONTRADICTION and out[n].label != MatchLabel.EQUIVALENT:
                out[n] = Verdict(v.label, v.strength, {**v.scores, "pronoun_resolved_to_topic": 1.0},
                                 v.rationale + " (reading 'it' as the topic)")
        return out

    def compare(self, script: list[IdeaUnit], spoken: list[IdeaUnit],
                topic: str | None = None) -> list[MatchResult]:
        S = [u for u in script if u.weight > 0]
        O = [u for u in spoken if u.weight > 0]
        if not S:
            return []
        if hasattr(self.verifier, "set_context"):
            self.verifier.set_context([u.text for u in S], topic)
        # candidate "spoken items": single units, plus adjacent pairs (one idea over two units)
        items: list[tuple[list[int], str]] = [([j], u.text) for j, u in enumerate(O)]
        if self.cfg.allow_span_pairs:
            items += [([j, j + 1], O[j].text + " " + O[j + 1].text) for j in range(len(O) - 1)]
        es = self._embed([u.text for u in S])
        eo = self._embed([t for _, t in items]) if items else np.zeros((0, es.shape[1]))
        sim = es @ eo.T if items else np.zeros((len(S), 0))

        cand: list[tuple[int, int]] = []
        for i in range(len(S)):
            order = np.argsort(-sim[i])[: self.cfg.top_k * 2] if items else []
            picked = [k for k in order if sim[i, k] >= self.cfg.retrieval_floor][: self.cfg.top_k]
            cand += [(i, int(k)) for k in picked]
        verdicts = self.verifier.verify([(S[i].text, items[k][1], float(sim[i, k])) for i, k in cand])
        verdicts = self._pronoun_contradictions(S, items, cand, verdicts, topic)

        best: dict[int, tuple[int, Verdict]] = {}
        for (i, k), v in zip(cand, verdicts):
            if v.label is None:
                continue
            key = (_PRIORITY.get(v.label, 0), v.strength - 0.05 * (len(items[k][0]) - 1))
            cur = best.get(i)
            if cur is None or key > (_PRIORITY.get(cur[1].label, 0),
                                     cur[1].strength - 0.05 * (len(items[cur[0]][0]) - 1)):
                best[i] = (k, v)

        results: list[MatchResult] = []
        used: set[int] = set()
        for i, su in enumerate(S):
            if i in best:
                k, v = best[i]
                idx = items[k][0]
                used.update(idx)
                results.append(MatchResult(
                    script_id=su.id, spoken_ids=[O[j].id for j in idx], label=v.label,
                    similarity=round(float(sim[i, k]), 3), verifier_scores=v.scores,
                    verifier_id=self.verifier.model_id, rationale=v.rationale))
                continue
            # nothing verified: was the closest spoken unit badly recognised?
            label, rationale, ids, s_best = MatchLabel.NOT_DETECTED, "No reliable spoken equivalent found.", [], None
            if items:
                k = int(np.argmax(sim[i]))
                s_best = float(sim[i, k])
                probs = [O[j].min_raw_probability for j in items[k][0]
                         if O[j].min_raw_probability is not None]
                if s_best >= self.cfg.retrieval_floor and probs and min(probs) < self.low_word_prob:
                    label = MatchLabel.UNCERTAIN
                    ids = [O[j].id for j in items[k][0]]
                    rationale = "A similar passage exists but some words were not clearly recognised."
            results.append(MatchResult(script_id=su.id, spoken_ids=ids, label=label,
                                       similarity=None if s_best is None else round(s_best, 3),
                                       verifier_id=self.verifier.model_id, rationale=rationale))

        single_sim = sim[:, : len(O)] if O else np.zeros((len(S), 0))
        for j, ou in enumerate(O):
            if j in used:
                continue
            near = int(np.argmax(single_sim[:, j]))
            s_near = float(single_sim[near, j])
            why = (f"Not in the script; closest script idea is {S[near].id} (similarity {s_near:.2f})."
                   if s_near >= self.cfg.additional_max_similarity else "New content not in the script.")
            results.append(MatchResult(script_id=None, spoken_ids=[ou.id], label=MatchLabel.ADDITIONAL,
                                       similarity=round(s_near, 3), verifier_id=self.verifier.model_id,
                                       rationale=why))
        return results
