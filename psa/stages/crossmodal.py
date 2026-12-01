"""Stage 5, audio path + cross-modal fusion.

Two independent modality paths label every script idea:

    text path   audio -> Whisper transcript -> spoken idea units -> embeddings + NLI   (compare.py)
    audio path  audio waveform + script ideas (text) -> audio-language model          (this file)

The audio path never sees the transcript, so an ASR error cannot propagate into it. ``fuse``
combines both labels with a rule chosen on the dev split (eval/bench_audio_judge.py):

    text            text path only (audio labels are still shown)
    audio           audio path only
    agree           both paths must agree; any disagreement becomes UNCERTAIN (abstention)
    audio_resolves  the text path, except that its UNCERTAIN cases take the audio label

Long recordings are cut into windows at VAD pauses (``max_window_s``); a script idea takes
its strongest label over the windows (same priority as compare.py).
"""

from __future__ import annotations

import time

import numpy as np

from psa.config import CrossModalConfig
from psa.llm.audio import AudioBudgetExceeded
from psa.schemas import (AudioJudgement, CrossModalSummary, IdeaUnit, MatchLabel, MatchResult)
from psa.stages.compare import content_words

AUDIO_LABELS = ["equivalent", "partial", "contradiction", "not_detected"]
_PRIORITY = {MatchLabel.EQUIVALENT: 3, MatchLabel.PARTIAL: 2, MatchLabel.CONTRADICTION: 1,
             MatchLabel.NOT_DETECTED: 0}
FUSION_RULES = ("text", "audio", "agree", "audio_resolves")

_LABEL_RULES = """Judge MEANING only. Ignore pronunciation, accent, grammar mistakes, filler words and wording.
- equivalent: the speaker states the same central claim. Other words, a hedge ("I think"),
  a change of intensity or a dropped minor detail still count as equivalent.
- partial: the speaker states only part of the claim; an important element (who, what, why,
  or one of two items) is missing.
- contradiction: the speaker states the opposite of the claim.
- not_detected: the speaker does not state this claim. Talking about the same topic, sharing
  words, or stating a DIFFERENT idea of the script is not enough: that is not_detected."""

_HEAD = """You are listening to a student's spoken presentation (the audio above).
Topic: {topic}
"""

# Prompt versions (eval/bench_audio_judge.py picks one on dev; smoke test 2026-11-22 on
# c01_mixed, gold eq/nd/nd/partial/eq):
#   v1 all ideas in one answer, "heard" then label. Voxtral answered "equivalent" for all 5 and
#      its "heard" copied script words the speaker never said (rubber-stamping the script).
#   v2 = v1 + explicit "never copy the script; write what the SPEAKER said".
#   v3 listen first: the model writes down what it hears, then labels every idea with the
#      audio still in context (speech chain-of-thought inside the audio model).
#   v4 one short question per idea; the audio is encoded once and re-used for each question.
PROMPTS = {
    "v1": _HEAD + """Before speaking, the student wrote a script. Its ideas are:
{ideas}

For EACH script idea, decide whether the speaker communicated it in the recording.
""" + _LABEL_RULES + """

For each idea, first write "heard": the speaker's closest words, as you heard them (at most
20 words, "" if nothing), then the "label".""",
    "v2": _HEAD + """Before speaking, the student wrote a script. Its ideas are:
{ideas}

For EACH script idea, decide whether the speaker communicated it in the recording.
""" + _LABEL_RULES + """

For each idea, first write "heard": the words the SPEAKER said about it, exactly as you heard
them in the audio (at most 20 words). Never copy words from the script: the student often says
something different from what they wrote. If the speaker said nothing about this idea, write ""
and choose not_detected. Then give the "label".""",
    "v3": _HEAD + """Before speaking, the student wrote a script. Its ideas are:
{ideas}

First, in "speech", write down what the speaker says in the recording, word for word.
Then, for EACH script idea, compare it with what the speaker said and decide whether the
speaker communicated it.
""" + _LABEL_RULES + """

For each idea give "heard": the speaker's closest words, copied from "speech" ("" if nothing),
then the "label".""",
    "v4_common": _HEAD + "\n",
    "v4_question": """The student's written script contained this idea: "{idea}"

Did the speaker communicate THIS idea in the recording?
""" + _LABEL_RULES + """

Answer with "heard": the words the speaker said about it, exactly as you heard them (at most
20 words, "" if nothing; never copy the script), then the "label".""",
}
PROMPT_VERSIONS = ("v1", "v2", "v3", "v4")

# Many ideas (more than CrossModalConfig.max_ideas_per_call): the BENCHMARKED v3 prompt runs
# on each batch of ideas, over one audio encoding (LocalAudioLM.session), so the model writes
# the speech itself right before judging every batch. A shared-speech variant ("v3b": speech
# written once, then shown in each batch prompt) was tried on the real 161-idea upload
# (2026-11-23): the model then copied SCRIPT text as its "heard" quote (e.g. S3 "The S3
# Sentinel Agent is a trusted edge intelligence layer ...", which the pitch never said) and
# labelled such ideas equivalent. Rejected; re-writing the speech costs ~45 s per extra batch.
V3_HEAD, V3_TAIL = PROMPTS["v3"].split("{ideas}")


def make_windows(duration: float, speech_segments: list[tuple[float, float]],
                 max_window_s: float, overlap_s: float = 5.0) -> list[tuple[float, float]]:
    """Cut [0, duration] into windows of at most ``max_window_s``, ending at a pause when
    possible (the end of a VAD speech segment in the second half of the window)."""
    if duration <= max_window_s:
        return [(0.0, round(duration, 2))]
    ends = sorted(e for _, e in speech_segments)
    out, start = [], 0.0
    while start < duration - 1e-6:
        limit = start + max_window_s
        if limit >= duration:
            out.append((round(start, 2), round(duration, 2)))
            break
        cut = max((e for e in ends if start + max_window_s / 2 <= e <= limit), default=limit)
        out.append((round(start, 2), round(cut, 2)))
        start = max(cut - overlap_s, start + 1.0)
    return out


def heard_overlap(heard: str, transcript_text: str | None) -> float | None:
    """Share of the content words in ``heard`` that also occur in the ASR transcript."""
    hw = content_words(heard or "")
    if not hw or transcript_text is None:
        return None
    return round(len(hw & content_words(transcript_text)) / len(hw), 3)


class AudioJudge:
    """The audio-language model labels every script idea from the recording itself."""

    def __init__(self, audio_lm, cfg: CrossModalConfig | None = None, prompt: str | None = None):
        self.lm = audio_lm
        self.cfg = cfg or CrossModalConfig()
        self.version = prompt or self.cfg.prompt
        if self.version not in PROMPT_VERSIONS:
            raise ValueError(f"Unknown audio-judge prompt '{self.version}'.")
        self.model_id = f"{audio_lm.model_id} [audio-judge-{self.version}]"
        self.log: list[dict] = []        # per-call record for eval/bench_audio_judge.py

    def prompt(self, ideas: list[IdeaUnit], topic: str | None) -> str:
        lines = "\n".join(f'{u.id}. "{u.text}"' for u in ideas)
        return PROMPTS[self.version].format(topic=topic or "(not given)", ideas=lines)

    @staticmethod
    def item_schema() -> dict:
        return {"type": "object",
                "properties": {"heard": {"type": "string", "maxLength": 160},
                               "label": {"enum": AUDIO_LABELS}},
                "required": ["heard", "label"]}

    def schema(self, ids: list[str]) -> dict:
        # property order = generation order: (speech,) then the ideas in script order.
        # "speech" has NO maxLength: llama.cpp rejects a grammar whose repetition exceeds
        # ~1000 characters and then crashed in the sampler (access violation) for every talk
        # longer than ~50 s (found by eval/e2e_check.py on real L2 speech, 2026-11-22).
        # Its length is bounded by the token budget in _window() instead.
        props: dict = {}
        if self.version == "v3":
            props["speech"] = {"type": "string"}
        props.update({i: self.item_schema() for i in ids})
        return {"type": "object", "properties": props, "required": list(props)}

    @staticmethod
    def parse(obj: dict, ids: list[str]) -> dict[str, tuple[MatchLabel, str]]:
        out = {}
        for i in ids:
            v = obj.get(i)
            if isinstance(v, dict) and v.get("label") in AUDIO_LABELS:
                out[i] = (MatchLabel(v["label"]), str(v.get("heard", ""))[:200])
        return out

    def _window(self, seg: np.ndarray, sr: int, S: list[IdeaUnit], topic: str | None):
        ids = [u.id for u in S]
        dur = len(seg) / sr
        if self.version == "v4":
            qs = [PROMPTS["v4_question"].format(idea=u.text) for u in S]
            common = PROMPTS["v4_common"].format(topic=topic or "(not given)")
            resps = self.lm.chat_many(seg, sr, common, qs, self.item_schema(),
                                      max_tokens=self.cfg.max_tokens_per_idea)
            got = {}
            for i, r in zip(ids, resps):
                got.update(self.parse({i: _safe_json(r.text)}, [i]))
            return got, resps, ""
        # speech: ~3 words/s ~ 4 tokens/s; 6 tokens/s leaves room for fillers and repetitions
        speech_tokens = int(dur * self.cfg.speech_tokens_per_s) if self.version == "v3" else 0
        if self.version == "v3" and len(S) > self.cfg.max_ideas_per_call:
            return self._window_batched(seg, sr, S, topic, speech_tokens)
        max_tokens = 20 + self.cfg.max_tokens_per_idea * len(ids) + speech_tokens
        try:
            obj, resp = self.lm.chat_json(seg, sr, self.prompt(S, topic), self.schema(ids),
                                          max_tokens=max_tokens)
        except AudioBudgetExceeded:
            if self.version != "v3" or len(S) == 1:
                raise
            return self._window_batched(seg, sr, S, topic, speech_tokens)
        return self.parse(obj, ids), [resp], str(obj.get("speech", ""))

    def _window_batched(self, seg, sr, S: list[IdeaUnit], topic: str | None, speech_tokens: int):
        """v3 in batches of at most ``max_ideas_per_call`` ideas over ONE audio encoding. Each
        batch is the benchmarked v3 prompt with a shorter idea list: the model writes the speech
        again, then judges. A batch over the context budget (pre-flight check, no generation)
        is halved until it fits."""
        common = V3_HEAD.format(topic=topic or "(not given)")
        got: dict[str, tuple[MatchLabel, str]] = {}
        resps, speech = [], ""
        with self.lm.session(seg, sr, common) as ses:
            k = max(1, self.cfg.max_ideas_per_call)
            todo = [S[i:i + k] for i in range(0, len(S), k)]
            while todo:
                batch = todo.pop(0)
                ids = [u.id for u in batch]
                q = "\n".join(f'{u.id}. "{u.text}"' for u in batch) + V3_TAIL
                try:
                    o, r = ses.ask_json(q, self.schema(ids), max_tokens=20 + speech_tokens
                                        + self.cfg.max_tokens_per_idea * len(ids))
                except AudioBudgetExceeded:
                    if len(batch) == 1:
                        raise
                    h = len(batch) // 2
                    todo[:0] = [batch[:h], batch[h:]]
                    continue
                resps.append(r)
                speech = speech or str(o.get("speech", ""))
                got.update(self.parse(o, ids))
        return got, resps, speech

    def schema_ideas(self, ids: list[str]) -> dict:
        props = {i: self.item_schema() for i in ids}
        return {"type": "object", "properties": props, "required": list(props)}

    def judge(self, samples: np.ndarray, sample_rate: int, ideas: list[IdeaUnit],
              topic: str | None = None,
              speech_segments: list[tuple[float, float]] | None = None,
              transcript_text: str | None = None) -> tuple[list[AudioJudgement], dict]:
        S = [u for u in ideas if u.weight > 0]
        ids = [u.id for u in S]
        if not S:
            return [], {"n_windows": 0, "seconds": 0.0, "speech": ""}
        dur = len(samples) / sample_rate
        windows = make_windows(dur, speech_segments or [], self.cfg.max_window_s)
        best: dict[str, tuple[MatchLabel, str, tuple[float, float]]] = {}
        t0 = time.time()
        speech = []
        for w in windows:
            seg = samples[int(w[0] * sample_rate): int(w[1] * sample_rate)]
            got, resps, sp = self._window(seg, sample_rate, S, topic)
            speech.append(sp)
            self.log.append({"window": w, "n_calls": len(resps),
                             "seconds": round(sum(r.seconds for r in resps), 2),
                             "audio_tokens": sum(r.audio_tokens for r in resps),
                             "completion_tokens": sum(r.completion_tokens or 0 for r in resps),
                             "timings": resps[0].timings, "n_parsed": len(got),
                             "n_ideas": len(ids)})
            for i, (lab, heard) in got.items():
                if i not in best or _PRIORITY[lab] > _PRIORITY[best[i][0]]:
                    best[i] = (lab, heard, w)
        out = [AudioJudgement(script_id=i, label=best[i][0], heard=best[i][1],
                              heard_in_transcript=heard_overlap(best[i][1], transcript_text),
                              window=best[i][2] if len(windows) > 1 else None,
                              model_id=self.model_id)
               for i in ids if i in best]
        return out, {"n_windows": len(windows), "seconds": round(time.time() - t0, 2),
                     "speech": " ".join(x for x in speech if x),
                     "n_calls": sum(e["n_calls"] for e in self.log[-len(windows):])}


def _safe_json(text: str) -> dict:
    from psa.llm.providers import parse_json

    try:
        return parse_json(text)
    except Exception:
        return {}


def _trusted(j: AudioJudgement | None, min_overlap: float) -> MatchLabel | None:
    """The audio label the fusion may use (None = no usable audio decision)."""
    if j is None:
        return None
    if (min_overlap > 0 and j.label != MatchLabel.NOT_DETECTED
            and (j.heard_in_transcript is None or j.heard_in_transcript < min_overlap)):
        return None
    return j.label


def fuse(matches: list[MatchResult], judgements: list[AudioJudgement], rule: str,
         min_heard_overlap: float = 0.0, audio_model_id: str = "",
         scope: str = "all") -> tuple[list[MatchResult], CrossModalSummary]:
    """``scope`` = which ideas the audio model was asked about: "all", or "priority" for
    large scripts (every text-UNCERTAIN idea plus a cross-check subset). The agreement rate
    is computed as benchmarked only for "all". For "priority" it is computed over the checked
    ideas the text path had decided (an uncertain text label cannot agree), is biased towards
    hard ideas, and is never used for the low-agreement warning (pipeline)."""
    if rule not in FUSION_RULES:
        raise ValueError(f"Unknown fusion rule '{rule}'. Use one of {FUSION_RULES}.")
    by_id = {j.script_id: j for j in judgements}
    out, n, n_agree, dis, n_checked, n_decided = [], 0, 0, [], 0, 0
    for m in matches:
        if m.script_id is None:            # ADDITIONAL ideas come from the text path only
            out.append(m)
            continue
        j = by_id.get(m.script_id)
        t, a = m.label, _trusted(j, min_heard_overlap)
        n += 1
        n_checked += j is not None
        n_decided += j is not None and t != MatchLabel.UNCERTAIN
        if j is not None and j.label == t:
            n_agree += 1
        elif j is not None:
            dis.append(m.script_id)
        if rule == "text" or j is None:
            new = t
        elif rule == "audio":
            new = a or MatchLabel.UNCERTAIN
        elif rule == "agree":
            new = t if a == t else MatchLabel.UNCERTAIN
        else:  # audio_resolves
            new = a if (t == MatchLabel.UNCERTAIN and a is not None) else t
        upd = {"text_label": t, "audio_label": j.label if j else None}
        if new != t:
            heard = f' (heard: "{j.heard}")' if j and j.heard else ""
            upd.update(label=new, rationale=(
                f"Text path: {t.value}; audio path: {j.label.value if j else 'none'}{heard}. "
                + ("The two analyses disagree, so this idea is left uncertain."
                   if new == MatchLabel.UNCERTAIN else "Decided by the audio path.")))
            if new == MatchLabel.NOT_DETECTED:
                upd["spoken_ids"] = []
        out.append(m.model_copy(update=upd))
    if scope == "all":
        rate = round(n_agree / n_checked, 3) if n_checked else None
    else:
        rate = round(n_agree / n_decided, 3) if n_decided else None
    summary = CrossModalSummary(audio_model_id=audio_model_id, fusion_rule=rule, n_ideas=n,
                                n_agree=n_agree, agreement_rate=rate, disagreements=dis,
                                scope=scope, n_checked=n_checked)
    return out, summary
