"""End-to-end orchestrator. ONE pipeline for microphone and upload (spec 5.2).

Gate order: Stage 1 (audio + script validation) -> Stage 3 (script ideas; cheap, so it runs
before ASR) -> Stage 2 (ASR + intelligibility gate) -> 4 -> 5 -> 5b -> 6 -> 7 -> 8 -> 9.

Stage 5 has two modality paths: the text path (transcript vs script, embeddings + NLI) and the
audio path (5b: a local audio-language model hears the recording itself and labels each script
idea). ``psa.stages.crossmodal.fuse`` combines them; without the audio model the text path runs
alone.
Any failed gate returns status INSUFFICIENT with warnings, and no scores and no report
(no invented numbers). ``capture_mode`` is stored as metadata only.

    from psa.pipeline import Pipeline
    res = Pipeline().run(script=load_script(text=...), audio_path="talk.wav",
                         capture_mode=CaptureMode.UPLOAD)
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from pathlib import Path

from psa.cache import (AUDIO_JUDGE_FILE, TRANSCRIPT_FILE, SessionCache, file_fingerprint,
                       settings_key)
from psa.config import Settings
from psa.llm.providers import LLMUnavailable
from psa.llm.tasks import generate_report, joke_allowed, render_markdown
from psa.schemas import (AudioJudgement, CaptureMode, MatchLabel, MatchView, PipelineResult,
                         PipelineStatus,
                         Reliability, ReportPayload, ScriptDocument, Tone, Transcript,
                         ValidationStatus)
from psa.scoring import RUBRIC, assess, transcript_quality
from psa.stages.adherence import compute_adherence
from psa.stages.asr import drop_hallucinations
from psa.stages.audio import preprocess_audio
from psa.stages.compare import CascadeVerifier, SemanticComparator
from psa.stages.crossmodal import AudioJudge, fuse, heard_overlap
from psa.stages.ideas import RuleBasedIdeaExtractor
from psa.stages.pitch import decide_focus, section_coverage
from psa.stages.proficiency import analyse_proficiency

Progress = Callable[[str, float], None]

STEPS = ["Checking the audio", "Reading the script", "Transcribing the speech",
         "Finding spoken ideas", "Comparing with the script",
         "Listening with the audio model", "Script adherence",
         "Speaking analysis", "Scoring", "Writing the report"]


class Pipeline:
    def __init__(self, settings: Settings | None = None, use_llm: bool = True, asr=None,
                 llm=None, grammar_checker=None, use_audio_lm: bool | None = None,
                 audio_lm=None):
        self.s = settings or Settings()
        self.use_llm = use_llm
        self.use_audio_lm = self.s.crossmodal.enabled if use_audio_lm is None else use_audio_lm
        self._asr = asr
        self._llm = llm
        self._audio_lm = audio_lm
        self.grammar_checker = grammar_checker
        self.extractor = RuleBasedIdeaExtractor()

    # ------------------------------------------------------------------ components
    @property
    def asr(self):
        if self._asr is None:
            from psa.stages.asr import FasterWhisperASR

            self._asr = FasterWhisperASR(self.s.asr)
        return self._asr

    @property
    def llm(self):
        if self._llm is None and self.use_llm:
            from psa.llm.providers import LocalLLM

            llm = LocalLLM(self.s.llm.model, temperature=self.s.llm.temperature,
                           max_tokens=self.s.llm.max_tokens, n_ctx=self.s.llm.n_ctx,
                           n_threads=self.s.llm.n_threads)
            self._llm = llm if llm.is_ready() else None
        return self._llm

    @property
    def audio_lm(self):
        if self._audio_lm is None and self.use_audio_lm:
            from psa.llm.audio import LocalAudioLM

            c = self.s.crossmodal
            lm = LocalAudioLM(c.model, temperature=c.temperature, n_ctx=c.n_ctx,
                              n_threads=self.s.llm.n_threads)
            self._audio_lm = lm if lm.is_ready() else None
        return self._audio_lm if self.use_audio_lm else None

    def comparator(self) -> SemanticComparator:
        m = self.s.matching
        verifier = None
        if m.verifier == "cascade":
            judge = None
            if self.llm is not None:
                from psa.llm.tasks import LLMJudge

                judge = LLMJudge(self.llm, max_tokens=m.llm_judge_max_tokens, cache=False)
            verifier = CascadeVerifier(m, judge=judge)
        return SemanticComparator(m, verifier=verifier, low_word_prob=self.s.quality.low_word_prob)

    # ------------------------------------------------------------------ run
    def run(self, *, script: ScriptDocument, audio_path: str | Path, capture_mode: CaptureMode,
            tone: Tone = Tone.NEUTRAL, title: str | None = None,
            transcript: Transcript | None = None, progress: Progress | None = None,
            work_dir: str | Path | None = None, focus: str | None = None,
            defer: bool = False) -> PipelineResult:
        """``focus``: "full", "pitch" or None (= FocusConfig.mode, "auto" by default).

        ``defer=True`` (the app's progressive results): return after the FAST steps, with the
        transcript-path comparison, speaking evidence, scores and an instant template report;
        the audio model and the LLM report are left in ``res.pending`` for ``finish(res)``.
        ``defer=False`` (CLI, benchmarks, e2e) runs everything, exactly as before."""
        q = self.s.quality
        res = PipelineResult(status=PipelineStatus.OK, script=script)
        t_all = time.time()

        def step(i: int):
            if progress:
                progress(STEPS[i], i / len(STEPS))
            return time.time()

        def done(name: str, t0: float):
            res.timings_s[name] = round(time.time() - t0, 2)

        def stop(msgs: list[str]) -> PipelineResult:
            res.status = PipelineStatus.INSUFFICIENT
            res.warnings += msgs + ["No scores or report were produced. Please check the input "
                                    "and try again."]
            res.timings_s["total"] = round(time.time() - t_all, 2)
            if progress:
                progress("Stopped: input not sufficient", 1.0)
            return res

        # Stage 1: audio
        t0 = step(0)
        audio = preprocess_audio(audio_path, capture_mode, q, work_dir=work_dir)
        res.audio = audio
        done("audio", t0)
        res.models["vad"] = "silero-vad"
        if audio.validation_status == ValidationStatus.INSUFFICIENT:
            return stop(audio.warnings)
        res.warnings += audio.warnings

        # Stage 1 + 3: script
        t0 = step(1)
        fatal = [w for w in script.warnings if "empty" in w or "English" in w]
        if fatal:
            return stop(fatal)
        res.script_ideas = self.extractor.from_script(script.paragraphs)
        res.script_structure = dict(self.extractor.last_structure)
        if res.script_structure.get("structured"):
            c = res.script_structure.get("counts", {})
            res.notes.append(
                "Your script looks like a structured document (headings, lists or tables). "
                f"{c.get('heading', 0) + c.get('title', 0)} heading(s) are shown but not counted; "
                f"{c.get('table_row', 0)} table row(s) are read as one idea each; the script "
                f"has {len(res.script_structure.get('sections', []))} sections.")
        n_ideas = sum(u.weight > 0 for u in res.script_ideas)
        done("script_ideas", t0)
        res.models["idea_extraction"] = self.extractor.model_id
        if n_ideas < q.min_script_ideas:
            return stop([f"The script contains only {n_ideas} idea(s); at least "
                         f"{q.min_script_ideas} are needed for a comparison."])

        # Stage 2: ASR (or the student's corrected transcript)
        t0 = step(2)
        hints = None
        if self.s.asr.script_hints:
            from psa.stages.asr import script_terms

            hints = ", ".join(script_terms([u.text for u in res.script_ideas],
                                           self.s.asr.max_hint_terms)) or None
            res.models["asr_hints"] = hints or "none"
        tr = transcript or self._transcribe_cached(audio.path, work_dir, hints)
        tr, n_drop = drop_hallucinations(tr, audio.speech_segments)
        if n_drop:
            res.warnings.append(f"{n_drop} recognised word(s) outside the detected speech were "
                                "removed as likely recognition errors.")
        res.transcript = tr
        done("asr", t0)
        res.models["asr"] = tr.model_id
        content = tr.content_words
        if len(content) < q.min_speech_words:
            return stop([f"Only {len(content)} words were recognised; at least "
                         f"{q.min_speech_words} are needed."])
        probs = [w.raw_probability for w in content if w.raw_probability is not None]
        if probs and not tr.corrected_by_user and statistics.median(probs) < q.min_median_word_prob:
            return stop(["The speech could not be recognised clearly enough (noise, distance "
                         "from the microphone, or not English)."])

        # Stage 4
        t0 = step(3)
        res.spoken_ideas = self.extractor.from_transcript(tr)
        done("spoken_ideas", t0)

        # Stage 5
        t0 = step(4)
        comp = self.comparator()
        res.matches = comp.compare(res.script_ideas, res.spoken_ideas, topic=title)
        done("compare", t0)
        res.models["comparison"] = comp.verifier.model_id
        res.models["embedding"] = self.s.matching.embedding_model

        res.context = {"tone": tone.value, "title": title, "focus": focus,
                       "work_dir": str(work_dir) if work_dir else None}
        # Stage 5b: audio path (the audio model hears the recording; never sees the transcript)
        t0 = step(5)
        low_agreement = False
        if defer and self.audio_lm is not None:
            res.pending.append("audio")
        else:
            low_agreement = self._audio_path(res, audio, tr, title, progress, work_dir)
        done("audio_compare", t0)

        # Stage 6
        t0 = step(6)
        self._adherence(res, low_agreement)
        done("adherence", t0)

        # Stage 7
        t0 = step(7)
        pe = analyse_proficiency(tr, audio, res.spoken_ideas, script.text, self.s.proficiency,
                                 self.s.fluency, q, embed=comp._embed,
                                 grammar_checker=self.grammar_checker)
        res.evidence = pe.evidence
        res.models.update({f"proficiency_{k}": v for k, v in pe.model_ids.items()})
        done("proficiency", t0)

        # Stage 8
        t0 = step(8)
        res.dimensions = assess(pe, tr, audio, self.s.scoring, q)
        done("scoring", t0)

        # Stage 9 (deferred: instant template now, the LLM report in finish())
        t0 = step(9)
        use_llm_now = self.use_llm and not defer
        if defer and self.use_llm and self.llm is not None:
            res.pending.append("report")
        self._report(res, use_llm_now)
        done("report", t0)

        if res.warnings:
            res.status = PipelineStatus.WARNING
        res.timings_s["total"] = round(time.time() - t_all, 2)
        if progress:
            progress("Done" if not res.pending else "First results ready", 1.0)
        return res

    # ------------------------------------------------------------------ progressive results
    def finish(self, res: PipelineResult, progress: Progress | None = None) -> PipelineResult:
        """Run the steps ``run(defer=True)`` left pending, on a COPY of ``res`` (the app keeps
        showing the first results meanwhile). Audio path first (it can change the comparison,
        adherence and pitch sections), then the LLM report from the final payload."""
        res = res.model_copy(deep=True)
        ctx = res.context
        t_all = time.time()
        if "audio" in res.pending:
            t0 = time.time()
            low = self._audio_path(res, res.audio, res.transcript, ctx.get("title"), progress,
                                   ctx.get("work_dir"))
            res.timings_s["audio_compare"] = round(time.time() - t0, 2)
            self._adherence(res, low)
            res.pending.remove("audio")
            if "report" not in res.pending:     # keep the template in step with the comparison
                self._report(res, False)
        if "report" in res.pending:
            if progress:
                progress("Writing your full report", 0.9)
            t0 = time.time()
            self._report(res, True)
            res.timings_s["report_llm"] = round(time.time() - t0, 2)
            res.pending.remove("report")
        if res.warnings:
            res.status = PipelineStatus.WARNING
        res.timings_s["finish"] = round(time.time() - t_all, 2)
        res.timings_s["total"] = round(res.timings_s.get("total", 0) + res.timings_s["finish"], 2)
        return res

    def _adherence(self, res: PipelineResult, low_agreement: bool) -> None:
        """Stage 6 + focus/pitch from the CURRENT matches (re-run after the audio path)."""
        q, audio, tr = self.s.quality, res.audio, res.transcript
        unclear = transcript_quality(tr, q.low_word_prob)
        adh_rel = (Reliability.LIMITED if audio.validation_status == ValidationStatus.WARNING
                   or unclear > self.s.scoring.limited_low_prob_share or low_agreement
                   else Reliability.SUFFICIENT)
        res.adherence = compute_adherence(res.matches, res.script_ideas, res.spoken_ideas,
                                          self.s.adherence, reliability=adh_rel)
        res.focus = decide_focus(self.s.focus, res.script_ideas, audio.duration_s,
                                 res.context.get("focus"))
        res.pitch = None
        res.notes = [n for n in res.notes if not n.startswith("Compared as a pitch")]
        if res.focus.mode == "pitch":
            res.pitch = section_coverage(res.matches, res.script_ideas,
                                         res.script_structure.get("sections", []), self.s.focus)
            f = res.focus
            res.notes.append(
                ("Compared as a pitch" + (" (chosen automatically" if f.chosen_by == "auto" else " (your choice")
                 + f": the script would take about {f.script_minutes:g} min to present, the "
                 f"recording lasts {f.recording_minutes:g} min). Each section of the script "
                 "counts as covered when the pitch communicates at least one of its ideas."))

    def _report(self, res: PipelineResult, use_llm: bool) -> None:
        tone = Tone(res.context.get("tone", Tone.NEUTRAL.value))
        payload = self.payload(res, tone, res.context.get("title"))
        llm = self.llm if (use_llm and self.use_llm) else None
        report, info = generate_report(payload, llm=llm, transcript_text=res.transcript.text,
                                       cfg=self.s.report)
        res.report = report
        res.report_markdown = render_markdown(report, payload)
        res.models["report"] = report.generator_id
        res.report_info = info

    # ------------------------------------------------------------------ Stage 5b
    @staticmethod
    def audio_ideas(cfg, matches, script_ideas) -> tuple[str, list]:
        """(scope, ideas) the audio model is asked about (CrossModalConfig.scope). Never
        empty for a valid script: the audio model always listens."""
        ideas = [u for u in script_ideas if u.weight > 0]
        scope = cfg.scope
        if scope == "auto":
            scope = "all" if len(ideas) <= cfg.all_scope_max_ideas else "priority"
        if scope == "all":
            return scope, ideas
        by = {m.script_id: m for m in matches if m.script_id}
        pick = {u.id for u in ideas if by.get(u.id) and by[u.id].label == MatchLabel.UNCERTAIN}
        # cross-check fill: partial, then near-miss not_detected (highest similarity first),
        # then equivalent; these labels are shown but audio_resolves does not change them
        rank = {MatchLabel.PARTIAL: 0, MatchLabel.NOT_DETECTED: 1, MatchLabel.CONTRADICTION: 2,
                MatchLabel.EQUIVALENT: 3}
        rest = sorted((u for u in ideas if u.id not in pick and u.id in by),
                      key=lambda u: (rank.get(by[u.id].label, 4), -(by[u.id].similarity or 0)))
        for u in rest[: max(0, cfg.all_scope_max_ideas - len(pick))]:
            pick.add(u.id)
        return scope, [u for u in ideas if u.id in pick]

    def _transcribe_cached(self, wav: str, work_dir, hints: str | None = None) -> Transcript:
        """Whisper, served from the session cache when the same audio was already
        transcribed with the same settings (P7)."""
        cache = SessionCache(work_dir, TRANSCRIPT_FILE)
        a = self.s.asr
        key = settings_key(file_fingerprint(wav), a.model, a.compute_type, a.beam_size,
                           a.keep_disfluencies, a.disfluent_prompt, a.hallucination_silence_s,
                           hints or "")
        hit = cache.get(key)
        if hit:
            return Transcript.model_validate(hit)
        tr = self.asr.transcribe(wav, hotwords=hints) if hints else self.asr.transcribe(wav)
        cache.put(key, tr.model_dump(mode="json"))
        return tr

    def _audio_path(self, res: PipelineResult, audio, tr: Transcript, title: str | None,
                    progress: Progress | None = None, work_dir=None) -> bool:
        """Run the audio-language model and fuse it with the text path. Returns True when the
        two modality paths agree too little (adherence reliability becomes limited)."""
        c = self.s.crossmodal
        lm = self.audio_lm
        if lm is None:
            res.models["audio_comparison"] = ("off" if not self.use_audio_lm else
                                              "not installed (python -m scripts.download_models)")
            return False
        from psa.stages.asr import load_16k

        judge = AudioJudge(lm, c)
        scope, ideas = self.audio_ideas(c, res.matches, res.script_ideas)
        n_all = sum(1 for m in res.matches if m.script_id)
        if progress:
            progress(f"Listening with the audio model ({len(ideas)} of {n_all} ideas)",
                     STEPS.index("Listening with the audio model") / len(STEPS))
        # P7: answers already given for this recording + settings are re-used, by idea text
        cache = SessionCache(work_dir, AUDIO_JUDGE_FILE)
        key = settings_key(file_fingerprint(audio.path), judge.model_id, c.temperature,
                           c.max_ideas_per_call, c.speech_tokens_per_s, c.max_window_s,
                           c.max_tokens_per_idea, title or "")
        known: dict = cache.get(key, {})
        todo = [u for u in ideas if u.text not in known]
        try:
            judgements, info = [], {"n_windows": 0, "seconds": 0.0}
            if todo:
                samples = load_16k(audio.path)
                judgements, info = judge.judge(samples, 16_000, todo, topic=title,
                                               speech_segments=audio.speech_segments,
                                               transcript_text=tr.text)
                text_of = {u.id: u.text for u in todo}
                for j in judgements:
                    known[text_of[j.script_id]] = j.model_dump(mode="json")
                cache.put(key, known)
            done_ids = {j.script_id for j in judgements}
            for u in ideas:     # cached answers, re-attached to the current idea ids
                if u.id not in done_ids and u.text in known:
                    judgements.append(AudioJudgement(**{**known[u.text], "script_id": u.id}))
            order = {u.id: n for n, u in enumerate(ideas)}
            judgements.sort(key=lambda j: order.get(j.script_id, 0))
            # the grounding check always uses the CURRENT (possibly corrected) transcript
            judgements = [j.model_copy(update={"heard_in_transcript": heard_overlap(j.heard, tr.text)})
                          for j in judgements]
            info["cached"] = len(ideas) - len(todo)
        except Exception as exc:  # the text path still stands on its own
            res.crossmodal = None
            res.models["audio_comparison"] = f"{judge.model_id} (failed)"
            why = (str(exc) if isinstance(exc, LLMUnavailable) else type(exc).__name__)
            res.warnings.append(f"The audio-model check could not run ({why}); the comparison "
                                "uses the transcript only.")
            return False
        res.audio_judgements = judgements
        res.matches, summary = fuse(res.matches, judgements, c.fusion, c.min_heard_overlap,
                                    audio_model_id=judge.model_id, scope=scope)
        summary.n_windows, summary.audio_seconds = info["n_windows"], info["seconds"]
        summary.n_cached = info.get("cached", 0)
        res.crossmodal = summary
        res.models["audio_comparison"] = judge.model_id
        res.models["comparison"] = f"{res.models.get('comparison')} + audio ({c.fusion})"
        # the warning threshold was tuned on full checks (scope "all") only
        if (summary.scope == "all" and summary.agreement_rate is not None and summary.n_checked
                and summary.agreement_rate < c.limited_agreement_below):
            res.warnings.append(
                f"The transcript-based and the audio-based comparisons disagree on "
                f"{summary.n_checked - summary.n_agree} of {summary.n_checked} script ideas, "
                "so the comparison is less certain. Please check the comparison tab.")
            return True
        return False

    # ------------------------------------------------------------------ Stage 9 input
    def payload(self, res: PipelineResult, tone: Tone, title: str | None) -> ReportPayload:
        stext = {u.id: u.text for u in res.script_ideas}
        spoken = {u.id: u for u in res.spoken_ideas}
        views = []
        for m in res.matches:
            sp = [spoken[i] for i in m.spoken_ids if i in spoken]
            views.append(MatchView(
                script_id=m.script_id, script_text=stext.get(m.script_id), label=m.label,
                spoken_text=" ".join(u.text for u in sp) or None,
                start=sp[0].start if sp else None, end=sp[-1].end if sp else None))
        # keep the prompt small: additional ideas are summarised by count in the adherence block
        views = [v for v in views if v.label != MatchLabel.ADDITIONAL]
        if res.pitch is not None:   # pitch: missing details are expected, show what was said
            views = [v for v in views if v.label != MatchLabel.NOT_DETECTED]
        views = views[:30]
        return ReportPayload(title=title, tone=tone,
                             joke_allowed=joke_allowed(tone, res.dimensions, res.adherence,
                                                       res.warnings),
                             adherence=res.adherence, matches=views, dimensions=res.dimensions,
                             evidence=res.evidence, warnings=res.warnings, rubric=RUBRIC,
                             max_improvements=self.s.report.max_improvements, pitch=res.pitch)

