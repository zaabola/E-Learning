"""All tunable numbers live here.

Every threshold below is a PLACEHOLDER unless its comment says it was tuned.
Tune on the dev split (eval/), never on the test split, and record the change
in docs/model_selection.md.
"""

from __future__ import annotations

from pydantic import BaseModel


class QualityConfig(BaseModel):
    min_duration_s: float = 10.0
    max_duration_s: float = 20 * 60.0
    min_speech_ratio: float = 0.25      # VAD speech / total
    min_rms_dbfs: float = -45.0         # quieter than this -> "very low volume"
    max_clipping_ratio: float = 0.01
    min_snr_db: float = 10.0            # below -> "background noise" warning
    min_script_ideas: int = 3
    min_script_english: float = 0.5
    min_speech_words: int = 30
    # Gate on the ASR's raw word probability. Used only as a RELATIVE gate,
    # never shown to the student as confidence.
    min_median_word_prob: float = 0.45
    low_word_prob: float = 0.5          # words below are "uncertain ASR"


class ASRConfig(BaseModel):
    backend: str = "faster-whisper"
    # selected 2026-11-22 (eval/results/asr_benchmark.json): real-L2 WER 25 % vs 49-51 % for
    # base/tiny, 94 % filler retention, RTF 0.20 on full talks (docs/model_selection.md)
    model: str = "small.en"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    # Whisper tends to delete fillers/false starts. A disfluent prompt nudges it
    # to keep them, which Fluency evidence needs (spec Stage 2 safeguards).
    keep_disfluencies: bool = True
    disfluent_prompt: str = "Umm, let me think, like, hmm... Okay, so, uh, I- I think that, um, yeah."
    # Live PREVIEW while recording (never scored; the final transcript uses `model`
    # on the full recording). PLACEHOLDER until eval/bench_asr.py reports real-time factors.
    live_model: str = "tiny.en"         # preview only: fastest (RTF 0.06); base.en hallucinated
    # faster-whisper skips text over silent gaps longer than this when it looks hallucinated
    hallucination_silence_s: float = 2.0
    # P5: pass the script's rare terms (acronyms, names) to Whisper as hotwords. OFF until
    # eval/bench_asr_hints.py shows on dev that it lowers WER and does not inflate matching
    # (a hint can make the transcript look closer to the script than the speech was).
    script_hints: bool = False
    max_hint_terms: int = 30
    live_interval_s: float = 2.0        # how often the preview is refreshed
    live_commit_s: float = 8.0          # commit the tail once it is longer than this


class StorageConfig(BaseModel):
    # Retention policy (spec 5.2 / 14): recordings stay on this computer only, in
    # uploads_dir/<session>/, and are deleted when the student presses "Delete my recording"
    # or automatically at app start once older than retention_hours.
    uploads_dir: str = "data/uploads"
    retention_hours: float = 24.0


class MatchingConfig(BaseModel):
    # Defaults = best DEV macro-F1 in eval/results/matching_benchmark.json (2026-11-21):
    # all-MiniLM-L6-v2 + nli-deberta-v3-small. Cascade compared 2026-11-22: NLI kept.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # "nli" (default: best on dev 2026-11-22, cascade did not beat it) | "cascade" | "none"
    verifier: str = "nli"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    top_k: int = 3
    retrieval_floor: float = 0.20       # below this cosine, a pair is never a candidate
    # Verifier decision rules (dev-tuned by eval/bench_matching.py)
    entail_threshold: float = 0.70
    contradiction_threshold: float = 0.50
    partial_similarity: float = 0.60    # no entailment but this similar -> ambiguous_label
    # a contradiction also needs this cosine (unrelated pairs can look contradictory to NLI).
    # Was tied to partial_similarity (0.60) until 2026-11-23. Lowered to 0.45 in Phase 3 (M4)
    # together with the contrast cue below: dev pitch contradictions found 0/4 -> 4/4 with no
    # false one; 0.40 gave 2 false contradicted sections (eval/tune_contradiction_cue.py).
    # Weak margin: the recovered pairs have cosine 0.46 / 0.49.
    contradiction_min_similarity: float = 0.45
    # ...or a lower cosine when the two sentences share >= contradiction_anchor_words content
    # words (0 = rule OFF). Dev 2026-11-23 (eval/tune_contradiction_gate.py): found both dev
    # pitch contradictions (cosine 0.46/0.49, 2 shared words) with no false ones, but on the
    # FIRST REAL recording (test_2, 2026-11-23) it created 2 false contradictions (cosine
    # 0.53/0.52, 3 and 2 shared words). A false "you said the opposite" harms the student
    # more than a missed contradiction, so it is OFF until real labelled data supports it.
    contradiction_anchor_similarity: float = 0.45
    contradiction_anchor_words: int = 0
    # Phase 3 (M3): a contradiction also needs an explicit contrast cue between the two
    # sentences (psa.stages.contrast: negation on shared content, an opposite pair, different
    # numbers). Dev 2026-11-23: false contradictions trap set 1 -> 0, Whisper transcripts
    # 2 -> 0, true ones kept (10/11, 12/12); docs/model_selection.md.
    contradiction_needs_cue: bool = True
    # What an ambiguous pair (similar wording, no entailment either way, no contradiction)
    # becomes. "uncertain" = honest abstention, chosen by the user 2026-11-22;
    # "partial" = the old guess (docs/model_selection.md 2026-11-22).
    ambiguous_label: str = "uncertain"
    # Replace a leading "it"/"this" (after an optional connector) with the talk topic before
    # embedding + NLI, e.g. "However, it may reduce ..." -> "However, online learning may
    # reduce ...". NLI cannot resolve the pronoun and missed a contradiction
    # (eval/e2e_check.py, 2026-11-22). Only applied when a topic/title is given.
    resolve_pronouns_with_topic: bool = True
    # Clause-piece check (correction plan Phase 2, M2). A pair with no whole-sentence decision
    # becomes PARTIAL when (A) the spoken passage entails one clause of the script idea, or
    # (B) the script idea entails one piece of the spoken passage (its extra details cut off
    # at , ; : or a sentence end). Pieces need >= piece_min_words content words, the pair
    # cosine >= piece_min_similarity, and no NLI contradiction on the piece pair. Dev
    # 2026-11-23 (Whisper transcripts, 52 recordings): macro-F1 0.720 -> 0.773, false
    # partials on omitted ideas unchanged (4 -> 4); docs/model_selection.md.
    piece_check: bool = True
    piece_min_words: int = 3
    piece_min_similarity: float = 0.40
    equivalent_similarity: float = 0.80  # embedding-only baseline: >= this -> equivalent
    additional_max_similarity: float = 0.45  # spoken unit with no match above -> additional
    allow_span_pairs: bool = True       # let one script idea match two adjacent spoken units
    # Cascade (verifier="cascade"): NLI decides confident cases (spoken=>script entailment,
    # contradiction); ambiguous script units go to one local-LLM call with all candidates.
    # Only used when verifier="cascade" (not the default; docs/model_selection.md 2026-11-22).
    llm_min_similarity: float = 0.30    # neutral-NLI candidate this similar -> ambiguous -> LLM
    cascade_fallback: str = "uncertain"  # no LLM / LLM failure: "uncertain" (honest) | "partial" (old rule)
    llm_judge_max_tokens: int = 120


class CrossModalConfig(BaseModel):
    """Stage 5 audio path: a local audio-language model hears the recording and labels each
    script idea; ``fusion`` combines it with the text path (ASR + NLI).
    Selected on DEV 2026-11-22 (eval/results/audio_judge_benchmark_v3.json, 52 recordings,
    260 labels; docs/model_selection.md): text path alone macro-F1 0.738, Voxtral alone 0.630,
    Voxtral + audio_resolves + guard 0.5 = 0.767 (best of 14 arms; Gemma-4-E2B best 0.757)."""

    enabled: bool = True                # off -> text path only (no audio model needed)
    # dev: Voxtral audio-alone 0.630 / fused 0.767 vs Gemma-4-E2B 0.434 / 0.757
    model: str = "voxtral-mini-3b-2507"  # psa.llm.audio.AUDIO_MODELS
    # v3 "listen first" (dev smoke test 2026-11-22: v3 3/5, v2 2/5, v4 1/5 on c01_mixed for
    # Voxtral; v3 also best for Gemma-4-E2B).
    prompt: str = "v3"                  # psa.stages.crossmodal.PROMPT_VERSIONS
    # text | audio | agree (disagreement -> uncertain) | audio_resolves (text-uncertain -> audio)
    # dev macro-F1: audio_resolves 0.767 > text 0.738 > audio 0.630 > agree 0.537 (agree
    # abstains on 44 % of ideas). The two paths are complementary: NLI is best on
    # contradiction (F1 0.86 vs 0.47), the audio model on equivalent/not_detected.
    fusion: str = "audio_resolves"
    # audio-path positive labels whose "heard" words share less than this with the ASR
    # transcript are not trusted by the fusion (0 = off). Hallucination guard.
    # dev: guard 0.5 raised Voxtral audio_resolves 0.746 -> 0.767 (no effect on Gemma).
    min_heard_overlap: float = 0.5
    max_window_s: float = 120.0         # PLACEHOLDER: longer talks are windowed at VAD pauses
    # Which ideas the audio model is asked about. The audio model ALWAYS listens (it is what
    # makes the comparison multimodal; user decision 2026-11-23), but for large scripts it
    # does not need every idea: "auto" = all ideas up to all_scope_max_ideas (every benchmark
    # case; agreement rate as benchmarked), otherwise "priority" = every text-UNCERTAIN idea
    # (the only labels audio_resolves uses, so fused labels are identical) plus other ideas
    # up to all_scope_max_ideas as an independent cross-check (partial and near-miss
    # not_detected first). A 161-idea upload took 24 min and overflowed (2026-11-22).
    scope: str = "auto"                 # auto | all | priority
    all_scope_max_ideas: int = 20
    # more ideas than this per call -> prompt v3b batches over one audio encoding
    max_ideas_per_call: int = 20
    n_ctx: int = 8192
    max_tokens_per_idea: int = 60
    speech_tokens_per_s: float = 6.0     # v3 'speech' budget (~4 tokens/s of real speech)
    temperature: float = 0.0
    # cross-modal agreement below this -> adherence reliability "limited" + a warning.
    # dev: recordings below 0.5 agreement had fused accuracy 0.69 vs 0.81 (16/52 flagged);
    # 0.5 and 0.6 split dev identically (5 ideas per script -> steps of 0.2).
    limited_agreement_below: float = 0.5


class FocusConfig(BaseModel):
    """Full talk vs pitch (psa.stages.pitch). PLACEHOLDERS until eval/bench_pitch.py
    (dev-tuned, test-scored)."""

    mode: str = "auto"                  # auto | full | pitch (the app lets the user choose)
    words_per_minute: float = 130.0     # script reading speed for the expected duration
    # auto: script time / recording time >= this -> pitch. Dev 2026-11-23 (eval/bench_pitch.py):
    # 96 regular recordings 0.7-2.3, 4 pitch recordings 5.1-5.4 -> 3.5 (margin both sides).
    pitch_ratio: float = 3.5
    most_sections: float = 0.7          # covered sections share -> "covers most sections"
    several_sections: float = 0.4       # -> "covers several sections", below: "few"


class ReportConfig(BaseModel):
    max_improvements: int = 3
    retries: int = 1                    # LLM retries after a validation failure, then template
    max_tokens: int = 900


class AdherenceConfig(BaseModel):
    close_covered: float = 0.80
    close_overlap: float = 0.60
    paraphrase_covered: float = 0.70
    partial_matched: float = 0.40
    organisation_preserved: float = 0.10
    organisation_partly: float = 0.30


class FluencyConfig(BaseModel):
    pause_min_s: float = 0.25           # silent pause lower bound (common in L2 fluency research)
    long_pause_s: float = 1.0
    abrupt_topic_similarity: float = 0.10


class ProficiencyConfig(BaseModel):
    # LanguageTool categories kept as grammar evidence (spelling/typography/style are ASR or
    # punctuation artefacts, not spoken grammar).
    grammar_categories: list[str] = ["GRAMMAR", "CONFUSED_WORDS", "VERB"]
    grammar_ignore_rules: list[str] = ["UPPERCASE_SENTENCE_START", "WHITESPACE_RULE",
                                       "EN_QUOTES", "COMMA_PARENTHESIS_WHITESPACE"]
    max_grammar_evidence: int = 4
    max_review_words: int = 5


class ScoringConfig(BaseModel):
    """Project rubric bands 1-4. ALL cut-offs are PLACEHOLDERS (literature-informed guesses)
    until calibrated: fluency against speechocean762 expert fluency ratings
    (eval/calibrate_fluency.py), the others against teacher ratings. calibrated=False is shown
    in every report until then. Each list = ascending cut-offs for bands 2, 3, 4."""

    speech_rate_wpm: list[float] = [80, 100, 125]           # higher is better (up to fast_wpm)
    fast_wpm: float = 190                                    # above: "very fast", capped at band 3
    mid_clause_pauses_per_min: list[float] = [12, 8, 4]     # lower is better
    long_pauses_per_min: list[float] = [4, 2, 1]            # lower is better
    filled_pauses_per_100w: list[float] = [8, 5, 2]         # lower is better
    mean_length_of_run: list[float] = [3, 5, 8]             # higher is better
    grammar_issues_per_100w: list[float] = [6, 3, 1]        # lower is better
    mtld: list[float] = [30, 45, 65]                        # higher is better
    connector_categories: list[float] = [2, 3, 4]           # higher is better
    # Below this many words (~1 minute) a missing opening/closing signal is not penalised:
    # a very short answer rarely has room for both (2026-11-22, CLAUDE.md to-do 4).
    coherence_short_talk_words: int = 150
    # reliability
    min_words_vocabulary: int = 50
    limited_below_words: int = 80
    limited_low_prob_share: float = 0.15                    # share of unclear ASR words
    calibrated: dict[str, bool] = {"fluency": False, "grammar_accuracy": False,
                                   "vocabulary_range": False, "coherence_organisation": False,
                                   "pronunciation_intelligibility": False}


class LLMConfig(BaseModel):
    # Local GGUF model name from psa.llm.providers.LOCAL_MODELS (llama.cpp, in-process).
    model: str = "qwen3-4b-instruct-2507"  # selected 2026-11-22, docs/model_selection.md
    temperature: float = 0.2
    max_tokens: int = 1400
    n_ctx: int = 4096
    n_threads: int | None = None        # None -> physical cores. Re-measure: eval/bench_llm.py --speed
    timeout_s: float = 120.0


class Settings(BaseModel):
    quality: QualityConfig = QualityConfig()
    asr: ASRConfig = ASRConfig()
    matching: MatchingConfig = MatchingConfig()
    crossmodal: CrossModalConfig = CrossModalConfig()
    focus: FocusConfig = FocusConfig()
    adherence: AdherenceConfig = AdherenceConfig()
    fluency: FluencyConfig = FluencyConfig()
    proficiency: ProficiencyConfig = ProficiencyConfig()
    scoring: ScoringConfig = ScoringConfig()
    llm: LLMConfig = LLMConfig()
    report: ReportConfig = ReportConfig()
    storage: StorageConfig = StorageConfig()
