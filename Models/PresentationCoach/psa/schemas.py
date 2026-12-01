"""Data contracts shared by every stage.

Rules encoded here (spec v1.1):
- ``capture_mode`` is metadata only; no scoring rule may read it (spec 5.2).
- Raw ASR word probabilities are kept as ``raw_probability`` and are never
  presented as calibrated confidence (spec 8 / Stage 8).
- A ``DimensionAssessment`` with insufficient reliability cannot carry a band.
- ``provisional_cefr`` does not exist anywhere: CEFR is out of scope until
  calibrated against trained human raters (spec 7, Stage 7).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class CaptureMode(str, Enum):
    MICROPHONE = "microphone"
    UPLOAD = "upload"


class ValidationStatus(str, Enum):
    OK = "ok"
    WARNING = "warning"          # analysable, but results carry a quality warning
    INSUFFICIENT = "insufficient"  # quality gate failed: no scores, no report


class Reliability(str, Enum):
    SUFFICIENT = "sufficient"
    LIMITED = "limited"
    INSUFFICIENT = "insufficient"


class Tone(str, Enum):
    NEUTRAL = "neutral"
    PLAYFUL = "playful"


# --------------------------------------------------------------------------- Stage 1


class AudioObject(BaseModel):
    """Identical for microphone and upload (spec 5.2 'Shared processing pipeline')."""

    path: str                       # normalised 16 kHz mono WAV used by every stage
    original_path: str | None = None
    duration_s: float
    sample_rate: int
    channels: int                   # channel count of the ORIGINAL input
    capture_mode: CaptureMode
    validation_status: ValidationStatus = ValidationStatus.OK
    warnings: list[str] = Field(default_factory=list)
    speech_segments: list[tuple[float, float]] = Field(default_factory=list)
    speech_ratio: float | None = None   # VAD speech time / total time
    rms_dbfs: float | None = None
    clipping_ratio: float | None = None
    snr_db: float | None = None         # rough: speech-region vs non-speech energy


class ScriptDocument(BaseModel):
    text: str                       # cleaned text, paragraphs separated by blank lines
    paragraphs: list[str]
    source_format: str              # txt | docx | pdf | pasted
    english_likelihood: float       # stopword-based heuristic in [0, 1]
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- Stage 2


class WordToken(BaseModel):
    text: str
    start: float
    end: float
    raw_probability: float | None = None  # ASR's own token probability; NOT calibrated
    is_filler: bool = False


class Transcript(BaseModel):
    language: str = "en"
    text: str
    words: list[WordToken]
    model_id: str
    corrected_by_user: bool = False

    @property
    def content_words(self) -> list[WordToken]:
        return [w for w in self.words if not w.is_filler]


# --------------------------------------------------------------------------- Stages 3-4


class IdeaType(str, Enum):
    MAIN_CLAIM = "main_claim"
    SUPPORTING = "supporting_point"
    EXAMPLE = "example"
    LIMITATION = "limitation"
    CONCLUSION = "conclusion"
    INTRODUCTION = "introduction"
    PROCEDURAL = "procedural"   # "thank you", "any questions" – never counted as an idea
    HEADING = "heading"         # title / section heading of a structured document (weight 0)
    TABLE_ROW = "table_row"     # flattened table row of a structured document (one idea)
    OTHER = "other"


class IdeaUnit(BaseModel):
    id: str                       # S1.. for script, O1.. for spoken
    source: str                   # "script" | "speech"
    text: str
    idea_type: IdeaType = IdeaType.OTHER
    position: int                 # 0-based order inside its source
    sentence_index: int
    sentence_text: str            # original sentence, for traceability
    weight: float = 1.0           # equal weights unless a teacher rubric says otherwise
    start: float | None = None    # spoken units only
    end: float | None = None
    min_raw_probability: float | None = None  # lowest ASR word probability in the unit
    section: int | None = None    # script only: 0-based section (psa.stages.structure)


# --------------------------------------------------------------------------- Stage 5


class MatchLabel(str, Enum):
    EQUIVALENT = "equivalent"
    PARTIAL = "partial"
    CONTRADICTION = "contradiction"
    NOT_DETECTED = "not_detected"
    ADDITIONAL = "additional"
    UNCERTAIN = "uncertain"


class MatchResult(BaseModel):
    script_id: str | None            # None for ADDITIONAL
    spoken_ids: list[str] = Field(default_factory=list)  # one script idea may span 2 spoken units
    label: MatchLabel
    similarity: float | None = None  # retrieval cosine similarity (not a probability)
    verifier_scores: dict[str, float] | None = None  # raw verifier outputs, uncalibrated
    verifier_id: str | None = None
    rationale: str = ""
    # Cross-modal fusion (psa.stages.crossmodal): what each modality path said on its own
    text_label: MatchLabel | None = None
    audio_label: MatchLabel | None = None


class AudioJudgement(BaseModel):
    """Stage 5, audio path: the audio-language model heard the recording itself (no transcript)
    and labelled one script idea. ``label`` is a raw model output, never a confidence."""

    script_id: str
    label: MatchLabel                # EQUIVALENT | PARTIAL | CONTRADICTION | NOT_DETECTED
    heard: str = ""                  # the model's own rendering of the closest words it heard
    # share of the content words of ``heard`` that also occur in the ASR transcript: a raw
    # cross-modal grounding check (low = the audio model may have imagined the words)
    heard_in_transcript: float | None = None
    window: tuple[float, float] | None = None  # audio window (s) the decision came from
    model_id: str


class CrossModalSummary(BaseModel):
    """How the text path (ASR + NLI) and the audio path (audio-language model) agree."""

    audio_model_id: str
    fusion_rule: str
    n_ideas: int
    n_agree: int
    # raw rate, not a confidence: n_agree / n_checked for scope "all"; for scope "priority"
    # over the checked ideas the text path had decided (biased to hard ideas); None if none
    agreement_rate: float | None
    disagreements: list[str] = Field(default_factory=list)  # script ids
    scope: str = "all"               # "all" | "priority" ideas sent to the audio model
    n_checked: int = 0               # ideas the audio model labelled
    n_cached: int = 0                # of those, answers re-used from the session cache (P7)
    n_windows: int = 1
    audio_seconds: float = 0.0       # compute time of the audio path
    error: str | None = None         # audio path failed -> text path only


# --------------------------------------------------------------------------- Stage 6


ADHERENCE_FRAMING_NOTE = (
    "These indicators describe how the recording relates to the submitted script. "
    "They do not measure effort, honesty, memorisation or how much the student prepared."
)


class AdherenceLabel(str, Enum):
    CLOSELY_FOLLOWS = "Closely follows the prepared script"
    PARAPHRASING = "Follows the script with paraphrasing"
    PARTIAL = "Partially follows the script"
    VARIATION = "Substantial content variation"
    INSUFFICIENT = "Insufficient evidence"


class Organisation(str, Enum):
    PRESERVED = "preserved"
    PARTLY_CHANGED = "partly changed"
    SUBSTANTIALLY_CHANGED = "substantially changed"
    NOT_ASSESSABLE = "not assessable"


class AdherenceIndicators(BaseModel):
    n_script_ideas: int
    n_spoken_ideas: int
    label_counts: dict[str, int]
    covered_rate: float              # EQUIVALENT / script ideas (weighted)
    partial_rate: float              # PARTIAL / script ideas
    not_detected_rate: float
    contradiction_rate: float
    uncertain_rate: float
    additional_count: int
    order_discordant_ratio: float | None  # discordant pairs / comparable pairs of matched ideas
    organisation: Organisation
    mean_lexical_overlap: float | None    # word overlap of matched pairs: separates verbatim from paraphrase
    adherence_label: AdherenceLabel
    reliability: Reliability
    framing_note: str = ADHERENCE_FRAMING_NOTE


class FocusDecision(BaseModel):
    """Full talk vs pitch (psa.stages.pitch). ``chosen_by`` = "user" or "auto"."""

    mode: str                        # "full" | "pitch"
    chosen_by: str
    script_minutes: float            # script words / FocusConfig.words_per_minute
    recording_minutes: float
    ratio: float                     # script_minutes / recording_minutes


class SectionCoverage(BaseModel):
    section: int
    title: str
    status: str                      # covered | contradicted | partly | uncertain | not_covered
    n_ideas: int
    matched_ids: list[str] = Field(default_factory=list)


class PitchCoverage(BaseModel):
    """Pitch mode: which sections of the full presentation the pitch covered. Separate
    counts, never one combined score (same rule as AdherenceIndicators)."""

    n_sections: int
    covered: int
    partly: int
    contradicted: int
    uncertain: int
    not_covered: int
    covered_rate: float              # covered / n_sections
    label: str
    sections: list[SectionCoverage] = Field(default_factory=list)
    framing_note: str = ""


# --------------------------------------------------------------------------- Stages 7-8


class Dimension(str, Enum):
    GRAMMAR = "grammar_accuracy"
    VOCABULARY = "vocabulary_range"
    FLUENCY = "fluency"
    PRONUNCIATION = "pronunciation_intelligibility"
    COHERENCE = "coherence_organisation"


class EvidenceRecord(BaseModel):
    id: str                          # E1, E2 ... referenced by the report
    dimension: Dimension
    kind: str                        # e.g. "speech_rate", "grammar_issue", "long_pause"
    description: str
    value: float | None = None
    unit: str | None = None
    excerpt: str | None = None       # verbatim transcript excerpt
    start: float | None = None
    end: float | None = None
    source: str                      # "transcript" | "audio" | "transcript+timestamps"
    model_id: str
    uncertain: bool = False          # e.g. overlaps low-probability ASR words
    human_review: bool = False
    observed: bool = True            # False = "possible issue", not an observed one


class DimensionAssessment(BaseModel):
    dimension: Dimension
    band: int | None = None          # 1..4 project rubric band; None when not assessable
    band_label: str | None = None
    reliability: Reliability
    calibrated: bool = False         # True only if mapped against human ratings
    evidence_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_band_without_evidence(self) -> "DimensionAssessment":
        if self.reliability == Reliability.INSUFFICIENT and self.band is not None:
            raise ValueError("A band cannot be set when reliability is insufficient.")
        if self.band is not None and not 1 <= self.band <= 4:
            raise ValueError("band must be in 1..4")
        return self


# --------------------------------------------------------------------------- Stage 9


class MatchView(BaseModel):
    """Flattened, human-readable match used in the report payload."""

    script_id: str | None
    script_text: str | None
    label: MatchLabel
    spoken_text: str | None
    start: float | None
    end: float | None


class ReportPayload(BaseModel):
    """The ONLY input the report LLM sees. No audio, no raw scores to invent from."""

    title: str | None
    tone: Tone
    joke_allowed: bool
    adherence: AdherenceIndicators
    matches: list[MatchView]
    dimensions: list[DimensionAssessment]
    evidence: list[EvidenceRecord]
    warnings: list[str]
    rubric: dict[str, list[str]]
    max_improvements: int = 3
    pitch: PitchCoverage | None = None   # pitch mode: section coverage replaces idea detail


class ReportItem(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class Improvement(BaseModel):
    issue: str
    example: str | None = None       # must be a verbatim transcript excerpt if given
    why_it_matters: str
    hint: str
    evidence_ids: list[str]


class Report(BaseModel):
    headline: str
    script_comparison: ReportItem
    strengths: list[ReportItem]
    improvements: list[Improvement] = Field(max_length=3)
    mini_challenge: str
    encouragement: str
    joke: str | None = None
    limitations: list[str] = Field(default_factory=list)
    generator_id: str = ""


class PipelineStatus(str, Enum):
    OK = "ok"
    WARNING = "warning"
    INSUFFICIENT = "insufficient"


class PipelineResult(BaseModel):
    status: PipelineStatus
    warnings: list[str] = Field(default_factory=list)
    audio: AudioObject | None = None
    script: ScriptDocument | None = None
    transcript: Transcript | None = None
    script_ideas: list[IdeaUnit] = Field(default_factory=list)
    spoken_ideas: list[IdeaUnit] = Field(default_factory=list)
    matches: list[MatchResult] = Field(default_factory=list)
    audio_judgements: list[AudioJudgement] = Field(default_factory=list)
    crossmodal: CrossModalSummary | None = None
    adherence: AdherenceIndicators | None = None
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    dimensions: list[DimensionAssessment] = Field(default_factory=list)
    report: Report | None = None
    report_markdown: str | None = None
    report_info: dict = Field(default_factory=dict)  # LLM attempts, validation errors, fallback
    # psa.stages.structure: {"structured": bool, "sections": [titles], "counts": {kind: n}}
    script_structure: dict = Field(default_factory=dict)
    focus: FocusDecision | None = None
    pitch: PitchCoverage | None = None   # only when focus.mode == "pitch"
    notes: list[str] = Field(default_factory=list)  # informational, never change the status
    # Progressive results (app): steps still to run by Pipeline.finish(): "audio", "report".
    # Empty = complete. ``context`` keeps what finish() needs (tone, title, focus, work_dir).
    pending: list[str] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)
    timings_s: dict[str, float] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
