from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Modality(str, Enum):
    VIDEO = "video"
    VIDEO_KEYFRAME = "video_keyframe"
    AUDIO = "audio"
    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    TXT = "txt"
    IMAGE = "image"
    RAW_TEXT = "raw_text"


class LanguageCode(str, Enum):
    EN = "en"
    FR = "fr"
    AR = "ar"


class DepthLevel(str, Enum):
    OVERVIEW = "overview"
    DEEP_DIVE = "deep_dive"


class SpeakerRole(str, Enum):
    TEACHER = "teacher"
    STUDENT = "student"


class EmotionTag(str, Enum):
    EXPLAINING = "explaining"
    CURIOUS = "curious"
    EXCITED = "excited"
    THINKING = "thinking"


# ---------------------------------------------------------------------------
# Strict Traceability & Stage 1 Perception Schemas
# ---------------------------------------------------------------------------

class ProvenancePointer(BaseModel):
    source_id: str
    source_file: str
    modality: Modality
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    bounding_box: Optional[List[float]] = None  # [x1, y1, x2, y2] in pixels or normalized
    keyframe_path: Optional[str] = None
    speaker_label: Optional[str] = None
    heading_path: Optional[str] = None


class ExtractedUnit(BaseModel):
    unit_id: str
    course_id: str
    text: str
    modality: Modality
    provenance: ProvenancePointer
    normalized_position: float = Field(0.0, ge=0.0, le=1.0)
    token_count: int = 0
    has_formula: bool = False
    heading_level: Optional[int] = None
    ocr_confidence: Optional[float] = None
    vlm_description: Optional[str] = None
    word_timestamps: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 2: Cross-Modal Semantic Alignment & Fusion Schemas
# ---------------------------------------------------------------------------

class AlignedVisualAnchor(BaseModel):
    speech_unit_id: str
    visual_unit_id: str
    affinity_score: float
    semantic_similarity: float
    proximity_score: float
    lexical_overlap: float
    visual_provenance: ProvenancePointer


class ContradictionFlag(BaseModel):
    unit_a_id: str
    unit_b_id: str
    source_a: str
    source_b: str
    text_a: str
    text_b: str
    contradiction_score: float
    provenance_a: ProvenancePointer
    provenance_b: ProvenancePointer


class FusedKnowledgeCluster(BaseModel):
    cluster_id: str
    course_id: str
    canonical_text: str
    synthesized_text: str
    member_unit_ids: List[str]
    modalities: List[Modality]
    provenance_pointers: List[ProvenancePointer]
    aligned_visuals: List[AlignedVisualAnchor] = Field(default_factory=list)
    contradictions: List[ContradictionFlag] = Field(default_factory=list)
    richness_score: float = 0.0
    structural_centrality: float = 0.0
    cross_modal_repetition: float = 0.0
    instructional_emphasis: float = 0.0
    importance_score: float = 0.0
    token_count: int = 0


class FusionMetrics(BaseModel):
    raw_unit_count: int
    fused_cluster_count: int
    raw_token_count: int
    fused_token_count: int
    compression_ratio: float
    cross_modal_alignments: int
    contradictions_flagged: int
    ingested_modalities: List[str]
    modality_coverage_index: float


# ---------------------------------------------------------------------------
# Stage 3: Structured Educational Knowledge Graph (DAG)
# ---------------------------------------------------------------------------

class ConceptNode(BaseModel):
    concept_id: str
    name: str
    formal_definition: str
    formulas_latex: List[str] = Field(default_factory=list)
    concrete_examples: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    difficulty_level: int = Field(1, ge=1, le=5)
    importance_score: float = 0.5
    source_cluster_ids: List[str] = Field(default_factory=list)
    citations: List[ProvenancePointer] = Field(default_factory=list)
    contradiction_notes: List[str] = Field(default_factory=list)


class PrerequisiteEdge(BaseModel):
    source_concept_id: str
    target_concept_id: str
    weight: float = 1.0
    rationale: str = ""


class EducationalKnowledgeGraph(BaseModel):
    course_id: str
    title: str
    concepts: List[ConceptNode]
    edges: List[PrerequisiteEdge]
    topological_order: List[str]
    cycles_broken: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Stage 4: Agentic Planning, Dialogue Writing & Critic Verification
# ---------------------------------------------------------------------------

class ChapterPlan(BaseModel):
    chapter_index: int
    title: str
    pedagogical_stage: Literal["foundations", "core_mechanics", "edge_cases_and_examples", "synthesis"]
    concept_ids: List[str]
    target_turns: int
    target_words: int = 180
    learning_objectives: List[str] = Field(default_factory=list)


class PodcastPlan(BaseModel):
    episode_title: str
    language: LanguageCode
    depth: DepthLevel
    chapters: List[ChapterPlan]


class ClaimVerification(BaseModel):
    claim: str
    nli_score: float
    contradiction_prob: float
    semantic_score: float
    symbolic_score: float
    combined_score: float
    supporting_evidence: str = ""


class VerifiedDialogueTurn(BaseModel):
    turn_id: str
    chapter: str
    speaker: SpeakerRole
    emotion: EmotionTag
    text: str
    concept_ids: List[str] = Field(default_factory=list)
    citations: List[ProvenancePointer] = Field(default_factory=list)
    groundedness_score: float = 1.0
    claim_verifications: List[ClaimVerification] = Field(default_factory=list)
    regeneration_attempts: int = 0
    critic_intervened: bool = False
    trigger_emote: Optional[Literal["!", "?", "bulb", "note"]] = None


# ---------------------------------------------------------------------------
# Stage 5 & 6: Synchronized Audio-Visual Episode Manifest
# ---------------------------------------------------------------------------

class CitationSummary(BaseModel):
    source_id: str
    source_file: str
    modality: Modality
    page: Optional[int] = None
    slide: Optional[int] = None
    timestamp: Optional[float] = None
    timestamp_end: Optional[float] = None
    bounding_box: Optional[List[float]] = None
    keyframe_url: Optional[str] = None


class EpisodeTurn(BaseModel):
    turn_id: str
    speaker: SpeakerRole
    emotion: EmotionTag
    text: str
    audio_url: str
    start_time: float
    end_time: float
    duration: float
    chapter: str
    groundedness_score: float
    regeneration_attempts: int = 0
    trigger_emote: Optional[Literal["!", "?", "bulb", "note"]] = None
    citations: List[CitationSummary] = Field(default_factory=list)


class ChapterMarker(BaseModel):
    title: str
    start_time: float
    end_time: float
    turn_start_index: int
    turn_end_index: int


class EpisodeMetrics(BaseModel):
    mean_groundedness_score: float
    unsupported_claim_rate: float
    citation_traceability_precision: float
    compression_ratio: float
    modality_coverage_index: float
    dag_prerequisite_violation_rate: float
    total_regenerations: int
    total_turns: int
    total_duration_sec: float
    stage_timings_sec: Dict[str, float] = Field(default_factory=dict)


class EpisodeManifest(BaseModel):
    episode_id: str
    course_id: str
    title: str
    language: LanguageCode
    depth: DepthLevel
    created_at: str = Field(default_factory=utc_now_iso)
    total_duration: float
    chapters: List[ChapterMarker]
    turns: List[EpisodeTurn]
    metrics: EpisodeMetrics
    knowledge_graph_summary: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# API Request / Response Models
# ---------------------------------------------------------------------------

class CourseCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = ""


class CourseSource(BaseModel):
    source_id: str
    course_id: str
    filename: str
    modality: Modality
    file_path: str
    file_size_bytes: int
    extracted_unit_count: int = 0
    uploaded_at: str = Field(default_factory=utc_now_iso)


class CourseDetail(BaseModel):
    course_id: str
    title: str
    description: str
    created_at: str
    sources: List[CourseSource] = Field(default_factory=list)
    episode_ids: List[str] = Field(default_factory=list)


class GenerationConfig(BaseModel):
    language: LanguageCode = LanguageCode.EN
    depth: DepthLevel = DepthLevel.DEEP_DIVE
    target_duration_min: float = Field(4.0, ge=1.0, le=20.0)
    teacher_voice: Optional[str] = None
    student_voice: Optional[str] = None
    focus_prompt: Optional[str] = None
    # Ablation switches (all enabled in production)
    enable_fusion: bool = True
    enable_critic: bool = True
    enable_dag_planner: bool = True


class PipelineProgressEvent(BaseModel):
    job_id: str
    course_id: str
    stage: int = Field(..., ge=0, le=6)
    stage_name: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_pct: float = Field(0.0, ge=0.0, le=100.0)
    message: str
    episode_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class AskPodcastRequest(BaseModel):
    course_id: str
    episode_id: Optional[str] = None
    question: str = Field(..., min_length=2, max_length=1500)
    language: LanguageCode = LanguageCode.EN
    active_turn_id: Optional[str] = None


class AskPodcastResponse(BaseModel):
    answer: str
    groundedness_score: float
    citations: List[CitationSummary]
    related_concepts: List[str] = Field(default_factory=list)
    critic_verified: bool = True
    input_modality: Literal["text", "voice"] = "text"
    audio_model: Optional[str] = None
    heard_summary: Optional[str] = None
    question_audio_url: Optional[str] = None
    answer_audio_url: Optional[str] = None


class AblationRunRequest(BaseModel):
    course_id: str
    language: LanguageCode = LanguageCode.EN
    run_fusion_ablation: bool = True
    run_critic_ablation: bool = True
    run_dag_ablation: bool = True
