export type Modality =
  | "video"
  | "video_keyframe"
  | "audio"
  | "pdf"
  | "pptx"
  | "docx"
  | "txt"
  | "image"
  | "raw_text";

export type LanguageCode = "en" | "fr" | "ar";
export type DepthLevel = "overview" | "deep_dive";
export type SpeakerRole = "teacher" | "student";
export type EmotionTag = "explaining" | "curious" | "excited" | "thinking";
export type EmoteKind = "!" | "?" | "bulb" | "note" | null;

export interface CourseSource {
  source_id: string;
  course_id: string;
  filename: string;
  modality: Modality;
  file_path: string;
  file_size_bytes: number;
  extracted_unit_count: number;
  uploaded_at: string;
}

export interface CourseDetail {
  course_id: string;
  title: string;
  description: string;
  created_at: string;
  sources: CourseSource[];
  episode_ids: string[];
}

export interface CitationSummary {
  source_id: string;
  source_file: string;
  modality: Modality;
  page?: number | null;
  slide?: number | null;
  timestamp?: number | null;
  timestamp_end?: number | null;
  bounding_box?: number[] | null;
  keyframe_url?: string | null;
}

export interface EpisodeTurn {
  turn_id: string;
  speaker: SpeakerRole;
  emotion: EmotionTag;
  text: string;
  audio_url: string;
  start_time: number;
  end_time: number;
  duration: number;
  chapter: string;
  groundedness_score: number;
  regeneration_attempts: number;
  trigger_emote?: EmoteKind;
  citations: CitationSummary[];
}

export interface ChapterMarker {
  title: string;
  start_time: number;
  end_time: number;
  turn_start_index: number;
  turn_end_index: number;
}

export interface EpisodeMetrics {
  mean_groundedness_score: number;
  unsupported_claim_rate: number;
  citation_traceability_precision: number;
  compression_ratio: number;
  modality_coverage_index: number;
  dag_prerequisite_violation_rate: number;
  total_regenerations: number;
  total_turns: number;
  total_duration_sec: number;
  stage_timings_sec: Record<string, number>;
}

export interface EpisodeManifest {
  episode_id: string;
  course_id: string;
  title: string;
  language: LanguageCode;
  depth: DepthLevel;
  created_at: string;
  total_duration: number;
  chapters: ChapterMarker[];
  turns: EpisodeTurn[];
  metrics: EpisodeMetrics;
  knowledge_graph_summary: {
    concept_count?: number;
    edge_count?: number;
    cycles_broken?: number;
    topological_order?: string[];
  };
}

export interface GenerationConfig {
  language: LanguageCode;
  depth: DepthLevel;
  target_duration_min: number;
  teacher_voice?: string | null;
  student_voice?: string | null;
  focus_prompt?: string | null;
  enable_fusion?: boolean;
  enable_critic?: boolean;
  enable_dag_planner?: boolean;
}

export interface PipelineProgressEvent {
  job_id: string;
  course_id: string;
  stage: number;
  stage_name: string;
  status: "queued" | "running" | "completed" | "failed";
  progress_pct: number;
  message: string;
  episode_id?: string | null;
  details: Record<string, unknown>;
  timestamp: string;
}

export interface AskPodcastResponse {
  answer: string;
  groundedness_score: number;
  citations: CitationSummary[];
  related_concepts: string[];
  critic_verified: boolean;
  input_modality?: "text" | "voice";
  audio_model?: string | null;
  heard_summary?: string | null;
  question_audio_url?: string | null;
  answer_audio_url?: string | null;
}

export interface VoiceOption {
  id: string;
  label: string;
}

export type VoiceCatalog = Record<
  LanguageCode,
  {
    teacher: VoiceOption[];
    student: VoiceOption[];
  }
>;

export interface HealthInfo {
  status: string;
  device: string;
  llm_configured: boolean;
  vlm_configured: boolean;
  audio_llm_configured: boolean;
  llm_model: string;
  vlm_model: string;
  audio_llm_model: string;
  embedding_model: string;
  nli_model: string;
  tts_provider: string;
}

export interface EvaluationDashboardData {
  summary: {
    total_episodes: number;
    mean_groundedness_score: number;
    mean_compression_ratio: number;
    mean_modality_coverage_index: number;
    mean_unsupported_claim_rate: number;
    mean_dag_violation_rate: number;
    total_critic_regenerations: number;
  };
  episodes: Array<{
    episode_id: string;
    course_id: string;
    title: string;
    language: LanguageCode;
    depth: DepthLevel;
    total_duration: number;
    created_at: string;
    metrics: EpisodeMetrics;
  }>;
  ablations: Array<Record<string, unknown>>;
}
