import type {
  AskPodcastResponse,
  CourseDetail,
  CourseSource,
  EpisodeManifest,
  EvaluationDashboardData,
  GenerationConfig,
  HealthInfo,
  LanguageCode,
  PipelineProgressEvent,
  VoiceCatalog,
} from "../types/educast";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => jsonFetch<HealthInfo>("/api/health"),

  getVoices: () => jsonFetch<VoiceCatalog>("/api/voices"),

  listCourses: () => jsonFetch<CourseDetail[]>("/api/courses"),

  getCourse: (courseId: string) => jsonFetch<CourseDetail>(`/api/courses/${courseId}`),

  createCourse: (title: string, description: string) =>
    jsonFetch<CourseDetail>("/api/courses", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description }),
    }),

  deleteCourse: (courseId: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/courses/${courseId}`, { method: "DELETE" }),

  uploadFiles: async (courseId: string, files: File[]): Promise<CourseSource[]> => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("extract_immediately", "true");
    return jsonFetch<CourseSource[]>(`/api/courses/${courseId}/upload`, {
      method: "POST",
      body: fd,
    });
  },

  addNote: async (courseId: string, title: string, content: string): Promise<CourseSource> => {
    const fd = new FormData();
    fd.append("title", title);
    fd.append("content", content);
    fd.append("extract_immediately", "true");
    return jsonFetch<CourseSource>(`/api/courses/${courseId}/notes`, {
      method: "POST",
      body: fd,
    });
  },

  triggerGeneration: (courseId: string, config: GenerationConfig) =>
    jsonFetch<{ job_id: string; course_id: string; status: string }>(
      `/api/courses/${courseId}/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      }
    ),

  subscribeJobProgress: (
    jobId: string,
    onEvent: (ev: PipelineProgressEvent) => void,
    onError?: (err: Event) => void
  ): (() => void) => {
    const es = new EventSource(`/api/jobs/${jobId}/stream`);
    es.addEventListener("progress", (evt: MessageEvent) => {
      try {
        const parsed = JSON.parse(evt.data) as PipelineProgressEvent;
        onEvent(parsed);
        if (
          (parsed.status === "completed" && parsed.stage === 6) ||
          parsed.status === "failed"
        ) {
          es.close();
        }
      } catch (e) {
        console.error("Failed to parse SSE progress event", e);
      }
    });
    es.onerror = (err) => {
      if (onError) onError(err);
      es.close();
    };
    return () => es.close();
  },

  listEpisodes: (courseId?: string) =>
    jsonFetch<EpisodeManifest[]>(
      courseId ? `/api/episodes?course_id=${encodeURIComponent(courseId)}` : "/api/episodes"
    ),

  getEpisode: (episodeId: string) => jsonFetch<EpisodeManifest>(`/api/episodes/${episodeId}`),

  askPodcast: (payload: {
    course_id: string;
    episode_id?: string;
    question: string;
    language: LanguageCode;
    active_turn_id?: string;
  }) =>
    jsonFetch<AskPodcastResponse>("/api/rag/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  askPodcastVoice: async (payload: {
    course_id: string;
    episode_id?: string;
    language: LanguageCode;
    active_turn_id?: string;
    speak_answer?: boolean;
    audio: Blob;
    filename?: string;
  }): Promise<AskPodcastResponse> => {
    const fd = new FormData();
    fd.append("audio", payload.audio, payload.filename ?? "voice_question.webm");
    fd.append("course_id", payload.course_id);
    if (payload.episode_id) fd.append("episode_id", payload.episode_id);
    fd.append("language", payload.language);
    if (payload.active_turn_id) fd.append("active_turn_id", payload.active_turn_id);
    fd.append("speak_answer", String(payload.speak_answer ?? true));
    return jsonFetch<AskPodcastResponse>("/api/rag/ask-voice", {
      method: "POST",
      body: fd,
    });
  },

  getSourceTextPreview: (sourceId: string, opts?: { page?: number; slide?: number }) => {
    const params = new URLSearchParams();
    if (opts?.page != null) params.set("page", String(opts.page));
    if (opts?.slide != null) params.set("slide", String(opts.slide));
    const qs = params.toString() ? `?${params.toString()}` : "";
    return jsonFetch<{
      source_id: string;
      filename: string;
      modality: string;
      units: Array<{ unit_id: string; text: string; provenance: Record<string, unknown> }>;
    }>(`/api/courses/sources/${sourceId}/text-preview${qs}`);
  },

  getEvaluationDashboard: () =>
    jsonFetch<EvaluationDashboardData>("/api/evaluation/dashboard"),

  runAblations: (courseId: string, language: LanguageCode = "en") =>
    jsonFetch<Record<string, unknown>>("/api/evaluation/ablations/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        course_id: courseId,
        language,
        run_fusion_ablation: true,
        run_critic_ablation: true,
        run_dag_ablation: true,
      }),
    }),
};
