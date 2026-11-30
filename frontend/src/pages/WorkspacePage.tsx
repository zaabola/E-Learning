import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Clock,
  FileText,
  Film,
  FolderPlus,
  Image as ImageIcon,
  Loader2,
  Music,
  Play,
  Sliders,
  StickyNote,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import { PipelineTracker } from "../components/PipelineTracker";
import type {
  CourseDetail,
  DepthLevel,
  LanguageCode,
  Modality,
  PipelineProgressEvent,
  VoiceCatalog,
} from "../types/educast";

interface WorkspacePageProps {
  onOpenEpisode: (episodeId: string) => void;
}

const MODALITY_BADGES: Record<Modality, { label: string; color: string; icon: React.ElementType }> = {
  video: { label: "VIDEO", color: "bg-purple-500/20 text-purple-300 border-purple-500/30", icon: Film },
  video_keyframe: { label: "KEYFRAME", color: "bg-purple-500/20 text-purple-300 border-purple-500/30", icon: Film },
  audio: { label: "AUDIO", color: "bg-teal-500/20 text-teal-300 border-teal-500/30", icon: Music },
  pdf: { label: "PDF", color: "bg-rose-500/20 text-rose-300 border-rose-500/30", icon: FileText },
  pptx: { label: "PPTX", color: "bg-orange-500/20 text-orange-300 border-orange-500/30", icon: FileText },
  docx: { label: "DOCX", color: "bg-blue-500/20 text-blue-300 border-blue-500/30", icon: FileText },
  txt: { label: "TEXT", color: "bg-slate-600/30 text-slate-200 border-slate-500/40", icon: FileText },
  raw_text: { label: "NOTES", color: "bg-amber-500/20 text-amber-300 border-amber-500/30", icon: StickyNote },
  image: { label: "IMAGE", color: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30", icon: ImageIcon },
};

export const WorkspacePage: React.FC<WorkspacePageProps> = ({ onOpenEpisode }) => {
  const [courses, setCourses] = useState<CourseDetail[]>([]);
  const [selectedCourseId, setSelectedCourseId] = useState<string>("");
  const [newTitle, setNewTitle] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [creating, setCreating] = useState(false);

  // Uploads & Notes
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [noteTitle, setNoteTitle] = useState("Lecture Study Notes");
  const [noteContent, setNoteContent] = useState("");
  const [addingNote, setAddingNote] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Generation Settings
  const [voices, setVoices] = useState<VoiceCatalog | null>(null);
  const [language, setLanguage] = useState<LanguageCode>("en");
  const [depth, setDepth] = useState<DepthLevel>("deep_dive");
  const [durationMin, setDurationMin] = useState<number>(4);
  const [teacherVoice, setTeacherVoice] = useState<string>("");
  const [studentVoice, setStudentVoice] = useState<string>("");
  const [focusPrompt, setFocusPrompt] = useState<string>("");
  const [enableFusion, setEnableFusion] = useState(true);
  const [enableCritic, setEnableCritic] = useState(true);
  const [enableDagPlanner, setEnableDagPlanner] = useState(true);

  // Pipeline SSE State
  const [generating, setGenerating] = useState(false);
  const [events, setEvents] = useState<PipelineProgressEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  const selectedCourse = courses.find((c) => c.course_id === selectedCourseId) || null;

  const estimatedWait = useMemo(() => {
    const sources = selectedCourse?.sources ?? [];
    const hasCachedStage23 = (selectedCourse?.episode_ids.length ?? 0) > 0 && !focusPrompt.trim();
    const unextractedAudioVideo = sources.filter(
      (s) => (s.modality === "video" || s.modality === "audio") && s.extracted_unit_count === 0
    ).length;
    const unextractedImages = sources.filter(
      (s) => s.modality === "image" && s.extracted_unit_count === 0
    ).length;

    let minSec = 0;
    let maxSec = 0;

    // Stage 1 (only if unextracted media remains)
    minSec += unextractedAudioVideo * 25 + unextractedImages * 6;
    maxSec += unextractedAudioVideo * 50 + unextractedImages * 12;

    // Stage 2 & 3 (cached if course already ran without new uploads)
    if (!hasCachedStage23) {
      minSec += enableFusion ? 35 : 2;
      maxSec += enableFusion ? 50 : 5;
      minSec += 20;
      maxSec += 35;
    }

    // Stage 4 Planner (14-22s) + Writer (~18-22s per 4-5 turns) + Batched Critic (25-40s)
    const targetTurns = Math.max(6, Math.round(durationMin * 3.4));
    const chapters = durationMin <= 3 ? 2 : durationMin <= 5.5 ? 3 : durationMin <= 9.5 ? 4 : 5;
    const rounds = Math.max(chapters, Math.ceil(targetTurns / 4.5));
    minSec += 14 + rounds * 18 + (enableCritic ? 25 : 0);
    maxSec += 22 + rounds * 22 + (enableCritic ? 40 : 0);

    // Stage 5 Parallel Edge-TTS (4x concurrent: ~0.7-1.1s per turn)
    minSec += Math.round(targetTurns * 0.7);
    maxSec += Math.round(targetTurns * 1.1);

    const fmt = (sec: number) =>
      sec < 60 ? `${sec}s` : `${(sec / 60).toFixed(1)} min`;
    return {
      rangeText: `${fmt(minSec)} – ${fmt(maxSec)}`,
      isWarmCached: hasCachedStage23,
    };
  }, [selectedCourse, durationMin, enableFusion, enableCritic, focusPrompt]);

  const refreshCourses = async (pickId?: string) => {
    const list = await api.listCourses();
    setCourses(list);
    if (pickId) {
      setSelectedCourseId(pickId);
    } else if (!selectedCourseId && list.length > 0) {
      setSelectedCourseId(list[0].course_id);
    }
  };

  useEffect(() => {
    void refreshCourses();
    api.getVoices().then(setVoices).catch(() => {});
    return () => {
      if (unsubRef.current) unsubRef.current();
    };
  }, []);

  useEffect(() => {
    if (!voices) return;
    const cat = voices[language];
    if (cat) {
      setTeacherVoice(cat.teacher[0]?.id ?? "");
      setStudentVoice(cat.student[0]?.id ?? "");
    }
  }, [language, voices]);

  const handleCreateCourse = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || creating) return;
    setCreating(true);
    setError(null);
    try {
      const created = await api.createCourse(newTitle.trim(), newDesc.trim());
      setNewTitle("");
      setNewDesc("");
      await refreshCourses(created.course_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create course");
    } finally {
      setCreating(false);
    }
  };

  const handleFilesSelected = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0 || !selectedCourseId) return;
    setUploading(true);
    setError(null);
    try {
      await api.uploadFiles(selectedCourseId, Array.from(fileList));
      await refreshCourses(selectedCourseId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload & Stage 1 extraction failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedCourseId || !noteContent.trim() || addingNote) return;
    setAddingNote(true);
    setError(null);
    try {
      await api.addNote(selectedCourseId, noteTitle.trim() || "Student Notes", noteContent);
      setNoteContent("");
      await refreshCourses(selectedCourseId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add notes");
    } finally {
      setAddingNote(false);
    }
  };

  const handleGenerate = async () => {
    if (!selectedCourseId || generating) return;
    setGenerating(true);
    setEvents([]);
    setError(null);
    if (unsubRef.current) unsubRef.current();

    try {
      const { job_id } = await api.triggerGeneration(selectedCourseId, {
        language,
        depth,
        target_duration_min: durationMin,
        teacher_voice: teacherVoice || null,
        student_voice: studentVoice || null,
        focus_prompt: focusPrompt.trim() || null,
        enable_fusion: enableFusion,
        enable_critic: enableCritic,
        enable_dag_planner: enableDagPlanner,
      });

      unsubRef.current = api.subscribeJobProgress(
        job_id,
        (ev) => {
          setEvents((prev) => [...prev, ev]);
          if (
            (ev.status === "completed" && ev.stage === 6) ||
            ev.status === "failed"
          ) {
            setGenerating(false);
            void refreshCourses(selectedCourseId);
          }
        },
        () => {
          setGenerating(false);
        }
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch pipeline");
      setGenerating(false);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Course Workspace & Multimodal Studio</h1>
          <p className="text-xs text-slate-400">
            Ingest videos, audio, PDFs, slides, images, and notes simultaneously for cross-modal fusion.
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Column: Course Selector + Create */}
        <div className="space-y-4 lg:col-span-4">
          <form
            onSubmit={handleCreateCourse}
            className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/90 p-4"
          >
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
              <FolderPlus className="h-4 w-4" />
              New Course Bundle
            </div>
            <input
              type="text"
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="e.g., Deep Learning — Backpropagation"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-amber-400 focus:outline-none"
            />
            <input
              type="text"
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              placeholder="Optional description or syllabus topic..."
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-amber-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={creating || !newTitle.trim()}
              className="w-full rounded-xl bg-amber-400 py-2 text-xs font-bold text-slate-950 transition hover:bg-amber-300 disabled:opacity-40"
            >
              {creating ? "Creating..." : "Create Course"}
            </button>
          </form>

          <div className="space-y-2 rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
              Saved Courses ({courses.length})
            </h3>
            {courses.length === 0 ? (
              <p className="text-xs text-slate-500">Create your first course above to begin.</p>
            ) : (
              <div className="space-y-2">
                {courses.map((c) => (
                  <button
                    key={c.course_id}
                    onClick={() => setSelectedCourseId(c.course_id)}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      c.course_id === selectedCourseId
                        ? "border-amber-400/60 bg-amber-400/10"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="text-xs font-bold text-white">{c.title}</div>
                    <div className="mt-1 flex items-center gap-3 font-mono text-[10px] text-slate-400">
                      <span>{c.sources.length} source(s)</span>
                      <span>{c.episode_ids.length} episode(s)</span>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Uploader, Notes & Generation Settings */}
        <div className="space-y-6 lg:col-span-8">
          {!selectedCourse ? (
            <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/50 p-10 text-center text-sm text-slate-400">
              Select or create a course bundle on the left to upload multimodal materials.
            </div>
          ) : (
            <>
              {/* Multi-File Drag & Drop Uploader */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-bold text-white">
                    1. Multimodal Ingestion — {selectedCourse.title}
                  </h2>
                  <span className="font-mono text-[11px] text-slate-400">
                    MP4 • MP3 • WAV • PDF • PPTX • DOCX • PNG/JPG • TXT
                  </span>
                </div>

                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    void handleFilesSelected(e.dataTransfer.files);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition ${
                    dragOver
                      ? "border-amber-400 bg-amber-400/10"
                      : "border-slate-700 bg-slate-950/50 hover:border-slate-500"
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept=".mp4,.mkv,.webm,.mp3,.wav,.m4a,.pdf,.pptx,.docx,.txt,.md,.png,.jpg,.jpeg,.webp"
                    onChange={(e) => void handleFilesSelected(e.target.files)}
                    className="hidden"
                  />
                  {uploading ? (
                    <div className="flex flex-col items-center gap-2 text-amber-300">
                      <Loader2 className="h-7 w-7 animate-spin" />
                      <span className="text-xs font-semibold">
                        Running Stage 1 Perception (OCR / ASR / Document Parsing)...
                      </span>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center gap-2 text-slate-300">
                      <UploadCloud className="h-8 w-8 text-amber-300" />
                      <span className="text-xs font-semibold">
                        Drag & drop heterogeneous course files here, or click to browse
                      </span>
                      <span className="text-[11px] text-slate-500">
                        Simultaneous multi-file ingestion with automatic per-file Stage 1 extraction
                      </span>
                    </div>
                  )}
                </div>

                {/* Uploaded File Badges */}
                {selectedCourse.sources.length > 0 && (
                  <div className="mt-4 space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Ingested Sources ({selectedCourse.sources.length})
                    </div>
                    <div className="grid gap-2 sm:grid-cols-2">
                      {selectedCourse.sources.map((src) => {
                        const badge = MODALITY_BADGES[src.modality] || MODALITY_BADGES.txt;
                        const Icon = badge.icon;
                        return (
                          <div
                            key={src.source_id}
                            className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2"
                          >
                            <div className="flex min-w-0 items-center gap-2">
                              <span
                                className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] ${badge.color}`}
                              >
                                <Icon className="h-3 w-3" />
                                {badge.label}
                              </span>
                              <span className="truncate text-xs text-slate-200">{src.filename}</span>
                            </div>
                            <span className="ml-2 shrink-0 font-mono text-[10px] text-emerald-300">
                              {src.extracted_unit_count} units
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Raw Student Notes / Focus Text */}
                <form onSubmit={handleAddNote} className="mt-4 space-y-2 border-t border-slate-800 pt-4">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-300">
                      Add Raw Student Notes / Markdown
                    </span>
                    <input
                      type="text"
                      value={noteTitle}
                      onChange={(e) => setNoteTitle(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 focus:border-amber-400 focus:outline-none"
                    />
                  </div>
                  <textarea
                    rows={3}
                    value={noteContent}
                    onChange={(e) => setNoteContent(e.target.value)}
                    placeholder="Paste lecture notes, key formulas, or study reminders..."
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 p-2.5 text-xs text-slate-200 placeholder-slate-500 focus:border-amber-400 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={addingNote || !noteContent.trim()}
                    className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-100 transition hover:bg-slate-700 disabled:opacity-40"
                  >
                    {addingNote ? "Extracting Note..." : "+ Attach Raw Note"}
                  </button>
                </form>
              </div>

              {/* Generation Settings */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 space-y-4">
                <div className="flex items-center gap-2 text-sm font-bold text-white">
                  <Sliders className="h-4 w-4 text-amber-300" />
                  2. Podcast Generation Settings
                </div>

                <div className="grid gap-4 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                      Language
                    </label>
                    <select
                      value={language}
                      onChange={(e) => setLanguage(e.target.value as LanguageCode)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                    >
                      <option value="en">English (EN)</option>
                      <option value="fr">Français (FR)</option>
                      <option value="ar">العربية (AR)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                      Pedagogical Depth
                    </label>
                    <select
                      value={depth}
                      onChange={(e) => setDepth(e.target.value as DepthLevel)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                    >
                      <option value="overview">Overview (Intuitive)</option>
                      <option value="deep_dive">Deep Dive (Formulas & Edge Cases)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                      Target Duration: <span className="text-amber-300">{durationMin} min</span>
                    </label>
                    <input
                      type="range"
                      min={2}
                      max={12}
                      step={1}
                      value={durationMin}
                      onChange={(e) => setDurationMin(Number(e.target.value))}
                      className="mt-2 w-full accent-amber-400"
                    />
                  </div>
                </div>

                {/* Character Voices */}
                {voices && voices[language] && (
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                        The Teacher Voice
                      </label>
                      <select
                        value={teacherVoice}
                        onChange={(e) => setTeacherVoice(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                      >
                        {voices[language].teacher.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                        The Curious Student Voice
                      </label>
                      <select
                        value={studentVoice}
                        onChange={(e) => setStudentVoice(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                      >
                        {voices[language].student.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                )}

                <div>
                  <label className="mb-1 block text-[11px] font-semibold text-slate-400">
                    Optional Custom Focus Prompt
                  </label>
                  <input
                    type="text"
                    value={focusPrompt}
                    onChange={(e) => setFocusPrompt(e.target.value)}
                    placeholder="e.g., Emphasize intuition behind chain rule and compare slide 4 with lecture notes"
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500"
                  />
                </div>

                {/* Research Module Switches */}
                <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-300">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={enableFusion}
                      onChange={(e) => setEnableFusion(e.target.checked)}
                      className="accent-amber-400"
                    />
                    Stage 2 Semantic Fusion
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={enableDagPlanner}
                      onChange={(e) => setEnableDagPlanner(e.target.checked)}
                      className="accent-amber-400"
                    />
                    Stage 3 DAG Planner
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={enableCritic}
                      onChange={(e) => setEnableCritic(e.target.checked)}
                      className="accent-amber-400"
                    />
                    Stage 4 NLI Critic Guardrail
                  </label>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs">
                  <span className="inline-flex items-center gap-2 text-slate-300">
                    <Clock className="h-3.5 w-3.5 text-amber-300" />
                    Estimated wait time: <strong className="font-mono text-amber-300">{estimatedWait.rangeText}</strong>
                  </span>
                  <span className="font-mono text-[10px] text-teal-300">
                    {estimatedWait.isWarmCached
                      ? "Stage 2/3 Cached • GPU Ollama KV-Cache + Batched Critic"
                      : "GPU Ollama + Batched Critic + 4× Parallel TTS"}
                  </span>
                </div>

                <button
                  onClick={handleGenerate}
                  disabled={generating || selectedCourse.sources.length === 0}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-amber-400 to-teal-400 py-3 text-sm font-extrabold text-slate-950 shadow-lg transition hover:brightness-110 disabled:opacity-40"
                >
                  {generating ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Running 6-Stage Multimodal Agentic Pipeline...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      Generate Grounded 16-Bit Podcast Episode
                    </>
                  )}
                </button>
              </div>

              {/* Real-time Stage 1 -> Stage 6 SSE Tracker */}
              {events.length > 0 && (
                <PipelineTracker events={events} onOpenEpisode={onOpenEpisode} />
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
