import React from "react";
import { CheckCircle2, Circle, Loader2, XCircle } from "lucide-react";
import type { PipelineProgressEvent } from "../types/educast";

const STAGES = [
  { id: 1, title: "Stage 1: Perception", desc: "Gemma 4 E2B Native Audio, OpenCV Keyframes, RapidOCR, Qwen2.5-VL, PyMuPDF" },
  { id: 2, title: "Stage 2: Semantic Fusion", desc: "BGE-M3 Alignment, Clustering, Deduplication, NLI Contradictions, PageRank" },
  { id: 3, title: "Stage 3: Knowledge DAG", desc: "Concept Extraction, LaTeX Formulas, Cycle-Breaking & Topo-Sort" },
  { id: 4, title: "Stage 4: Agentic Script & Critic", desc: "Planner -> Dialogue Writer -> NLI/Embedding Critic Guardrail" },
  { id: 5, title: "Stage 5: Multilingual TTS", desc: "Expressive EN/FR/AR Teacher & Student Voices + Exact Timings" },
  { id: 6, title: "Stage 6: Sync Manifest", desc: "GBA Timeline Payload, Citations & Quantitative Telemetry" },
];

interface PipelineTrackerProps {
  events: PipelineProgressEvent[];
  onOpenEpisode?: (episodeId: string) => void;
}

export const PipelineTracker: React.FC<PipelineTrackerProps> = ({
  events,
  onOpenEpisode,
}) => {
  const latest = events[events.length - 1];
  const failed = latest?.status === "failed";
  const completedEpisodeId = events.find((e) => e.episode_id)?.episode_id;

  const getStageState = (stageId: number): "pending" | "running" | "completed" | "failed" => {
    const stageEvents = events.filter((e) => e.stage === stageId);
    if (stageEvents.length === 0) {
      if (failed && latest && latest.stage < stageId) return "pending";
      return "pending";
    }
    const last = stageEvents[stageEvents.length - 1];
    if (last.status === "completed") return "completed";
    if (last.status === "failed") return "failed";
    return "running";
  };

  const progressPct = failed ? latest?.progress_pct ?? 0 : Math.max(0, latest?.progress_pct ?? 0);

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-xl">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-amber-300">
            Live 6-Stage Multimodal Pipeline
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            {latest ? latest.message : "Ready to launch multimodal extraction and generation."}
          </p>
        </div>
        <span className="rounded-full bg-slate-800 px-3 py-1 font-mono text-xs text-slate-200">
          {progressPct.toFixed(0)}%
        </span>
      </div>

      {/* Progress Bar */}
      <div className="mb-5 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full transition-all duration-300 ${
            failed
              ? "bg-rose-500"
              : progressPct >= 100
              ? "bg-emerald-400"
              : "bg-gradient-to-r from-amber-400 to-teal-400"
          }`}
          style={{ width: `${Math.min(100, progressPct)}%` }}
        />
      </div>

      {/* Stage Grid */}
      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
        {STAGES.map((st) => {
          const state = getStageState(st.id);
          return (
            <div
              key={st.id}
              className={`rounded-xl border p-3 transition-colors ${
                state === "completed"
                  ? "border-emerald-500/40 bg-emerald-950/20"
                  : state === "running"
                  ? "border-amber-400/60 bg-amber-950/20"
                  : state === "failed"
                  ? "border-rose-500/50 bg-rose-950/20"
                  : "border-slate-800 bg-slate-950/40"
              }`}
            >
              <div className="flex items-center gap-2">
                {state === "completed" && (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                )}
                {state === "running" && (
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-300" />
                )}
                {state === "failed" && (
                  <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
                )}
                {state === "pending" && (
                  <Circle className="h-4 w-4 shrink-0 text-slate-600" />
                )}
                <span className="text-xs font-semibold text-slate-100">{st.title}</span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">{st.desc}</p>
            </div>
          );
        })}
      </div>

      {failed && (
        <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
          <strong>Pipeline halted:</strong> {latest?.message}
        </div>
      )}

      {completedEpisodeId && onOpenEpisode && (
        <div className="mt-4 flex items-center justify-between rounded-xl border border-emerald-500/40 bg-emerald-950/30 p-3">
          <span className="text-xs font-medium text-emerald-200">
            Episode synthesized & synchronized with strict citations!
          </span>
          <button
            onClick={() => onOpenEpisode(completedEpisodeId)}
            className="rounded-lg bg-emerald-500 px-4 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-emerald-400"
          >
            Open GBA Player →
          </button>
        </div>
      )}
    </div>
  );
};
