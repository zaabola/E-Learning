import React from "react";
import {
  ArrowRight,
  Cpu,
  GitBranch,
  Layers,
  Mic2,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { GbaStageCanvas } from "../gba/GbaStageCanvas";
import type { EpisodeTurn } from "../types/educast";

interface LandingPageProps {
  onStartWorkspace: () => void;
  onOpenDashboard: () => void;
}

const PREVIEW_TURN: EpisodeTurn = {
  turn_id: "preview_intro",
  speaker: "teacher",
  emotion: "explaining",
  text: "Upload lectures, slides, diagrams, or notes. I fuse every modality into a grounded 16-bit lesson!",
  audio_url: "",
  start_time: 0,
  end_time: 6,
  duration: 6,
  chapter: "Architecture Preview",
  groundedness_score: 0.96,
  regeneration_attempts: 0,
  trigger_emote: "bulb",
  citations: [],
};

const PIPELINE_CARDS = [
  {
    stage: "Stage 1",
    title: "Multimodal Perception",
    icon: Layers,
    desc: "Gemma 4 E2B native audio-multimodal perception (USM Conformer) & acoustic diarization, OpenCV scene-change keyframes, RapidOCR (PaddleOCR) bounding boxes, Qwen2.5-VL diagram comprehension, and PyMuPDF/PPTX structural parsing.",
  },
  {
    stage: "Stage 2 (Core R&D)",
    title: "Cross-Modal Semantic Fusion",
    icon: Cpu,
    desc: "BGE-M3 dense alignment via hybrid semantic + temporal/structural proximity kernels, agglomerative richness-weighted deduplication, mDeBERTa-XNLI contradiction flagging, and PageRank importance scoring.",
  },
  {
    stage: "Stage 3",
    title: "Educational Knowledge DAG",
    icon: GitBranch,
    desc: "Transforms fused clusters into formal definitions, LaTeX formulas, concrete examples, and an acyclic prerequisite DAG with deterministic cycle-breaking and topological ordering.",
  },
  {
    stage: "Stage 4 (Core R&D)",
    title: "Agentic Script & Critic Guardrail",
    icon: ShieldCheck,
    desc: "Planner Agent -> Socratic Dialogue Writer -> Verification Critic scoring every atomic claim via NLI entailment, dense support, and symbolic/numeric fidelity with bounded regeneration.",
  },
  {
    stage: "Stage 5 & 6",
    title: "Multilingual TTS & GBA Sync",
    icon: Mic2,
    desc: "Expressive English, French, and Arabic dual-character speech synthesis compiled into a citation-locked timeline driving our native 240×160 Web Audio RMS lip-sync pixel-art stage.",
  },
];

export const LandingPage: React.FC<LandingPageProps> = ({
  onStartWorkspace,
  onOpenDashboard,
}) => {
  return (
    <div className="mx-auto max-w-7xl space-y-14 px-4 py-10 sm:px-6">
      {/* Hero Section */}
      <section className="grid items-center gap-10 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-xs font-medium text-amber-300">
            <Sparkles className="h-3.5 w-3.5" />
            Multimodal Agentic AI • Zero Hallucination Guardrail • EN / FR / AR
          </div>

          <h1 className="text-4xl font-extrabold tracking-tight text-white sm:text-5xl">
            Turn Heterogeneous Course Materials into{" "}
            <span className="bg-gradient-to-r from-amber-300 via-orange-300 to-teal-300 bg-clip-text text-transparent">
              Grounded 16-Bit Podcasts
            </span>
          </h1>

          <p className="text-base leading-relaxed text-slate-300">
            <strong>EduCast AI</strong> fuses lecture videos, audio notes, PDFs, slides, and
            handwritten diagrams through a genuine 6-stage Multimodal Agentic AI pipeline—complete
            with Cross-Modal Semantic Fusion, Prerequisite DAGs, an NLI Hallucination Critic, and an
            authentic reverse-engineered 240×160 Game Boy Advance pixel-art stage.
          </p>

          <div className="flex flex-wrap gap-3">
            <button
              onClick={onStartWorkspace}
              className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-6 py-3 text-sm font-bold text-slate-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-300"
            >
              Launch Course Workspace
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              onClick={onOpenDashboard}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-6 py-3 text-sm font-semibold text-slate-100 transition hover:border-slate-500 hover:bg-slate-800"
            >
              View Library & Evaluation Metrics
            </button>
          </div>

          <div className="grid grid-cols-3 gap-3 pt-2 text-center">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="font-mono text-lg font-bold text-amber-300">240×160</div>
              <div className="text-[11px] text-slate-400">Native GBA Pixel Stage</div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="font-mono text-lg font-bold text-teal-300">6 Stages</div>
              <div className="text-[11px] text-slate-400">Real Multimodal Agents</div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <div className="font-mono text-lg font-bold text-emerald-300">100% Cited</div>
              <div className="text-[11px] text-slate-400">Page / BBox / Timestamp</div>
            </div>
          </div>
        </div>

        {/* Interactive GBA Stage Preview */}
        <div className="flex flex-col items-center lg:col-span-6">
          <GbaStageCanvas
            activeTurn={PREVIEW_TURN}
            isPlaying={false}
            turnProgress={1}
            language="en"
            scale={2}
          />
          <p className="mt-3 text-center font-mono text-[11px] text-slate-400">
            Live HTML5 Canvas • Strict 15-bit GBA Palette • 16×16 Tile Classroom • Original IP Sprites
          </p>
        </div>
      </section>

      {/* 6-Stage Architecture Showcase */}
      <section className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-white">
              Genuine 6-Stage Multimodal Agentic Pipeline
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Clear separation between pretrained foundation models and original algorithmic R&D modules.
            </p>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {PIPELINE_CARDS.map((card) => {
            const Icon = card.icon;
            return (
              <div
                key={card.stage}
                className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 transition hover:border-amber-400/40"
              >
                <div className="mb-3 flex items-center justify-between">
                  <span className="rounded-md bg-amber-400/15 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-300">
                    {card.stage}
                  </span>
                  <Icon className="h-5 w-5 text-teal-300" />
                </div>
                <h3 className="text-base font-bold text-white">{card.title}</h3>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">{card.desc}</p>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
