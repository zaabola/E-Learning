import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  FlaskConical,
  Loader2,
  PlayCircle,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api/client";
import type { CourseDetail, EvaluationDashboardData } from "../types/educast";

interface DashboardPageProps {
  onOpenEpisode: (episodeId: string) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({ onOpenEpisode }) => {
  const [data, setData] = useState<EvaluationDashboardData | null>(null);
  const [courses, setCourses] = useState<CourseDetail[]>([]);
  const [ablationCourseId, setAblationCourseId] = useState("");
  const [runningAblation, setRunningAblation] = useState(false);
  const [ablationError, setAblationError] = useState<string | null>(null);

  const loadAll = async () => {
    const [dash, crs] = await Promise.all([api.getEvaluationDashboard(), api.listCourses()]);
    setData(dash);
    setCourses(crs);
    if (!ablationCourseId && crs.length > 0) {
      setAblationCourseId(crs[0].course_id);
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const handleRunAblations = async () => {
    if (!ablationCourseId || runningAblation) return;
    setRunningAblation(true);
    setAblationError(null);
    try {
      await api.runAblations(ablationCourseId, "en");
      await loadAll();
    } catch (err) {
      setAblationError(err instanceof Error ? err.message : "Ablation run failed");
    } finally {
      setRunningAblation(false);
    }
  };

  if (!data) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Loading Library & Metrics...
      </div>
    );
  }

  const s = data.summary;
  const kpis = [
    {
      label: "Mean Groundedness",
      value: `${(s.mean_groundedness_score * 100).toFixed(1)}%`,
      accent: "text-emerald-300",
      sub: `UCR: ${(s.mean_unsupported_claim_rate * 100).toFixed(1)}%`,
    },
    {
      label: "Fusion Compression",
      value: `${(s.mean_compression_ratio * 100).toFixed(1)}%`,
      accent: "text-amber-300",
      sub: "Deduplication token savings",
    },
    {
      label: "Modality Coverage",
      value: `${(s.mean_modality_coverage_index * 100).toFixed(0)}%`,
      accent: "text-teal-300",
      sub: "Ingested modalities cited",
    },
    {
      label: "DAG Prereq Violations",
      value: `${(s.mean_dag_violation_rate * 100).toFixed(1)}%`,
      accent: "text-sky-300",
      sub: `${s.total_critic_regenerations} critic rewrites`,
    },
  ];

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      <div>
        <h1 className="text-2xl font-bold text-white">
          Podcast Library & Quantitative Evaluation Dashboard
        </h1>
        <p className="text-xs text-slate-400">
          Live telemetry from Stage 2 Semantic Fusion, Stage 3 DAG Planner, Stage 4 NLI Critic, and
          reproducible ablation runs.
        </p>
      </div>

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5"
          >
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              {kpi.label}
            </div>
            <div className={`mt-2 font-mono text-3xl font-extrabold ${kpi.accent}`}>
              {kpi.value}
            </div>
            <div className="mt-1 text-[11px] text-slate-500">{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* Saved Podcast Episodes Library */}
      <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
        <div className="flex items-center gap-2 text-sm font-bold text-white">
          <BarChart3 className="h-4 w-4 text-amber-300" />
          Saved Podcast Episodes ({data.episodes.length})
        </div>

        {data.episodes.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No generated episodes yet. Go to the Course Workspace to build your first episode.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 font-mono text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Episode</th>
                  <th className="py-2 pr-4">Lang / Depth</th>
                  <th className="py-2 pr-4">Groundedness</th>
                  <th className="py-2 pr-4">Compression</th>
                  <th className="py-2 pr-4">Modality Cov.</th>
                  <th className="py-2 pr-4">Duration</th>
                  <th className="py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.episodes.map((ep) => (
                  <tr key={ep.episode_id} className="hover:bg-slate-950/40">
                    <td className="py-3 pr-4 font-semibold text-white">{ep.title}</td>
                    <td className="py-3 pr-4 font-mono text-[11px] text-slate-300">
                      {ep.language.toUpperCase()} • {ep.depth}
                    </td>
                    <td className="py-3 pr-4">
                      <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-emerald-300">
                        <ShieldCheck className="h-3 w-3" />
                        {(ep.metrics.mean_groundedness_score * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3 pr-4 font-mono text-amber-300">
                      {(ep.metrics.compression_ratio * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4 font-mono text-teal-300">
                      {(ep.metrics.modality_coverage_index * 100).toFixed(0)}%
                    </td>
                    <td className="py-3 pr-4 font-mono text-slate-300">
                      {ep.total_duration.toFixed(0)}s
                    </td>
                    <td className="py-3 text-right">
                      <button
                        onClick={() => onOpenEpisode(ep.episode_id)}
                        className="inline-flex items-center gap-1 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-300"
                      >
                        <PlayCircle className="h-3.5 w-3.5" />
                        Play
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Experimental Ablation Harness */}
      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-sm font-bold text-white">
              <FlaskConical className="h-4 w-4 text-teal-300" />
              Reproducible Ablation Suite
            </div>
            <p className="text-xs text-slate-400">
              Benchmarks Naive Concatenation vs. Stage 2 Semantic Fusion, No Critic vs. With Critic,
              and Unordered vs. Stage 3 DAG Planner.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={ablationCourseId}
              onChange={(e) => setAblationCourseId(e.target.value)}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
            >
              {courses.map((c) => (
                <option key={c.course_id} value={c.course_id}>
                  {c.title}
                </option>
              ))}
            </select>
            <button
              onClick={handleRunAblations}
              disabled={!ablationCourseId || runningAblation}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-400 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-teal-300 disabled:opacity-40"
            >
              {runningAblation ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Activity className="h-4 w-4" />
              )}
              Run Ablation Study
            </button>
          </div>
        </div>

        {ablationError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
            {ablationError}
          </div>
        )}

        {data.ablations.length > 0 && (
          <div className="space-y-3">
            {data.ablations.map((run, i) => (
              <pre
                key={i}
                className="max-h-72 overflow-auto rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300"
              >
                {JSON.stringify(run, null, 2)}
              </pre>
            ))}
          </div>
        )}
      </section>
    </div>
  );
};
