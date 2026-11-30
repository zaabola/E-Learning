import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Gamepad2,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
} from "lucide-react";
import { api } from "../api/client";
import { AskPodcastSidebar } from "../components/AskPodcastSidebar";
import { SourceDrawer } from "../components/SourceDrawer";
import { gbaAudioEngine } from "../gba/audioEngine";
import { GbaStageCanvas } from "../gba/GbaStageCanvas";
import type { CitationSummary, EpisodeManifest } from "../types/educast";

interface PlayerPageProps {
  episodeId: string | null;
  onSelectEpisode: (episodeId: string) => void;
}

const SPEEDS = [0.75, 1, 1.25, 1.5, 2];

function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}

export const PlayerPage: React.FC<PlayerPageProps> = ({ episodeId, onSelectEpisode }) => {
  const [episodes, setEpisodes] = useState<EpisodeManifest[]>([]);
  const [manifest, setManifest] = useState<EpisodeManifest | null>(null);
  const [turnIndex, setTurnIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [turnCurrentTime, setTurnCurrentTime] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [volume, setVolume] = useState(1);
  const [muted, setMuted] = useState(false);
  const [sfxEnabled, setSfxEnabled] = useState(false);
  const [canvasScale, setCanvasScale] = useState<2 | 3>(3);
  const [activeCitation, setActiveCitation] = useState<CitationSummary | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const lastChapterRef = useRef<string>("");

  useEffect(() => {
    api.listEpisodes().then((list) => {
      setEpisodes(list);
      if (!episodeId && list.length > 0) {
        onSelectEpisode(list[0].episode_id);
      }
    });
  }, []);

  useEffect(() => {
    if (!episodeId) return;
    api.getEpisode(episodeId).then((ep) => {
      setManifest(ep);
      setTurnIndex(0);
      setTurnCurrentTime(0);
      setIsPlaying(false);
      lastChapterRef.current = ep.turns[0]?.chapter ?? "";
    });
  }, [episodeId]);

  useEffect(() => {
    gbaAudioEngine.setSfxEnabled(sfxEnabled);
  }, [sfxEnabled]);

  const activeTurn = manifest?.turns[turnIndex] ?? null;

  // Compute global timeline cursor
  const globalTime = useMemo(() => {
    if (!activeTurn) return 0;
    return Math.min(activeTurn.end_time, activeTurn.start_time + turnCurrentTime);
  }, [activeTurn, turnCurrentTime]);

  const turnProgress = useMemo(() => {
    if (!activeTurn || activeTurn.duration <= 0) return 0;
    return Math.min(1, Math.max(0, turnCurrentTime / activeTurn.duration));
  }, [activeTurn, turnCurrentTime]);

  // Load new audio URL when turn changes
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !activeTurn) return;

    if (lastChapterRef.current && lastChapterRef.current !== activeTurn.chapter) {
      gbaAudioEngine.playChapterChime();
    }
    lastChapterRef.current = activeTurn.chapter;

    audio.src = activeTurn.audio_url;
    audio.playbackRate = speed;
    audio.volume = muted ? 0 : volume;
    setTurnCurrentTime(0);

    if (isPlaying) {
      gbaAudioEngine.attachAudioElement(audio);
      void audio.play().catch(() => setIsPlaying(false));
    }
  }, [activeTurn?.turn_id]);

  // Apply speed & volume changes live
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.playbackRate = speed;
    audio.volume = muted ? 0 : volume;
  }, [speed, volume, muted]);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio || !activeTurn) return;
    gbaAudioEngine.attachAudioElement(audio);
    if (isPlaying) {
      audio.pause();
      setIsPlaying(false);
    } else {
      gbaAudioEngine.resume();
      void audio.play().then(() => setIsPlaying(true)).catch(() => setIsPlaying(false));
    }
  };

  const jumpToTurn = (idx: number, autoPlay = true) => {
    if (!manifest) return;
    const clamped = Math.max(0, Math.min(manifest.turns.length - 1, idx));
    setTurnIndex(clamped);
    setTurnCurrentTime(0);
    if (autoPlay) {
      setIsPlaying(true);
      const audio = audioRef.current;
      if (audio) {
        gbaAudioEngine.attachAudioElement(audio);
        if (clamped === turnIndex) {
          audio.currentTime = 0;
          void audio.play().catch(() => {});
        }
      }
    }
  };

  const handleScrub = (targetGlobalSec: number) => {
    if (!manifest || manifest.turns.length === 0) return;
    let foundIdx = manifest.turns.findIndex(
      (t) => targetGlobalSec >= t.start_time && targetGlobalSec <= t.end_time
    );
    if (foundIdx === -1) {
      foundIdx = manifest.turns.findIndex((t) => targetGlobalSec < t.start_time);
      if (foundIdx === -1) foundIdx = manifest.turns.length - 1;
    }
    const targetTurn = manifest.turns[foundIdx];
    const offset = Math.max(0, Math.min(targetTurn.duration - 0.1, targetGlobalSec - targetTurn.start_time));
    setTurnIndex(foundIdx);
    setTurnCurrentTime(offset);
    const audio = audioRef.current;
    if (audio) {
      if (foundIdx === turnIndex) {
        audio.currentTime = offset;
      } else {
        const setOffsetOnce = () => {
          audio.currentTime = offset;
        };
        audio.addEventListener("loadedmetadata", setOffsetOnce, { once: true });
      }
    }
  };

  if (!manifest) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-16 text-center">
        <Gamepad2 className="mx-auto mb-3 h-10 w-10 text-amber-300" />
        <h2 className="text-xl font-bold text-white">No Podcast Episode Selected Yet</h2>
        <p className="mt-2 text-sm text-slate-400">
          Generate an episode in the Course Workspace first, or choose one from the Library.
        </p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1440px] space-y-5 px-4 py-6 sm:px-6">
      {/* Hidden Real Audio Stream wired to Web Audio API AnalyserNode */}
      <audio
        ref={audioRef}
        crossOrigin="anonymous"
        onTimeUpdate={(e) => setTurnCurrentTime(e.currentTarget.currentTime)}
        onEnded={() => {
          if (turnIndex < manifest.turns.length - 1) {
            setTurnIndex((i) => i + 1);
          } else {
            setIsPlaying(false);
          }
        }}
      />

      {/* Episode Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded bg-amber-400/20 px-2 py-0.5 font-mono text-[10px] uppercase text-amber-300">
              {manifest.language.toUpperCase()} • {manifest.depth.replace("_", " ")}
            </span>
            <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              <ShieldCheck className="h-3 w-3" />
              Groundedness {(manifest.metrics.mean_groundedness_score * 100).toFixed(0)}%
            </span>
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
              Compression {(manifest.metrics.compression_ratio * 100).toFixed(0)}%
            </span>
          </div>
          <h1 className="mt-1 text-lg font-bold text-white">{manifest.title}</h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {episodes.length > 1 && (
            <select
              value={manifest.episode_id}
              onChange={(e) => onSelectEpisode(e.target.value)}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
            >
              {episodes.map((ep) => (
                <option key={ep.episode_id} value={ep.episode_id}>
                  {ep.title} ({ep.language.toUpperCase()})
                </option>
              ))}
            </select>
          )}
          <button
            onClick={() => setCanvasScale((s) => (s === 3 ? 2 : 3))}
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-300 hover:border-amber-400"
          >
            Scale: {canvasScale}×
          </button>
          <button
            onClick={() => setSfxEnabled((v) => !v)}
            className={`rounded-xl border px-3 py-1.5 font-mono text-xs transition ${
              sfxEnabled
                ? "border-amber-400/60 bg-amber-400/15 text-amber-200"
                : "border-slate-700 bg-slate-950 text-slate-400"
            }`}
          >
            8-Bit SFX: {sfxEnabled ? "ON" : "OFF"}
          </button>
        </div>
      </div>

      {/* Main Split: GBA Stage + Controls + Transcript (Left 8 cols) | Ask the Podcast RAG (Right 4 cols) */}
      <div className="grid gap-6 xl:grid-cols-12">
        <div className="space-y-5 xl:col-span-8">
          {/* GBA Pixel Stage */}
          <div className="flex justify-center overflow-x-auto">
            <GbaStageCanvas
              activeTurn={activeTurn}
              isPlaying={isPlaying}
              turnProgress={turnProgress}
              language={manifest.language}
              scale={canvasScale}
            />
          </div>

          {/* Scrubbable Player Controls + Chapter Markers */}
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
            {/* Chapter Pills */}
            <div className="flex flex-wrap gap-1.5">
              {manifest.chapters.map((ch, idx) => {
                const isActive = activeTurn?.chapter === ch.title;
                return (
                  <button
                    key={idx}
                    onClick={() => jumpToTurn(ch.turn_start_index)}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                      isActive
                        ? "bg-amber-400 text-slate-950"
                        : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {idx + 1}. {ch.title}
                  </button>
                );
              })}
            </div>

            {/* Timeline Scrubber */}
            <div className="space-y-1">
              <input
                type="range"
                min={0}
                max={Math.max(manifest.total_duration, 1)}
                step={0.1}
                value={globalTime}
                onChange={(e) => handleScrub(Number(e.target.value))}
                className="w-full accent-amber-400"
              />
              <div className="flex justify-between font-mono text-[11px] text-slate-400">
                <span>{formatTime(globalTime)}</span>
                <span>
                  Turn {turnIndex + 1} / {manifest.turns.length}
                </span>
                <span>{formatTime(manifest.total_duration)}</span>
              </div>
            </div>

            {/* Transport Buttons */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => jumpToTurn(turnIndex - 1)}
                  disabled={turnIndex === 0}
                  className="rounded-xl border border-slate-700 p-2 text-slate-200 hover:bg-slate-800 disabled:opacity-40"
                  title="Previous turn"
                >
                  <SkipBack className="h-4 w-4" />
                </button>
                <button
                  onClick={togglePlay}
                  className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-5 py-2 text-xs font-extrabold text-slate-950 hover:bg-amber-300"
                >
                  {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                  {isPlaying ? "PAUSE" : "PLAY"}
                </button>
                <button
                  onClick={() => jumpToTurn(turnIndex + 1)}
                  disabled={turnIndex >= manifest.turns.length - 1}
                  className="rounded-xl border border-slate-700 p-2 text-slate-200 hover:bg-slate-800 disabled:opacity-40"
                  title="Next turn"
                >
                  <SkipForward className="h-4 w-4" />
                </button>
                <button
                  onClick={() => jumpToTurn(turnIndex, true)}
                  className="inline-flex items-center gap-1 rounded-xl border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                  title="Replay active turn"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Replay Turn
                </button>
              </div>

              <div className="flex items-center gap-3">
                {/* Speed Selector */}
                <div className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-950 p-1">
                  {SPEEDS.map((sp) => (
                    <button
                      key={sp}
                      onClick={() => setSpeed(sp)}
                      className={`rounded-lg px-2 py-0.5 font-mono text-[11px] ${
                        speed === sp
                          ? "bg-teal-400 font-bold text-slate-950"
                          : "text-slate-400 hover:text-white"
                      }`}
                    >
                      {sp}×
                    </button>
                  ))}
                </div>

                {/* Volume */}
                <div className="flex items-center gap-1.5">
                  <button
                    onClick={() => setMuted((m) => !m)}
                    className="text-slate-300 hover:text-white"
                  >
                    {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={muted ? 0 : volume}
                    onChange={(e) => {
                      setMuted(false);
                      setVolume(Number(e.target.value));
                    }}
                    className="w-20 accent-teal-400"
                  />
                </div>
              </div>
            </div>

            {/* Active Turn Citations Bar */}
            {activeTurn && activeTurn.citations.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Active Turn Citations:
                </span>
                {activeTurn.citations.map((cit, idx) => (
                  <button
                    key={idx}
                    onClick={() => setActiveCitation(cit)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 bg-teal-500/10 px-2.5 py-1 text-xs font-medium text-teal-200 transition hover:bg-teal-500/20"
                  >
                    <BookOpen className="h-3.5 w-3.5" />
                    View Source: {cit.source_file}
                    {cit.page != null ? ` (p.${cit.page})` : ""}
                    {cit.slide != null ? ` (Slide ${cit.slide})` : ""}
                    {cit.timestamp != null ? ` (@${cit.timestamp.toFixed(0)}s)` : ""}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Clickable Synchronized Transcript */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
            <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-400">
              Synchronized Grounded Transcript
            </h3>
            <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
              {manifest.turns.map((t, idx) => {
                const isCurrent = idx === turnIndex;
                return (
                  <div
                    key={t.turn_id}
                    onClick={() => jumpToTurn(idx, true)}
                    className={`cursor-pointer rounded-xl border p-3 transition ${
                      isCurrent
                        ? "border-amber-400/70 bg-amber-400/10"
                        : "border-slate-800 bg-slate-950/50 hover:border-slate-700"
                    }`}
                  >
                    <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                            t.speaker === "teacher"
                              ? "bg-rose-500/20 text-rose-200"
                              : "bg-sky-500/20 text-sky-200"
                          }`}
                        >
                          {t.speaker === "teacher" ? "The Teacher" : "Curious Student"}
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">
                          {formatTime(t.start_time)} • {t.emotion}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[10px] text-emerald-300">
                          G={Math.round(t.groundedness_score * 100)}%
                        </span>
                        {t.citations.length > 0 && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              setActiveCitation(t.citations[0]);
                            }}
                            className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-teal-300 hover:border-teal-400"
                          >
                            View Source ({t.citations.length})
                          </button>
                        )}
                      </div>
                    </div>
                    <p
                      dir={manifest.language === "ar" ? "rtl" : "ltr"}
                      className="text-xs leading-relaxed text-slate-200"
                    >
                      {t.text}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Right Sidebar: Ask the Podcast Multimodal RAG */}
        <div className="xl:col-span-4">
          <AskPodcastSidebar
            courseId={manifest.course_id}
            episodeId={manifest.episode_id}
            activeTurnId={activeTurn?.turn_id}
            language={manifest.language}
            onSelectCitation={setActiveCitation}
            onPausePodcast={() => {
              audioRef.current?.pause();
              setIsPlaying(false);
            }}
          />
        </div>
      </div>

      {/* Exact Cited Source Viewer Drawer */}
      <SourceDrawer citation={activeCitation} onClose={() => setActiveCitation(null)} />
    </div>
  );
};
