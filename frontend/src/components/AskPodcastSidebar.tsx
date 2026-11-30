import React, { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Loader2,
  Mic,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type { AskPodcastResponse, CitationSummary, LanguageCode } from "../types/educast";

interface AskPodcastSidebarProps {
  courseId: string;
  episodeId?: string;
  activeTurnId?: string;
  language: LanguageCode;
  onSelectCitation: (citation: CitationSummary) => void;
  onPausePodcast?: () => void;
}

interface QaItem {
  mode: "text" | "voice";
  questionLabel: string;
  response: AskPodcastResponse;
}

const MAX_RECORD_SEC = 45;

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function pickAudioMimeType(): string {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/ogg"];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return "";
}

function mimeToExtension(mime: string): string {
  if (mime.includes("ogg")) return "ogg";
  if (mime.includes("mp4") || mime.includes("m4a")) return "m4a";
  if (mime.includes("wav")) return "wav";
  return "webm";
}

export const AskPodcastSidebar: React.FC<AskPodcastSidebarProps> = ({
  courseId,
  episodeId,
  activeTurnId,
  language,
  onSelectCitation,
  onPausePodcast,
}) => {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<QaItem[]>([]);

  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [audioLevel, setAudioLevel] = useState(0);
  const [speakAnswer, setSpeakAnswer] = useState(true);
  const [voiceStatus, setVoiceStatus] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const discardOnStopRef = useRef<boolean>(false);
  const latestReplyAudioRef = useRef<HTMLAudioElement | null>(null);

  const cleanupRecordingResources = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    mediaRecorderRef.current = null;
    setAudioLevel(0);
    setIsRecording(false);
    setRecordSeconds(0);
  };

  useEffect(() => {
    return () => {
      discardOnStopRef.current = true;
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          // ignore teardown errors
        }
      }
      cleanupRecordingResources();
    };
  }, []);

  const submitVoiceBlob = async (blob: Blob, filename: string, label: string) => {
    setLoading(true);
    setError(null);
    setVoiceStatus("Analyzing raw audio natively with Gemma 4 E2B...");
    try {
      const res = await api.askPodcastVoice({
        course_id: courseId,
        episode_id: episodeId,
        language,
        active_turn_id: activeTurnId,
        speak_answer: speakAnswer,
        audio: blob,
        filename,
      });
      setHistory((prev) => [{ mode: "voice", questionLabel: label, response: res }, ...prev]);
      if (speakAnswer && res.answer_audio_url) {
        window.setTimeout(() => {
          if (latestReplyAudioRef.current) {
            void latestReplyAudioRef.current.play().catch(() => {});
          }
        }, 120);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to query native Voice RAG assistant");
    } finally {
      setLoading(false);
      setVoiceStatus(null);
    }
  };

  const stopRecording = (cancel = false) => {
    discardOnStopRef.current = cancel;
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== "inactive") {
      rec.stop();
    } else {
      cleanupRecordingResources();
    }
  };

  const startRecording = async () => {
    if (loading || isRecording) return;
    setError(null);
    onPausePodcast?.();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError(
        "Microphone capture is unavailable in this browser. Please upload an audio clip instead."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const dataArray = new Uint8Array(analyser.frequencyBinCount);

      const updateMeter = () => {
        analyser.getByteTimeDomainData(dataArray);
        let sumSq = 0;
        for (let i = 0; i < dataArray.length; i++) {
          const norm = (dataArray[i] - 128) / 128;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / dataArray.length);
        setAudioLevel(Math.min(1, rms * 3.8));
        rafRef.current = window.requestAnimationFrame(updateMeter);
      };
      rafRef.current = window.requestAnimationFrame(updateMeter);

      const mime = pickAudioMimeType();
      const recorder = mime
        ? new MediaRecorder(stream, { mimeType: mime })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      chunksRef.current = [];
      discardOnStopRef.current = false;

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      const startedAt = Date.now();
      recorder.onstop = () => {
        const shouldDiscard = discardOnStopRef.current;
        const chunks = [...chunksRef.current];
        const actualMime = recorder.mimeType || mime || "audio/webm";
        const elapsedSec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
        cleanupRecordingResources();

        if (shouldDiscard || chunks.length === 0) return;
        const blob = new Blob(chunks, { type: actualMime });
        const ext = mimeToExtension(actualMime);
        void submitVoiceBlob(
          blob,
          `voice_question.${ext}`,
          `Voice Question (${formatClock(elapsedSec)})`
        );
      };

      recorder.start(250);
      setIsRecording(true);
      setRecordSeconds(0);

      timerRef.current = window.setInterval(() => {
        setRecordSeconds((prev) => {
          const next = prev + 1;
          if (next >= MAX_RECORD_SEC) {
            stopRecording(false);
          }
          return next;
        });
      }, 1000);
    } catch {
      cleanupRecordingResources();
      setError(
        "Microphone permission denied or no mic found. Allow microphone access or upload an audio file."
      );
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || loading) return;
    onPausePodcast?.();
    void submitVoiceBlob(file, file.name, `Voice Clip: ${file.name}`);
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.askPodcast({
        course_id: courseId,
        episode_id: episodeId,
        question: q,
        language,
        active_turn_id: activeTurnId,
      });
      setHistory((prev) => [{ mode: "text", questionLabel: q, response: res }, ...prev]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to query RAG assistant");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-full flex-col rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2 whitespace-nowrap">
          <Sparkles className="h-4 w-4 shrink-0 text-amber-300" />
          <h3 className="text-sm font-bold text-white">Ask the Podcast</h3>
        </div>
        <div className="flex items-center gap-1.5 whitespace-nowrap">
          <button
            type="button"
            onClick={() => setSpeakAnswer((v) => !v)}
            title="Toggle spoken Tutor voice reply"
            className={`inline-flex items-center gap-1 whitespace-nowrap rounded px-2 py-0.5 font-mono text-[10px] transition ${
              speakAnswer
                ? "bg-amber-400/20 text-amber-200 hover:bg-amber-400/30"
                : "bg-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            {speakAnswer ? <Volume2 className="h-3 w-3 shrink-0" /> : <VolumeX className="h-3 w-3 shrink-0" />}
            Reply: {speakAnswer ? "ON" : "OFF"}
          </button>
          <span className="whitespace-nowrap rounded bg-teal-500/20 px-2 py-0.5 font-mono text-[10px] text-teal-300">
            Text + Voice
          </span>
        </div>
      </div>

      <p className="mb-3 text-xs text-slate-400">
        Ask by text or voice. Spoken questions go straight as raw waveforms into{" "}
        <span className="text-teal-300">Native Audio-Multimodal (Gemma 4 E2B Conformer)</span>{" "}
        + Stage 2/3 RAG and Critic verification.
      </p>

      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm"
        onChange={handleFileChange}
        className="hidden"
      />

      {isRecording ? (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-rose-500/60 bg-rose-950/35 px-3 py-2">
          <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-400" />
          <span className="font-mono text-xs font-semibold text-rose-200">
            {formatClock(recordSeconds)}
          </span>
          <div className="flex-1 overflow-hidden rounded-full bg-slate-900/90 p-0.5">
            <div
              className="h-2 rounded-full bg-gradient-to-r from-rose-400 via-amber-400 to-teal-400 transition-all duration-75"
              style={{ width: `${Math.max(8, Math.round(audioLevel * 100))}%` }}
            />
          </div>
          <button
            type="button"
            onClick={() => stopRecording(false)}
            className="inline-flex items-center gap-1 rounded-lg bg-rose-500 px-2.5 py-1 text-[11px] font-bold text-white transition hover:bg-rose-400"
            title="Stop recording & ask Gemma 4 E2B"
          >
            <Square className="h-3 w-3 fill-current" />
            Send
          </button>
          <button
            type="button"
            onClick={() => stopRecording(true)}
            className="rounded-lg border border-slate-700 bg-slate-900 p-1 text-slate-300 hover:text-white"
            title="Cancel recording"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : (
        <form onSubmit={handleAsk} className="mb-4 flex gap-1.5">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask by text or tap mic..."
            disabled={loading}
            className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-amber-400 focus:outline-none disabled:opacity-50"
          />
          <button
            type="button"
            onClick={() => void startRecording()}
            disabled={loading}
            title="Ask by Microphone (Native Gemma 4 E2B Audio-Multimodal)"
            aria-label="Ask by Microphone"
            className="inline-flex items-center justify-center rounded-xl border border-teal-500/40 bg-teal-500/15 px-2.5 py-2 text-teal-200 transition hover:border-teal-400 hover:bg-teal-500/25 disabled:opacity-40"
          >
            <Mic className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={loading}
            title="Upload voice audio clip (.wav, .mp3, .webm, .m4a)"
            aria-label="Upload Voice Clip"
            className="inline-flex items-center justify-center rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-300 transition hover:border-amber-400 hover:text-amber-200 disabled:opacity-40"
          >
            <Upload className="h-4 w-4" />
          </button>
          <button
            type="submit"
            disabled={loading || !question.trim()}
            title="Send text question"
            className="inline-flex items-center justify-center rounded-xl bg-amber-400 px-3 py-2 text-slate-950 transition hover:bg-amber-300 disabled:opacity-40"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          </button>
        </form>
      )}

      {voiceStatus && (
        <div className="mb-3 flex items-center gap-2 rounded-xl border border-teal-500/40 bg-teal-950/30 p-2.5 text-xs text-teal-200">
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
          <span>{voiceStatus}</span>
        </div>
      )}

      {error && (
        <div className="mb-3 rounded-xl border border-rose-500/40 bg-rose-950/40 p-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="flex-1 space-y-3 overflow-y-auto pr-1">
        {history.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
            No questions asked yet. Type a question or tap{" "}
            <span className="font-semibold text-teal-300">Mic</span> to speak directly to the
            podcast!
          </div>
        ) : (
          history.map((item, idx) => (
            <div
              key={idx}
              className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <p className="text-xs font-semibold text-amber-300">Q: {item.questionLabel}</p>
                {item.mode === "voice" && (
                  <span className="rounded bg-purple-500/20 px-2 py-0.5 font-mono text-[10px] text-purple-200">
                    Native Voice • {item.response.audio_model || "gemma4:e2b"}
                  </span>
                )}
              </div>

              {item.mode === "voice" && item.response.question_audio_url && (
                <audio
                  controls
                  preload="metadata"
                  src={item.response.question_audio_url}
                  className="h-8 w-full"
                />
              )}

              {item.mode === "voice" && item.response.heard_summary && (
                <p className="rounded bg-slate-900/90 px-2 py-1 text-[11px] italic text-slate-400">
                  Intent: {item.response.heard_summary}
                </p>
              )}

              <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-200">
                {item.response.answer}
              </p>

              {item.response.answer_audio_url && (
                <div className="space-y-1 rounded-lg border border-slate-800 bg-slate-900/70 p-2">
                  <div className="font-mono text-[10px] text-teal-300">Tutor Voice Reply</div>
                  <audio
                    ref={idx === 0 && item.mode === "voice" ? latestReplyAudioRef : undefined}
                    controls
                    preload="metadata"
                    src={item.response.answer_audio_url}
                    className="h-8 w-full"
                  />
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span
                  className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[10px] ${
                    item.response.critic_verified
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-amber-500/20 text-amber-300"
                  }`}
                >
                  <ShieldCheck className="h-3 w-3" />
                  Grounded: {(item.response.groundedness_score * 100).toFixed(0)}%
                </span>
                {item.response.related_concepts.map((c) => (
                  <span
                    key={c}
                    className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300"
                  >
                    {c}
                  </span>
                ))}
              </div>

              {item.response.citations.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {item.response.citations.map((cit, cIdx) => (
                    <button
                      key={cIdx}
                      onClick={() => onSelectCitation(cit)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-teal-300 transition hover:border-teal-400 hover:bg-slate-800"
                    >
                      <BookOpen className="h-3 w-3" />
                      {cit.source_file}
                      {cit.page != null ? ` p.${cit.page}` : ""}
                      {cit.timestamp != null ? ` @${cit.timestamp.toFixed(0)}s` : ""}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
