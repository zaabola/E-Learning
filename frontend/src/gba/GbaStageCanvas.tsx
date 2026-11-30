import React, { useEffect, useRef } from "react";
import type { EpisodeTurn, LanguageCode } from "../types/educast";
import { gbaAudioEngine } from "./audioEngine";
import { drawGbaDialogueBox } from "./dialogueBox";
import { GBA_HEIGHT, GBA_WIDTH } from "./palette";
import { drawStudentSprite, drawTeacherSprite } from "./sprites";
import { drawClassroomTilemap } from "./tilemap";

interface GbaStageCanvasProps {
  activeTurn: EpisodeTurn | null;
  isPlaying: boolean;
  turnProgress: number; // 0..1 fraction of active turn elapsed
  language: LanguageCode;
  scale?: 2 | 3 | 4;
}

const SPEAKER_LABELS: Record<LanguageCode, { teacher: string; student: string }> = {
  en: { teacher: "PROF.", student: "STUDENT" },
  fr: { teacher: "PROF.", student: "ELEVE" },
  ar: { teacher: "PROF.", student: "STUDENT" },
};

/**
 * Deterministic 12 FPS Game Boy Advance 240x160 HTML5 Canvas Stage.
 * - Strict integer scaling (2x=480x320, 3x=720x480, 4x=960x640) with zero anti-aliasing
 * - Audio-reactive 3-frame lip-sync directly from Web Audio AnalyserNode RMS
 * - Randomized 3-5s blink timers + 600ms 1px idle breath bob
 * - Emote bubbles (!, ?, bulb, note) popping above the reacting listener
 */
export const GbaStageCanvas: React.FC<GbaStageCanvasProps> = ({
  activeTurn,
  isPlaying,
  turnProgress,
  language,
  scale = 3,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef({
    tick: 0,
    teacherNextBlink: 42,
    studentNextBlink: 66,
    lastVisibleChars: 0,
    lastTurnId: "",
  });

  // Keep fresh props accessible inside 12 FPS interval without tearing down loop
  const propsRef = useRef({ activeTurn, isPlaying, turnProgress, language });
  propsRef.current = { activeTurn, isPlaying, turnProgress, language };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;

    // Deterministic 12 FPS GBA animation clock (83.33ms per frame)
    const interval = window.setInterval(() => {
      const { activeTurn: turn, isPlaying: playing, turnProgress: prog, language: lang } =
        propsRef.current;
      const st = stateRef.current;
      st.tick += 1;

      if (turn && turn.turn_id !== st.lastTurnId) {
        st.lastTurnId = turn.turn_id;
        st.lastVisibleChars = 0;
      }

      // 600ms breath bob cycle (~7 ticks at 12 FPS)
      const teacherBreath = (Math.floor(st.tick / 7) % 2) as 0 | 1;
      const studentBreath = (Math.floor((st.tick + 3) / 7) % 2) as 0 | 1;

      // Randomized eye-blink every 3-5 seconds (36-60 ticks)
      const teacherBlink = st.tick >= st.teacherNextBlink && st.tick <= st.teacherNextBlink + 1;
      if (st.tick > st.teacherNextBlink + 1) {
        st.teacherNextBlink = st.tick + 36 + Math.floor(Math.random() * 24);
      }
      const studentBlink = st.tick >= st.studentNextBlink && st.tick <= st.studentNextBlink + 1;
      if (st.tick > st.studentNextBlink + 1) {
        st.studentNextBlink = st.tick + 36 + Math.floor(Math.random() * 24);
      }

      // Real-time audio-reactive lip-sync via Web Audio API AnalyserNode RMS
      const liveMouth = gbaAudioEngine.getMouthFrame(playing);
      const speaker = turn?.speaker ?? "teacher";
      const emotion = turn?.emotion ?? "explaining";
      const isTeacherSpeaking = Boolean(turn && playing && speaker === "teacher");
      const isStudentSpeaking = Boolean(turn && playing && speaker === "student");

      // Clear & render 16x16 classroom tilemap
      ctx.clearRect(0, 0, GBA_WIDTH, GBA_HEIGHT);
      const hasFormulaHint = Boolean(turn && (turn.text.includes("=") || turn.trigger_emote === "bulb"));
      drawClassroomTilemap(ctx, st.tick, hasFormulaHint);

      // Show emote bubble on the listening/reacting character during the first half of the turn
      const activeEmote = turn?.trigger_emote && prog < 0.72 ? turn.trigger_emote : null;
      const teacherEmote = speaker === "student" ? activeEmote : null;
      const studentEmote = speaker === "teacher" ? activeEmote : null;

      // Render Original 16-bit Characters (left: Teacher mentor, right: Curious Student)
      drawTeacherSprite(ctx, 48, 66, {
        isSpeaking: isTeacherSpeaking,
        mouthFrame: isTeacherSpeaking ? liveMouth : 0,
        isBlinking: teacherBlink,
        breathOffsetY: teacherBreath,
        emotion: speaker === "teacher" ? emotion : "explaining",
        tick: st.tick,
        emote: teacherEmote,
      });

      drawStudentSprite(ctx, 168, 67, {
        isSpeaking: isStudentSpeaking,
        mouthFrame: isStudentSpeaking ? liveMouth : 0,
        isBlinking: studentBlink,
        breathOffsetY: studentBreath,
        emotion: speaker === "student" ? emotion : "thinking",
        tick: st.tick,
        emote: studentEmote,
      });

      // Character-by-character typewriter text synced to speech pacing
      const fullText =
        turn?.text ||
        "Press PLAY to start your grounded 16-bit multimodal podcast lesson!";
      const revealRatio = turn
        ? Math.min(1, Math.max(0.05, prog * 1.08))
        : 1;
      const visibleCount = Math.max(1, Math.floor(fullText.length * revealRatio));
      const visibleText = fullText.slice(0, visibleCount);

      if (playing && visibleCount > st.lastVisibleChars) {
        gbaAudioEngine.playTextBlip(speaker);
        st.lastVisibleChars = visibleCount;
      }

      const labels = SPEAKER_LABELS[lang] || SPEAKER_LABELS.en;
      drawGbaDialogueBox(ctx, {
        speaker,
        speakerLabel: speaker === "teacher" ? labels.teacher : labels.student,
        visibleText,
        isComplete: visibleCount >= fullText.length,
        language: lang,
        tick: st.tick,
      });
    }, 1000 / 12);

    return () => window.clearInterval(interval);
  }, []);

  const cssWidth = GBA_WIDTH * scale;
  const cssHeight = GBA_HEIGHT * scale;

  return (
    <div className="inline-flex flex-col items-center">
      <div className="gba-bezel rounded-2xl border-2 border-slate-700 bg-slate-900 p-3 sm:p-4">
        <div className="mb-2 flex items-center justify-between px-1 text-[10px] font-mono uppercase tracking-widest text-slate-400">
          <span className="flex items-center gap-2">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                isPlaying ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-amber-400"
              }`}
            />
            EDUCAST-SP • 240×160 NATIVE ({scale}× INTEGER)
          </span>
          <span>12 FPS • 15-BIT PALETTE</span>
        </div>
        <div className="overflow-hidden rounded-lg border-4 border-[#181828] bg-[#181828]">
          <canvas
            ref={canvasRef}
            width={GBA_WIDTH}
            height={GBA_HEIGHT}
            style={{
              width: `${cssWidth}px`,
              height: `${cssHeight}px`,
              maxWidth: "100%",
              aspectRatio: `${GBA_WIDTH} / ${GBA_HEIGHT}`,
            }}
            className="pixelated block"
          />
        </div>
      </div>
    </div>
  );
};
