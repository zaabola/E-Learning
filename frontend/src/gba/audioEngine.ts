/**
 * Web Audio API Real-Time AnalyserNode RMS Lip-Sync & Retro 8-Bit Chiptune SFX Engine.
 * - Taps the live HTMLAudioElement TTS stream via MediaElementAudioSourceNode + AnalyserNode.
 * - Computes exact real-time RMS amplitude [0..1] to drive 3-frame sprite lip-sync at 12 FPS.
 * - Synthesizes optional lightweight 8-bit chiptune text blips and chapter chimes that
 *   automatically duck under main TTS speech.
 */
export class GbaAudioEngine {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private sourceNode: MediaElementAudioSourceNode | null = null;
  private dataArray: Uint8Array<ArrayBuffer> | null = null;
  private attachedEl: HTMLAudioElement | null = null;
  private sfxEnabled = false;
  private lastBlipMs = 0;

  public setSfxEnabled(enabled: boolean): void {
    this.sfxEnabled = enabled;
  }

  public attachAudioElement(audioEl: HTMLAudioElement): void {
    if (this.attachedEl === audioEl && this.ctx) {
      if (this.ctx.state === "suspended") {
        void this.ctx.resume();
      }
      return;
    }

    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!this.ctx) {
        this.ctx = new AudioCtx();
      }
      if (this.ctx.state === "suspended") {
        void this.ctx.resume();
      }
      if (!this.sourceNode) {
        this.sourceNode = this.ctx.createMediaElementSource(audioEl);
        this.analyser = this.ctx.createAnalyser();
        this.analyser.fftSize = 256;
        this.analyser.smoothingTimeConstant = 0.45;
        this.dataArray = new Uint8Array(this.analyser.fftSize);
        this.sourceNode.connect(this.analyser);
        this.analyser.connect(this.ctx.destination);
      }
      this.attachedEl = audioEl;
    } catch (err) {
      console.warn("Web Audio AnalyserNode attach skipped:", err);
    }
  }

  public resume(): void {
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
  }

  /**
   * Computes instantaneous RMS amplitude (0.0 -> 1.0) from the live TTS waveform.
   */
  public getRmsAmplitude(): number {
    if (!this.analyser || !this.dataArray) return 0;
    this.analyser.getByteTimeDomainData(this.dataArray);
    let sumSq = 0;
    for (let i = 0; i < this.dataArray.length; i++) {
      const normalized = (this.dataArray[i] - 128) / 128;
      sumSq += normalized * normalized;
    }
    return Math.sqrt(sumSq / this.dataArray.length);
  }

  /**
   * Maps real-time RMS level to deterministic 3-frame GBA mouth state:
   *   0 = closed, 1 = half-open, 2 = wide-open
   */
  public getMouthFrame(isPlaying: boolean): 0 | 1 | 2 {
    if (!isPlaying) return 0;
    const rms = this.getRmsAmplitude();
    if (rms >= 0.085) return 2;
    if (rms >= 0.022) return 1;
    return 0;
  }

  /**
   * Soft 8-bit chiptune typewriter blip that ducks automatically when TTS voice is loud.
   */
  public playTextBlip(speaker: "teacher" | "student"): void {
    if (!this.sfxEnabled || !this.ctx || this.ctx.state !== "running") return;
    const nowMs = performance.now();
    if (nowMs - this.lastBlipMs < 65) return;
    this.lastBlipMs = nowMs;

    const rms = this.getRmsAmplitude();
    // Auto-duck under TTS voice
    const gainLevel = rms > 0.03 ? 0.015 : 0.035;

    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(speaker === "teacher" ? 420 : 560, this.ctx.currentTime);
    gain.gain.setValueAtTime(gainLevel, this.ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0008, this.ctx.currentTime + 0.035);

    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start();
    osc.stop(this.ctx.currentTime + 0.04);
  }

  /**
   * Warm 3-note 8-bit GBA menu chime on chapter transitions.
   */
  public playChapterChime(): void {
    if (!this.sfxEnabled) return;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") void this.ctx.resume();

    const notes = [523.25, 659.25, 783.99]; // C5 -> E5 -> G5
    const t0 = this.ctx.currentTime;
    notes.forEach((freq, idx) => {
      if (!this.ctx) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "square";
      osc.frequency.setValueAtTime(freq, t0 + idx * 0.075);
      gain.gain.setValueAtTime(0.03, t0 + idx * 0.075);
      gain.gain.exponentialRampToValueAtTime(0.0008, t0 + idx * 0.075 + 0.14);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t0 + idx * 0.075);
      osc.stop(t0 + idx * 0.075 + 0.15);
    });
  }
}

export const gbaAudioEngine = new GbaAudioEngine();
