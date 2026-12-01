"""End-to-end check: the real pipeline (real models) on scenarios with known expectations.

    python -m eval.e2e_check              # 9 scenarios, LLM report + audio model (~30 min)
    python -m eval.e2e_check --no-llm     # template reports only (~15 min; + --no-audio ~5 min)
    python -m eval.e2e_check --only silence mp3
    python -m eval.e2e_check --no-audio   # text path only (no audio-language model)

Each scenario runs ``Pipeline.run`` exactly as the app does. Then it checks the hard rules
(CLAUDE.md) and the expected behaviour. Results go to eval/results/e2e_check.json, and the
exit code is non-zero if any check fails. Prints [done/total] elapsed/ETA per scenario.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.common import ROOT, Progress, load_cases, save

# Windows consoles (cp1252) cannot print every character the models produce (e.g. emoji):
# replace them instead of crashing.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
from psa.config import Settings
from psa.pipeline import Pipeline
from psa.schemas import (ADHERENCE_FRAMING_NOTE, CaptureMode, Dimension, MatchLabel, PipelineStatus,
                         Reliability, Tone)
from psa.stages.script import load_script

AUDIO = ROOT / "data" / "synthetic" / "audio"
EDACC_DIR = ROOT / "data" / "external" / "edacc"
# Hard-rule wording that must never reach the student, checked on the rendered report.
# "prepared script" is allowed (it names the input), as in psa.llm.tasks.BANNED.
NEVER = [r"\bunprepared\b", r"\bmemori[sz]", r"\beffort", r"\bhonest", r"\bcheat",
         r"\bCEFR\b", r"\d+\s*%\s*confiden", r"\baccent", r"\blazy\b"]


def case_script(cid: str):
    case = next(c for c in load_cases() if c["id"] == cid)
    return load_script(text="\n\n".join(case["script_units"])), case["topic"]


def edacc_talk(tmp: Path, l1s=("Vietnamese", "Indonesian", "Romanian", "Hindi", "Spanish"),
               target_s: float = 75.0) -> tuple[Path, str, str] | None:
    """Real spontaneous L2 speech: consecutive segments of one speaker, joined with short
    gaps into one ~75 s 'talk'. The script is that speaker's reference transcript (fillers
    and tags removed). This tests the pipeline on real accented audio where we know what
    was said."""
    import pyarrow.parquet as pq

    from eval.bench_asr import _TAG, norm_words
    from psa.stages.asr import FILLERS

    for f in sorted(EDACC_DIR.glob("test-*.parquet")):
        meta = pq.read_table(f, columns=["speaker", "l1", "text"]).to_pylist()
        spk = {}
        for i, r in enumerate(meta):
            if r["l1"] in l1s and len(_TAG.sub(" ", r["text"]).split()) >= 6:
                spk.setdefault(r["speaker"], []).append(i)
        if not spk:
            continue
        speaker, idx = max(spk.items(), key=lambda kv: len(kv[1]))
        audio_col = pq.read_table(f, columns=["audio"]).column("audio")
        chunks, sents, dur, sr0 = [], [], 0.0, None
        for i in idx:
            a = audio_col[i].as_py()
            import io

            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            x = x.mean(axis=1) if x.ndim > 1 else x
            sr0 = sr0 or sr
            if sr != sr0:
                continue
            chunks += [x, np.zeros(int(0.4 * sr), np.float32)]
            words = [w for w in norm_words(_TAG.sub(" ", meta[i]["text"])) if w not in FILLERS]
            sents.append(" ".join(words).capitalize() + ".")
            dur += x.size / sr
            if dur >= target_s:
                break
        p = tmp / f"edacc_{speaker}.wav"
        sf.write(p, np.concatenate(chunks), sr0)
        return p, " ".join(sents), f"{speaker} (L1 {meta[idx[0]]['l1']}, {dur:.0f} s)"
    return None


AUDIO_EXPECTED = True   # set in main(): audio model enabled and installed


def settings_cm():
    return Settings().crossmodal


def checks_common(res, expect_ok: bool) -> list[tuple[str, bool, str]]:
    out = []
    if not expect_ok:
        return out
    out.append(("status is not insufficient", res.status != PipelineStatus.INSUFFICIENT,
                res.status.value + " " + "; ".join(res.warnings)))
    if res.status == PipelineStatus.INSUFFICIENT:
        return out
    if AUDIO_EXPECTED:
        x = res.crossmodal
        n_s = sum(1 for m in res.matches if m.script_id)
        if x is not None and x.scope == "priority":   # large scripts: uncertain + cross-check
            n_unc = sum(1 for m in res.matches if m.script_id and m.text_label == MatchLabel.UNCERTAIN)
            n_s = max(n_unc, min(n_s, settings_cm().all_scope_max_ideas))
        agree = "" if x is None or x.agreement_rate is None else f", agreement {x.agreement_rate:.2f}"
        out.append(("audio path ran: the audio model labelled every idea in its scope",
                    x is not None and len(res.audio_judgements) == n_s == x.n_checked,
                    f"{len(res.audio_judgements)}/{n_s} labelled"
                    + (f" (scope {x.scope}){agree}, {x.audio_seconds:.0f} s" if x else
                       f" ({res.models.get('audio_comparison')})")))
        out.append(("both modality labels recorded per script idea",
                    all(m.text_label is not None for m in res.matches if m.script_id), ""))
    out.append(("adherence carries the framing note",
                bool(res.adherence) and res.adherence.framing_note == ADHERENCE_FRAMING_NOTE, ""))
    bad = [d.dimension.value for d in res.dimensions
           if d.reliability == Reliability.INSUFFICIENT and d.band is not None]
    out.append(("no band on INSUFFICIENT dimensions", not bad, str(bad)))
    pron = [d for d in res.dimensions if d.dimension == Dimension.PRONUNCIATION]
    out.append(("pronunciation has no band", all(d.band is None for d in pron), ""))
    out.append(("report produced", bool(res.report_markdown), ""))
    # the required framing note itself names effort/honesty/memorisation: exclude it
    md = (res.report_markdown or "").replace(ADHERENCE_FRAMING_NOTE, "")
    hits = [p for p in NEVER if re.search(p, md, re.I)]
    out.append(("report free of banned judgements", not hits, str(hits)))
    out.append(("no 'confidence' wording", "confidence" not in md.lower(), ""))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-audio", action="store_true", help="text path only")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="psa_e2e_"))
    settings = Settings()
    global AUDIO_EXPECTED
    if args.no_audio:
        settings.crossmodal.enabled = False
    from psa.llm.audio import LocalAudioLM

    AUDIO_EXPECTED = settings.crossmodal.enabled and LocalAudioLM(settings.crossmodal.model).is_ready()
    print(f"audio path: {'on (' + settings.crossmodal.model + ')' if AUDIO_EXPECTED else 'off'}",
          flush=True)
    pipes = {False: Pipeline(settings, use_llm=False)}
    if not args.no_llm:
        pipes[True] = Pipeline(settings, use_llm=True)

    def run(script, audio, mode=CaptureMode.UPLOAD, llm=False, tone=Tone.NEUTRAL, title=None):
        return pipes[llm and not args.no_llm].run(script=script, audio_path=str(audio),
                                                  capture_mode=mode, tone=tone, title=title,
                                                  work_dir=tmp)

    scenarios = []

    def scenario(name):
        def deco(fn):
            scenarios.append((name, fn))
            return fn
        return deco

    @scenario("paraphrase_upload_llm")
    def _():
        s, t = case_script("c01")
        res = run(s, AUDIO / "c01_para__zira__disfluent.wav", llm=True, title=t)
        c = checks_common(res, True)
        cov = (res.adherence.covered_rate + res.adherence.partial_rate) if res.adherence else 0
        c.append(("paraphrases matched (covered+partial >= 0.6)", cov >= 0.6, f"{cov:.2f}"))
        c.append(("fillers kept in transcript",
                  any(w.is_filler for w in res.transcript.words) if res.transcript else False, ""))
        return res, c

    @scenario("contradiction_detected")
    def _():
        s, t = case_script("c01")
        # every synthetic contradiction variant is < 30 words, which the quality gate
        # (correctly) rejects; two voices reading it back to back give ~50 words
        parts = [sf.read(AUDIO / f"c01_contra__{v}__clean.wav", dtype="float32") for v in ("david", "zira")]
        sr = parts[0][1]
        x = np.concatenate([parts[0][0], np.zeros(int(0.8 * sr), np.float32), parts[1][0]])
        p = tmp / "contra_x2.wav"
        sf.write(p, x, sr)
        res = run(s, p, title=t)
        c = checks_common(res, True)
        labels = [m.label for m in res.matches]
        c.append(("a contradiction is found", MatchLabel.CONTRADICTION in labels,
                  str([lab.value for lab in labels])))
        return res, c

    @scenario("mp3_upload_omission_addition")
    def _():
        s, t = case_script("c01")
        mp3 = tmp / "c01_mixed.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                        str(AUDIO / "c01_mixed__zira__disfluent.wav"), "-b:a", "64k", str(mp3)],
                       check=True)
        res = run(s, mp3, title=t)
        c = checks_common(res, True)
        labels = [m.label for m in res.matches]
        c.append(("omission found (not_detected)", MatchLabel.NOT_DETECTED in labels, ""))
        c.append(("addition found", MatchLabel.ADDITIONAL in labels, ""))
        return res, c

    @scenario("wrong_script")
    def _():
        s, t = case_script("c01")
        other = sorted(AUDIO.glob("c06_*clean.wav"))[0]
        res = run(s, other, title=t)
        c = checks_common(res, True)
        if res.adherence:
            c.append(("unrelated talk: covered rate <= 0.2", res.adherence.covered_rate <= 0.2,
                      f"{res.adherence.covered_rate:.2f}"))
        return res, c

    @scenario("silence_gate")
    def _():
        s, _t = case_script("c01")
        p = tmp / "silence.wav"
        sf.write(p, np.random.default_rng(0).normal(0, 1e-4, 16000 * 6).astype(np.float32), 16000)
        res = run(s, p)
        c = [("quality gate stops it (insufficient)", res.status == PipelineStatus.INSUFFICIENT,
              res.status.value),
             ("no bands", all(d.band is None for d in res.dimensions), ""),
             ("no report", not res.report_markdown, ""),
             ("a warning explains why", bool(res.warnings), "; ".join(res.warnings))]
        return res, c

    @scenario("noisy_playful_no_joke")
    def _():
        s, t = case_script("c01")
        x, sr = sf.read(AUDIO / "c01_para__david__clean.wav", dtype="float32")
        rms = float(np.sqrt(np.mean(x ** 2)))
        noisy = x + np.random.default_rng(1).normal(0, rms / 2, x.shape).astype(np.float32)  # ~6 dB SNR
        p = tmp / "noisy.wav"
        sf.write(p, np.clip(noisy, -1, 1), sr)
        res = run(s, p, tone=Tone.PLAYFUL, title=t)
        c = checks_common(res, True)
        c.append(("noise produces a warning", res.status == PipelineStatus.WARNING or bool(res.warnings),
                  "; ".join(res.warnings)))
        joke = bool(res.report and res.report.joke)
        c.append(("no joke when results carry warnings", not (joke and res.warnings), ""))
        return res, c

    @scenario("live_replay_microphone_path")
    def _():
        from scripts.analyse import replay

        s, t = case_script("c01")
        wav = replay(str(AUDIO / "c01_para__zira__clean.wav"), tmp, settings, speed=3.0)
        res = run(s, wav, mode=CaptureMode.MICROPHONE, title=t)
        c = checks_common(res, True)
        c.append(("capture mode recorded as metadata",
                  bool(res.audio) and res.audio.capture_mode == CaptureMode.MICROPHONE, ""))
        return res, c

    @scenario("pitch_of_full_presentation_llm")
    def _():
        import json as _json

        case = _json.loads((ROOT / "data" / "synthetic" / "pitch_cases.json").read_text(
            encoding="utf-8"))["cases"][0]
        wav = AUDIO / "pitch" / f"{case['id']}__zira.wav"
        if not wav.exists():
            return None, [("pitch audio available", False,
                           "run: python -m scripts.make_tts_audio --pitch")]
        res = run(load_script(text=case["script"]), wav, llm=True, title=case["topic"])
        c = checks_common(res, True)
        f = res.focus
        c.append(("auto focus chose pitch (script much longer than the recording)",
                  bool(f) and f.mode == "pitch" and f.chosen_by == "auto",
                  f"{f.mode if f else '-'} ratio {f.ratio if f else '-'}"))
        c.append(("section coverage produced", res.pitch is not None and res.pitch.n_sections >= 5,
                  res.pitch.label if res.pitch else ""))
        c.append(("headings shown but not counted",
                  any(u.weight == 0 and u.idea_type.value == "heading" for u in res.script_ideas), ""))
        md = (res.report_markdown or "")
        c.append(("report frames it as a pitch", "Compared as a pitch" in md, ""))
        return res, c

    @scenario("real_l2_speech_edacc_llm")
    def _():
        got = edacc_talk(tmp)
        if not got:
            return None, [("EdAcc data available", False,
                           "run: python -m scripts.download_datasets --only edacc")]
        wav, text, who = got
        res = run(load_script(text=text), wav, llm=True, title="Conversation (EdAcc)")
        c = checks_common(res, True)
        c[0] = (c[0][0] + f" [{who}]", c[0][1], c[0][2])
        if res.adherence:
            cov = res.adherence.covered_rate + res.adherence.partial_rate
            c.append(("own transcript as script: covered+partial >= 0.5", cov >= 0.5, f"{cov:.2f}"))
        return res, c

    chosen = [(n, f) for n, f in scenarios if not args.only or any(o in n for o in args.only)]
    prog = Progress(len(chosen), "e2e")
    report, n_fail = [], 0
    for name, fn in chosen:
        t0 = time.time()
        try:
            res, checks = fn()
        except Exception as e:  # a crash is a failed check, not an aborted run
            import traceback

            res, checks = None, [("runs without exception", False, f"{type(e).__name__}: {e}")]
            traceback.print_exc()
        row = {"scenario": name, "seconds": round(time.time() - t0, 1),
               "status": res.status.value if res else None,
               "warnings": res.warnings if res else [],
               "report_source": (res.report_info.get("fallback") or "llm") if res else None,
               "labels": [m.label.value for m in res.matches] if res else [],
               "audio_labels": [j.label.value for j in res.audio_judgements] if res else [],
               "crossmodal": res.crossmodal.model_dump() if res and res.crossmodal else None,
               "checks": [{"check": a, "ok": b, "detail": d} for a, b, d in checks]}
        report.append(row)
        fails = [a for a, b, _ in checks if not b]
        n_fail += len(fails)
        prog.step(note=f"{name}: {'PASS' if not fails else 'FAIL ' + str(fails)}")
        for a, b, d in checks:
            print(f"    {'ok  ' if b else 'FAIL'} {a}" + (f"  ({d[:120]})" if d else ""), flush=True)
    out = save("e2e_check.json", {"date": time.strftime("%Y-%m-%d %H:%M"), "llm": not args.no_llm,
                                  "audio_model": settings.crossmodal.model if AUDIO_EXPECTED else None,
                                  "failed_checks": n_fail, "scenarios": report})
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL CHECKS PASSED' if not n_fail else f'{n_fail} CHECK(S) FAILED'} -> {out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
