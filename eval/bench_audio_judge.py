"""Cross-modal benchmark: text path vs audio path vs fusion, on the synthetic recordings.

    python -m eval.bench_audio_judge                         # dev, both audio models
    python -m eval.bench_audio_judge --split test --models voxtral-mini-3b-2507
    python -m eval.bench_audio_judge --report                # metrics from the caches only

For every recording (data/synthetic/audio, 4 per spoken variant: 2 voices x clean/disfluent):
  text path   Stage 1 preprocessing + Whisper small.en + idea extraction + embeddings/NLI
              against the ORACLE script units (gold labels index them)
  audio path  the audio-language model hears the recording and labels each script unit
              (it never sees the transcript)
  fusion      psa.stages.crossmodal.fuse with every rule x heard-overlap guard

Scoring = eval/bench_matching.py: macro-F1 over script labels with UNCERTAIN scored as
not_detected, plus the selective view (answered accuracy, abstentions). The fusion rule and
model are chosen on DEV only; TEST is scored once with that choice.
Everything is cached (data/cache/xmodal_*), so the run is resumable and re-scoring is free.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.common import (CASES, ROOT, SCRIPT_LABELS, Progress, confusion, load_cases,
                         oracle_units, prf, save)
from psa.config import CrossModalConfig, Settings
from psa.schemas import AudioJudgement, MatchLabel, MatchResult
from psa.stages.crossmodal import FUSION_RULES, AudioJudge, fuse, heard_overlap

AUDIO_DIR = ROOT / "data" / "synthetic" / "audio"
CACHE = ROOT / "data" / "cache"
MODELS = ["voxtral-mini-3b-2507", "gemma-4-e2b-it"]
GUARDS = [0.0, 0.5]


def recordings(split: str | None) -> list[tuple[dict, dict, Path]]:
    out = []
    for case in load_cases():
        if split not in (None, "all") and case["split"] != split:
            continue
        for var in case["variants"]:
            for p in sorted(AUDIO_DIR.glob(f"{var['id']}__*.wav")):
                out.append((case, var, p))
    return out


class _JsonCache:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def __contains__(self, k):
        return k in self.data

    def __getitem__(self, k):
        return self.data[k]

    def put(self, k, v):
        self.data[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.path)


# --------------------------------------------------------------------------- text path
def run_text_path(recs, cache: _JsonCache) -> None:
    todo = [r for r in recs if r[2].name not in cache]
    if not todo:
        return
    from psa.stages.asr import FasterWhisperASR, drop_hallucinations
    from psa.stages.audio import preprocess_audio
    from psa.stages.compare import SemanticComparator
    from psa.stages.ideas import RuleBasedIdeaExtractor
    from psa.schemas import CaptureMode

    s = Settings()
    asr, ext, comp = FasterWhisperASR(s.asr), RuleBasedIdeaExtractor(), SemanticComparator(s.matching)
    work = CACHE / "xmodal_wav"
    prog = Progress(len(todo), "text path (ASR + NLI)")
    for case, var, p in todo:
        t0 = time.time()
        audio = preprocess_audio(p, CaptureMode.UPLOAD, s.quality, work_dir=work)
        tr = asr.transcribe(audio.path)
        tr, _ = drop_hallucinations(tr, audio.speech_segments)
        O = ext.from_transcript(tr)
        S = oracle_units(case["script_units"], "script", "S")
        matches = comp.compare(S, O, topic=case["topic"])
        cache.put(p.name, {"transcript": tr.text, "wav16k": audio.path,
                           "speech_segments": audio.speech_segments,
                           "duration_s": audio.duration_s,
                           "matches": [m.model_dump(mode="json") for m in matches],
                           "seconds": round(time.time() - t0, 2)})
        prog.step(note=p.name)


# --------------------------------------------------------------------------- audio path
def run_audio_path(model: str, prompt: str, recs, text: _JsonCache, cache: _JsonCache) -> None:
    todo = [r for r in recs if r[2].name not in cache]
    if not todo:
        return
    from psa.llm.audio import LocalAudioLM, unload
    from psa.stages.asr import load_16k

    cfg = CrossModalConfig(model=model, prompt=prompt)
    lm = LocalAudioLM(model, temperature=cfg.temperature, n_ctx=cfg.n_ctx)
    if not lm.is_ready():
        print(f"{model}: files missing, skipped (python -m scripts.download_models --only audio)")
        return
    judge = AudioJudge(lm, cfg)
    prog = Progress(len(todo), f"audio path {model} {prompt}")
    for case, var, p in todo:
        t = text[p.name]
        x = load_16k(t["wav16k"])
        S = oracle_units(case["script_units"], "script", "S")
        judge.log.clear()
        out, info = judge.judge(x, 16_000, S, topic=case["topic"],
                                speech_segments=[tuple(s) for s in t["speech_segments"]],
                                transcript_text=t["transcript"])
        cache.put(p.name, {"judgements": [j.model_dump(mode="json") for j in out],
                           "speech": info.get("speech", ""), "seconds": info["seconds"],
                           "n_windows": info["n_windows"], "log": judge.log,
                           "audio_s": round(len(x) / 16_000, 2)})
        hit = sum(1 for j, g in zip(out, var["gold"]) if j.label.value == g["label"])
        prog.step(note=f"{p.name} {info['seconds']:.0f}s audio-only {hit}/{len(var['gold'])}")
    unload()


# --------------------------------------------------------------------------- scoring
def score(recs, text: _JsonCache, audio: _JsonCache | None, rule: str, guard: float) -> dict:
    gold_l, pred_l, unc_l, agree, n_ideas, secs, rtf = [], [], [], 0, 0, [], []
    for case, var, p in recs:
        if p.name not in text or (audio is not None and p.name not in audio):
            continue
        t = text[p.name]
        matches = [MatchResult(**m) for m in t["matches"]]
        if audio is not None:
            a = audio[p.name]
            js = [AudioJudgement(**j) for j in a["judgements"]]
            # recompute the grounding check (cheap; keeps old caches valid)
            js = [j.model_copy(update={"heard_in_transcript": heard_overlap(j.heard, t["transcript"])})
                  for j in js]
            matches, summ = fuse(matches, js, rule, guard)
            agree += summ.n_agree
            n_ideas += summ.n_ideas
            secs.append(a["seconds"])
            rtf.append(a["seconds"] / max(a["audio_s"], 1e-6))
        by_s = {m.script_id: m for m in matches if m.script_id}
        S = oracle_units(case["script_units"], "script", "S")
        for g in var["gold"]:
            lab = by_s[S[g["s"]].id].label.value
            unc_l.append(lab == MatchLabel.UNCERTAIN.value)
            gold_l.append(g["label"])
            pred_l.append("not_detected" if lab == MatchLabel.UNCERTAIN.value else lab)
    answered = [(g, q) for g, q, u in zip(gold_l, pred_l, unc_l) if not u]
    out = {"script_labels": prf(gold_l, pred_l, SCRIPT_LABELS),
           "answered_accuracy": round(sum(g == q for g, q in answered) / len(answered), 3)
           if answered else None,
           "n_labels": len(gold_l), "n_uncertain": sum(unc_l),
           "confusion": confusion(gold_l, pred_l)}
    if audio is not None and n_ideas:
        out.update({"agreement_rate": round(agree / n_ideas, 3),
                    "audio_seconds_mean": round(sum(secs) / len(secs), 1),
                    "audio_rtf_mean": round(sum(rtf) / len(rtf), 2)})
    return out


def arms(recs, text, audio_caches: dict[str, _JsonCache]) -> dict:
    res = {"text (ASR + NLI)": score(recs, text, None, "text", 0.0)}
    for model, ac in audio_caches.items():
        for rule in FUSION_RULES:
            if rule == "text":
                continue
            for g in GUARDS:
                res[f"{model} | {rule} | guard {g}"] = score(recs, text, ac, rule, g)
    return res


def line(name, r):
    sl = r["script_labels"]
    extra = f" agree={r['agreement_rate']}" if "agreement_rate" in r else ""
    return (f"{name:55s} macroF1={sl['macro_f1']:.3f} acc={sl['accuracy']:.3f} "
            f"answered={r['answered_accuracy']} uncertain={r['n_uncertain']}/{r['n_labels']}{extra}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--prompt", default="v3")
    ap.add_argument("--report", action="store_true", help="score from the caches only")
    ap.add_argument("--limit", type=int, default=None, help="first N recordings (smoke run)")
    args = ap.parse_args()

    recs_all = recordings("all")
    recs = recordings(args.split)[: args.limit]
    print(f"{len(recs)} recordings in split '{args.split}' ({CASES.name}); "
          f"models {args.models}, prompt {args.prompt}", flush=True)
    text = _JsonCache(CACHE / "xmodal_text_small.en.json")
    # score EVERY model with cached answers, not only the ones run now: a test-only run must
    # not drop the other models from the dev table (happened once, 2026-11-22)
    audio = {m: _JsonCache(CACHE / f"xmodal_audio_{m}_{args.prompt}.json")
             for m in dict.fromkeys(MODELS + args.models)}
    if not args.report:
        run_text_path(recs, text)
        for m in args.models:
            run_audio_path(m, args.prompt, recs, text, audio[m])

    result = {"prompt": args.prompt, "n_recordings": {}, "splits": {}}
    for split in ("dev", "test"):
        rs = [r for r in recs_all if r[0]["split"] == split]
        have = {m: c for m, c in audio.items() if any(r[2].name in c for r in rs)}
        if not any(r[2].name in text for r in rs):
            continue
        rs = [r for r in rs if r[2].name in text and all(r[2].name in c for c in have.values())]
        result["n_recordings"][split] = len(rs)
        result["splits"][split] = arms(rs, text, have)
        print(f"\n== {split}: {len(rs)} recordings", flush=True)
        for name, r in result["splits"][split].items():
            print(line(name, r), flush=True)
    if "dev" in result["splits"]:
        dev = result["splits"]["dev"]
        best = max(dev, key=lambda k: (dev[k]["script_labels"]["macro_f1"],
                                       dev[k]["answered_accuracy"] or 0))
        result["dev_selected"] = best
        print(f"\nDev-selected arm: {best}", flush=True)
        if "test" in result["splits"] and best in result["splits"]["test"]:
            print("Test score of the dev-selected arm:", line(best, result["splits"]["test"][best]))
    path = save(f"audio_judge_benchmark_{args.prompt}.json", result)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
