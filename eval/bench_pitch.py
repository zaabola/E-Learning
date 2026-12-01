"""Pitch mode benchmark (P4): section coverage of a pitch against its full presentation.

    python -m eval.bench_pitch --split dev            # p01-p02, both voices (~25 min)
    python -m eval.bench_pitch --split test           # p03-p04 (score once, frozen settings)
    python -m eval.bench_pitch --report               # re-score from the cached runs

Each recording (data/synthetic/audio/pitch, from `python -m scripts.make_tts_audio --pitch`)
runs through the REAL pipeline exactly as the app runs it: Stage 1, Whisper, structure
analysis, text path, audio path (Voxtral), fusion, focus decision, section coverage. No
report LLM. Per-recording work folders under data/cache/pitch_work/ hold the session cache
(transcript + audio-model answers), so re-runs and re-scoring are cheap.

Scored per SECTION against data/synthetic/pitch_cases.json gold:
  status accuracy      exact match of covered / partly / contradicted / not_covered
                       (a predicted "uncertain" is scored as not_covered and counted apart)
  covered accuracy     covered vs anything else (the headline number for a pitch)
  contradiction recall gold-contradicted sections predicted contradicted
  arms                 text path only (text labels) vs fused (text + audio model)
Also checks the AUTO focus decision: pitch for every pitch recording, full for every
regular synthetic recording (from the cross-modal benchmark cache, no model needed).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.common import ROOT, Progress, load_cases, save
from psa.config import Settings
from psa.schemas import CaptureMode, MatchLabel, PipelineResult

PITCH = ROOT / "data" / "synthetic" / "pitch_cases.json"
AUDIO = ROOT / "data" / "synthetic" / "audio" / "pitch"
WORK = ROOT / "data" / "cache" / "pitch_work"
STATUSES = ["covered", "partly", "contradicted", "not_covered"]


def load_pitch_cases(split: str | None = None) -> list[dict]:
    cs = json.loads(PITCH.read_text(encoding="utf-8"))["cases"]
    return [c for c in cs if split in (None, "all") or c["split"] == split]


def run_one(pipe, case: dict, wav: Path) -> PipelineResult:
    from psa.stages.script import load_script

    out = WORK / wav.stem / "result.json"
    if out.exists():
        return PipelineResult.model_validate_json(out.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pipe.run(script=load_script(text=case["script"]), audio_path=str(wav),
                   capture_mode=CaptureMode.UPLOAD, title=case["topic"], work_dir=out.parent)
    out.write_text(res.model_dump_json(), encoding="utf-8")
    return res


def text_only_matches(res: PipelineResult):
    """The fused matches with every label replaced by the text path's own label."""
    return [m.model_copy(update={"label": m.text_label}) if m.script_id and m.text_label else m
            for m in res.matches]


def score(rows: list[tuple[dict, PipelineResult]], arm: str) -> dict:
    from psa.stages.pitch import section_coverage

    cfg = Settings().focus
    gold_l, pred_l, n_unc = [], [], 0
    per = []
    for case, res in rows:
        matches = res.matches if arm == "fused" else text_only_matches(res)
        pc = section_coverage(matches, res.script_ideas, res.script_structure.get("sections", []), cfg)
        got = {s.title: s.status for s in pc.sections}
        for title, g in case["gold"].items():
            p = got.get(title, "not_covered")
            n_unc += p == "uncertain"
            gold_l.append(g)
            pred_l.append("not_covered" if p == "uncertain" else p)
        per.append({"case": case["id"], "label": pc.label, "covered": pc.covered,
                    "n_sections": pc.n_sections,
                    "sections": {t: got.get(t, "not_covered") for t in case["gold"]}})
    n = len(gold_l)
    acc = sum(g == p for g, p in zip(gold_l, pred_l)) / n if n else 0.0
    cov = sum((g == "covered") == (p == "covered") for g, p in zip(gold_l, pred_l)) / n if n else 0.0
    gc = [p for g, p in zip(gold_l, pred_l) if g == "contradicted"]
    return {"n_sections": n, "status_accuracy": round(acc, 3), "covered_accuracy": round(cov, 3),
            "contradiction_recall": round(sum(p == "contradicted" for p in gc) / len(gc), 3) if gc else None,
            "uncertain_predicted": n_unc,
            "confusion": {g: dict(Counter(p for gg, p in zip(gold_l, pred_l) if gg == g)) for g in STATUSES},
            "per_case": per}


def focus_check(rows) -> dict:
    """Auto focus on the pitch recordings (must be pitch) and on the regular synthetic
    recordings (must be full; durations from the cross-modal benchmark cache)."""
    from psa.stages.ideas import RuleBasedIdeaExtractor
    from psa.stages.pitch import decide_focus
    from psa.stages.script import load_script

    cfg = Settings().focus
    pitch_ok = [res.focus.mode == "pitch" for _, res in rows if res.focus]
    pitch_ratios = [res.focus.ratio for _, res in rows if res.focus]
    cache = ROOT / "data" / "cache" / "xmodal_text_small.en.json"
    full_ok, full_ratios = [], []
    if cache.exists():
        text = json.loads(cache.read_text(encoding="utf-8"))
        scripts = {c["id"]: c for c in load_cases()}
        ex = RuleBasedIdeaExtractor()
        for name, t in text.items():
            c = scripts[name[:3]]
            ideas = ex.from_script(load_script(text="\n\n".join(c["script_units"])).paragraphs)
            f = decide_focus(cfg, ideas, t["duration_s"])
            full_ok.append(f.mode == "full")
            full_ratios.append(f.ratio)
    return {"pitch_ratio_threshold": cfg.pitch_ratio,
            "pitch_recordings_detected": f"{sum(pitch_ok)}/{len(pitch_ok)}",
            "pitch_ratio_range": [min(pitch_ratios, default=None), max(pitch_ratios, default=None)],
            "regular_recordings_kept_full": f"{sum(full_ok)}/{len(full_ok)}",
            "regular_ratio_range": [min(full_ratios, default=None), max(full_ratios, default=None)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--report", action="store_true", help="only re-score cached runs")
    args = ap.parse_args()
    cases = load_pitch_cases(args.split)
    jobs = [(c, w) for c in cases for w in sorted(AUDIO.glob(f"{c['id']}__*.wav"))]
    if not jobs:
        raise SystemExit("No pitch audio: run  python -m scripts.make_tts_audio --pitch")
    rows = []
    if args.report:
        for c, w in jobs:
            f = WORK / w.stem / "result.json"
            if f.exists():
                rows.append((c, PipelineResult.model_validate_json(f.read_text(encoding="utf-8"))))
    else:
        from psa.pipeline import Pipeline

        pipe = Pipeline(Settings(), use_llm=False, use_audio_lm=True)
        prog = Progress(len(jobs), f"pitch {args.split}")
        for c, w in jobs:
            res = run_one(pipe, c, w)
            rows.append((c, res))
            x = res.crossmodal
            prog.step(note=f"{w.name}: {res.status.value}, focus {res.focus.mode if res.focus else '-'}"
                           f" (ratio {res.focus.ratio if res.focus else '-'}), "
                           f"{res.pitch.label if res.pitch else 'no pitch'}; audio "
                           f"{x.n_checked if x else 0} ideas {x.audio_seconds if x else 0:.0f} s")
    out = {"split": args.split, "n_recordings": len(rows),
           "text_only": score(rows, "text"), "fused": score(rows, "fused"),
           "focus": focus_check(rows)}
    for arm in ("text_only", "fused"):
        r = out[arm]
        print(f"{arm:10s} sections {r['n_sections']}: status acc {r['status_accuracy']:.3f}, covered acc "
              f"{r['covered_accuracy']:.3f}, contradiction recall {r['contradiction_recall']}, "
              f"uncertain {r['uncertain_predicted']}", flush=True)
        print(f"           confusion (gold -> predicted): {r['confusion']}", flush=True)
    print("focus:", out["focus"], flush=True)
    p = save(f"pitch_benchmark_{args.split}.json", out)
    print("saved", p)


if __name__ == "__main__":
    main()
