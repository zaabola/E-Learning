"""Phase 2 (M2) dev tuning: clause-piece check for partial matches. DEV ONLY.

    python -m eval.tune_partial_pieces            # off + grid, ~6 min (NLI cache shared)

Scored on three dev sets, all without the audio model:
  oracle   synthetic c01-c05, hand-cut spoken units
  whisper  synthetic c01-c05, the cached Whisper transcripts of the 52 dev recordings
           (data/cache/xmodal_text_small.en.json, built by eval.bench_audio_judge), split by
           the extractor from the transcript TEXT (no timestamps: the low-word-probability
           UNCERTAIN rule does not apply here, so numbers differ slightly from the benchmark)
  pitch    p01-p02 section status (text labels; cached pipeline runs in data/cache/pitch_work)
UNCERTAIN is scored as not_detected (eval/bench_matching.py). "false partial on omitted" =
gold not_detected predicted partial: the failure mode the plan asks to watch.
Real check cases (test_*/) are never used here.
"""

from __future__ import annotations

import json
from collections import Counter

from eval.common import ROOT, SCRIPT_LABELS, Progress, iter_variants, oracle_units, prf, save
from psa.config import MatchingConfig, Settings
from psa.schemas import PipelineResult
from psa.stages.compare import NLIVerifier, SemanticComparator
from psa.stages.ideas import RuleBasedIdeaExtractor
from psa.stages.pitch import section_coverage

GRID = [
    {"piece_check": False},
    *({"piece_min_words": w, "piece_min_similarity": f} for w in (2, 3) for f in (0.3, 0.4, 0.5)),
]
ex = RuleBasedIdeaExtractor()
_NLI_CACHE: dict = {}


def comparator(params: dict) -> SemanticComparator:
    cfg = MatchingConfig(**params)
    v = NLIVerifier(cfg)
    v._cache = _NLI_CACHE                       # every variant shares the NLI scores
    return SemanticComparator(cfg, verifier=v)


def labels(comp, S, O, topic):
    return {m.script_id: m.label.value for m in comp.compare(S, O, topic=topic) if m.script_id}


def synthetic(comp, whisper: dict | None):
    gold, pred = [], []
    for case, var in iter_variants("dev"):
        S = oracle_units(case["script_units"], "script", "S")
        if whisper is None:
            speeches = [oracle_units(var["spoken_units"], "speech", "O")]
        else:
            speeches = [ex.from_text(v["transcript"]) for k, v in whisper.items()
                        if k.startswith(var["id"] + "__")]
        for O in speeches:
            m = labels(comp, S, O, case.get("topic"))
            for g in var["gold"]:
                gold.append(g["label"])
                pred.append(m[S[g["s"]].id])
    return gold, pred


def summary(gold, pred) -> dict:
    p = prf(gold, ["not_detected" if x == "uncertain" else x for x in pred], SCRIPT_LABELS)
    return {"macro_f1": p["macro_f1"], "accuracy": p["accuracy"],
            **{f"{k}_f1": p[k]["f1"] for k in SCRIPT_LABELS},
            "false_partial_on_omitted": sum(g == "not_detected" and q == "partial" for g, q in zip(gold, pred)),
            "false_contradictions": sum(g != "contradiction" and q == "contradiction" for g, q in zip(gold, pred)),
            "errors": {f"{g}->{q}": n for (g, q), n in Counter(zip(gold, pred)).items() if g != q}}


def pitch(comp, runs) -> dict:
    gold, pred = [], []
    for case, r in runs:
        ms = comp.compare(r.script_ideas, ex.from_transcript(r.transcript), topic=case["topic"])
        pc = section_coverage(ms, r.script_ideas, r.script_structure.get("sections", []), Settings().focus)
        got = {s.title: s.status for s in pc.sections}
        for title, g in case["gold"].items():
            gold.append(g)
            p = got.get(title, "not_covered")
            pred.append("not_covered" if p == "uncertain" else p)   # as eval/bench_pitch.py
    n = len(gold) or 1
    return {"status_accuracy": round(sum(g == q for g, q in zip(gold, pred)) / n, 3),
            "covered_accuracy": round(sum((g == "covered") == (q == "covered") for g, q in zip(gold, pred)) / n, 3),
            "errors": {f"{g}->{q}": k for (g, q), k in Counter(zip(gold, pred)).items() if g != q}}


def main() -> None:
    whisper = json.loads((ROOT / "data/cache/xmodal_text_small.en.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in json.loads((ROOT / "data/synthetic/pitch_cases.json")
                                            .read_text(encoding="utf-8"))["cases"]}
    runs = [(cases[d.name[:3]], PipelineResult.model_validate_json((d / "result.json").read_text(encoding="utf-8")))
            for d in sorted((ROOT / "data/cache/pitch_work").iterdir())
            if cases[d.name[:3]]["split"] == "dev" and (d / "result.json").exists()]
    rows = []
    prog = Progress(len(GRID), "partial-piece grid (dev)")
    for params in GRID:
        comp = comparator(params)
        row = {"params": params, "oracle": summary(*synthetic(comp, None)),
               "whisper": summary(*synthetic(comp, whisper)), "pitch": pitch(comp, runs)}
        rows.append(row)
        o, w, p = row["oracle"], row["whisper"], row["pitch"]
        prog.step(note=f"{params}: oracle {o['macro_f1']:.3f} whisper {w['macro_f1']:.3f} "
                       f"(partial F1 {w['partial_f1']:.3f}, false partial on omitted {w['false_partial_on_omitted']}, "
                       f"false contra {w['false_contradictions']}) pitch {p['status_accuracy']:.3f}/{p['covered_accuracy']:.3f}")
    # ties -> the stricter setting (more content words, higher cosine floor): fewer NLI calls,
    # less room for false partials on talks unlike the synthetic set
    best = max(rows, key=lambda r: (r["whisper"]["macro_f1"], r["oracle"]["macro_f1"],
                                    -r["whisper"]["false_partial_on_omitted"],
                                    r["params"].get("piece_min_words", 0),
                                    r["params"].get("piece_min_similarity", 0)))
    print("best by dev whisper macro-F1:", best["params"], flush=True)
    print("saved", save("partial_pieces_dev.json", {"split": "dev", "grid": rows, "best": best["params"]}))


if __name__ == "__main__":
    main()
