"""Phase 3 (M3, M4) dev tuning: contrast cue for contradictions, then a lower similarity gate.
DEV ONLY.

    python -m eval.tune_contradiction_cue        # ~2 min (NLI cache shared across rows)

Same dev sets and scoring as eval/tune_partial_pieces.py (hand-cut units, the cached Whisper
transcripts of the 52 dev recordings, pitch p01-p02 sections), plus the contradiction counts
that matter here: true contradictions found, false contradictions (labels and pitch sections).
The pair-level trap set is eval/bench_contradiction.py.
"""

from __future__ import annotations

import json

from eval.common import ROOT, Progress, save
from eval.tune_partial_pieces import comparator, pitch, summary, synthetic
from psa.schemas import PipelineResult

GRID = [
    {"contradiction_needs_cue": False},
    {"contradiction_needs_cue": True},
    {"contradiction_needs_cue": True, "contradiction_min_similarity": 0.50},
    {"contradiction_needs_cue": True, "contradiction_min_similarity": 0.45},
    {"contradiction_needs_cue": True, "contradiction_min_similarity": 0.40},
]


def contra_counts(gold, pred) -> dict:
    return {"found": sum(g == q == "contradiction" for g, q in zip(gold, pred)),
            "gold": sum(g == "contradiction" for g in gold),
            "false": sum(g != "contradiction" and q == "contradiction" for g, q in zip(gold, pred))}


def main() -> None:
    whisper = json.loads((ROOT / "data/cache/xmodal_text_small.en.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in json.loads((ROOT / "data/synthetic/pitch_cases.json")
                                            .read_text(encoding="utf-8"))["cases"]}
    runs = [(cases[d.name[:3]], PipelineResult.model_validate_json((d / "result.json").read_text(encoding="utf-8")))
            for d in sorted((ROOT / "data/cache/pitch_work").iterdir())
            if cases[d.name[:3]]["split"] == "dev" and (d / "result.json").exists()]
    rows = []
    prog = Progress(len(GRID), "contradiction-cue grid (dev)")
    for params in GRID:
        comp = comparator(params)
        go, qo = synthetic(comp, None)
        gw, qw = synthetic(comp, whisper)
        p = pitch(comp, runs)
        pc = {"found": p["errors"].get("contradicted->contradicted", 0)}
        row = {"params": params, "oracle": {**summary(go, qo), "contradiction": contra_counts(go, qo)},
               "whisper": {**summary(gw, qw), "contradiction": contra_counts(gw, qw)}, "pitch": p}
        # pitch: errors only lists mistakes, so count contradicted sections directly
        row["pitch"]["false_contradicted"] = sum(n for k, n in p["errors"].items()
                                                 if k.endswith("->contradicted"))
        row["pitch"]["contradicted_missed"] = sum(n for k, n in p["errors"].items()
                                                  if k.startswith("contradicted->"))
        rows.append(row)
        o, w = row["oracle"], row["whisper"]
        prog.step(note=f"{params}: oracle {o['macro_f1']:.3f} (contra {o['contradiction']}) | whisper "
                       f"{w['macro_f1']:.3f} (contra {w['contradiction']}) | pitch {p['status_accuracy']:.3f}/"
                       f"{p['covered_accuracy']:.3f} missed {p['contradicted_missed']} false {p['false_contradicted']}")
    print("saved", save("contradiction_cue_dev.json", {"split": "dev", "grid": rows}))


if __name__ == "__main__":
    main()
