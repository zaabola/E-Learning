"""Tune MatchingConfig.contradiction_min_similarity on DEV only (2026-11-23).

    python -m eval.tune_contradiction_gate

The contradiction rule required cosine >= 0.60 (shared with partial_similarity). Both
contradictions in the dev pitches had NLI contradiction 1.00 but cosine 0.46 / 0.49, so they
were missed. Lowering the gate can create false contradictions between unrelated sentences,
so every value is scored on:
  A. the main synthetic DEV split, oracle units (eval/bench_matching.run_split):
     macro-F1 and contradiction precision / recall
  B. the dev PITCH recordings, text path on the cached transcripts: section contradiction
     recall and false contradicted sections
"""

from __future__ import annotations

import json

from eval.bench_matching import run_split
from eval.common import ROOT, save
from psa.config import FocusConfig, MatchingConfig
from psa.schemas import PipelineResult
from psa.stages.compare import SemanticComparator
from psa.stages.ideas import RuleBasedIdeaExtractor
from psa.stages.pitch import section_coverage
from psa.stages.script import load_script

GRID = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35]


def pitch_dev(cfg: MatchingConfig) -> dict:
    cases = [c for c in json.loads((ROOT / "data/synthetic/pitch_cases.json").read_text(
        encoding="utf-8"))["cases"] if c["split"] == "dev"]
    comp, ex = SemanticComparator(cfg), RuleBasedIdeaExtractor()
    hit = gold_c = false_c = covered_ok = n = 0
    for c in cases:
        for f in sorted((ROOT / "data/cache/pitch_work").glob(f"{c['id']}__*/result.json")):
            r = PipelineResult.model_validate_json(f.read_text(encoding="utf-8"))
            S = ex.from_script(load_script(text=c["script"]).paragraphs)
            titles = ex.last_structure["sections"]
            m = comp.compare(S, ex.from_transcript(r.transcript), topic=c["topic"])
            got = {s.title: s.status for s in section_coverage(m, S, titles, FocusConfig()).sections}
            for t, g in c["gold"].items():
                p = got.get(t, "not_covered")
                n += 1
                gold_c += g == "contradicted"
                hit += g == "contradicted" and p == "contradicted"
                false_c += g != "contradicted" and p == "contradicted"
                covered_ok += (g == "covered") == (p == "covered")
    return {"contradiction_recall": f"{hit}/{gold_c}", "false_contradicted_sections": false_c,
            "covered_accuracy": round(covered_ok / n, 3)}


def main() -> None:
    out = []
    # rows: plain gates (no anchor rule), then the adopted anchor rule (defaults)
    configs = [(f"gate {g:.2f}", MatchingConfig(contradiction_min_similarity=g,
                                                contradiction_anchor_similarity=g)) for g in GRID]
    configs.append(("0.60 | 0.45 + >=2 shared words (default)", MatchingConfig()))
    for g, cfg in configs:
        a = run_split(SemanticComparator(cfg), "dev")
        sl = a["script_labels"]
        b = pitch_dev(cfg)
        row = {"gate": g, "dev_macro_f1": sl["macro_f1"], "dev_contradiction": sl["contradiction"],
               "pitch_dev": b}
        out.append(row)
        print(f"{g:40s} | main dev macro-F1 {sl['macro_f1']:.3f}, contradiction P "
              f"{sl['contradiction']['precision']:.2f} R {sl['contradiction']['recall']:.2f} | pitch dev "
              f"contradiction {b['contradiction_recall']}, false contradicted {b['false_contradicted_sections']}, "
              f"covered acc {b['covered_accuracy']}", flush=True)
    print("saved", save("contradiction_gate_dev.json", out))


if __name__ == "__main__":
    main()
