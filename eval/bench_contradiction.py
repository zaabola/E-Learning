"""Contradiction precision and recall at pair level (correction plan, Phases 0 and 3).

    python -m eval.bench_contradiction                 # dev: every rule
    python -m eval.bench_contradiction --split test    # score test ONCE, after choosing on dev

Pairs = data/synthetic/contradiction_traps.json (traps: near-paraphrases an NLI model may read as
opposite, plus true contradictions) + every gold pair of data/synthetic/cases.json in the same
split (script unit vs its gold spoken units; gold contradiction or not). A pair is decided the
way the matcher decides it: NLI contradiction >= threshold and the similarity gate
(psa.stages.compare). False contradictions are listed one by one: they are the most harmful
error (a student told they said the opposite).

Rules compared (config overrides of psa.config.MatchingConfig):
  current     NLI (deberta-v3-small) + cosine gate 0.60, no cue (the matcher before Phase 3)
  cue         + an explicit contrast cue (psa.stages.contrast) is required
  cue+gate45  cue, and the cosine gate lowered to 0.45 (M4: low-similarity contradictions)
  cue+gate40  cue, cosine gate 0.40
"""

from __future__ import annotations

import argparse
import json

from eval.common import ROOT, load_cases, save
from psa.config import MatchingConfig
from psa.schemas import MatchLabel
from psa.stages.compare import NLIVerifier, SemanticComparator

TRAPS = ROOT / "data" / "synthetic" / "contradiction_traps.json"


def pairs(split: str) -> list[dict]:
    out = [dict(p, source="trap") for p in json.loads(TRAPS.read_text(encoding="utf-8"))[split]]
    for c in load_cases():
        if c["split"] != split:
            continue
        for v in c["variants"]:
            for g in v["gold"]:
                if not g["o"]:
                    continue
                out.append({"script": c["script_units"][g["s"]],
                            "spoken": " ".join(v["spoken_units"][o] for o in g["o"]),
                            "gold": "contradiction" if g["label"] == "contradiction" else "not_contradiction",
                            "source": f"{v['id']} S{g['s'] + 1}"})
    return out


RULES = {
    "current": {"contradiction_needs_cue": False},
    "cue": {"contradiction_needs_cue": True},
    "cue+gate45": {"contradiction_needs_cue": True, "contradiction_min_similarity": 0.45},
    "cue+gate40": {"contradiction_needs_cue": True, "contradiction_min_similarity": 0.40},
}


def decide(rule: str, ps: list[dict], cfg: MatchingConfig) -> list[bool]:
    if rule not in RULES:
        raise SystemExit(f"unknown rule {rule}; choose from {list(RULES)}")
    cfg = cfg.model_copy(update=RULES[rule])
    comp = SemanticComparator(cfg)
    nli = NLIVerifier(cfg)
    sims = []
    for p in ps:
        e = comp._embed([p["script"], p["spoken"]])
        sims.append(float(e[0] @ e[1]))
    verdicts = nli.verify([(p["script"], p["spoken"], s) for p, s in zip(ps, sims)])
    return [v.label == MatchLabel.CONTRADICTION for v in verdicts]


def score(ps, pred) -> dict:
    tp = sum(p["gold"] == "contradiction" and y for p, y in zip(ps, pred))
    fp = [p for p, y in zip(ps, pred) if y and p["gold"] != "contradiction"]
    fn = [p for p, y in zip(ps, pred) if not y and p["gold"] == "contradiction"]
    n_c = sum(p["gold"] == "contradiction" for p in ps)
    return {"pairs": len(ps), "gold_contradictions": n_c, "found": tp,
            "false_contradictions": len(fp), "missed": len(fn),
            "precision": round(tp / (tp + len(fp)), 3) if tp + len(fp) else None,
            "recall": round(tp / n_c, 3) if n_c else None,
            "false_list": [(p["source"], p["script"], p["spoken"]) for p in fp],
            "missed_list": [(p["source"], p["script"], p["spoken"]) for p in fn]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--rules", nargs="+", default=list(RULES))
    args = ap.parse_args()
    ps = pairs(args.split)
    out = {}
    for rule in args.rules:
        r = score(ps, decide(rule, ps, MatchingConfig()))
        out[rule] = r
        print(f"[{args.split}] {rule:10s} pairs {r['pairs']} | gold contradictions {r['gold_contradictions']} | "
              f"found {r['found']} | FALSE {r['false_contradictions']} | missed {r['missed']} | "
              f"precision {r['precision']} recall {r['recall']}", flush=True)
        for src, s, o in r["false_list"]:
            print(f"     false: [{src}] {s!r} vs {o!r}", flush=True)
        for src, s, o in r["missed_list"]:
            print(f"     missed: [{src}] {s!r} vs {o!r}", flush=True)
    print("saved", save(f"contradiction_{args.split}.json", out))


if __name__ == "__main__":
    main()
