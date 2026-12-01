"""Idea-segmentation benchmark (correction plan, Phases 0 and 1).

    python -m eval.bench_segmentation               # dev and test

The synthetic cases already contain hand-cut idea units (script_units, spoken_units: one
proposition each, noun lists whole; docs/annotation_guidelines.md). Here they are JOINED into
one paragraph, and the extractor must cut them again:
  script  RuleBasedIdeaExtractor.from_script([joined])
  spoken  RuleBasedIdeaExtractor.from_text(joined)   (as a transcript, no paragraph breaks)
A gold unit counts as recovered when one extracted unit has token Jaccard >= 0.8 with it.
Reported: unit recall (gold units recovered), unit precision (extracted units that match a
gold unit), and the number of units (over- vs under-splitting).
"""

from __future__ import annotations

import argparse
import re

from eval.common import load_cases, save
from psa.stages.ideas import RuleBasedIdeaExtractor


def toks(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def jacc(a: str, b: str) -> float:
    x, y = toks(a), toks(b)
    return len(x & y) / len(x | y) if x | y else 0.0


def match(gold: list[str], got: list[str], thr: float = 0.8) -> tuple[int, int]:
    rec = sum(1 for g in gold if any(jacc(g, x) >= thr for x in got))
    prec = sum(1 for x in got if any(jacc(g, x) >= thr for g in gold))
    return rec, prec


def run(split: str) -> dict:
    ex = RuleBasedIdeaExtractor()
    r = {"script": [0, 0, 0, 0], "spoken": [0, 0, 0, 0]}   # recovered, gold, precise, extracted
    misses = []
    for c in load_cases():
        if c["split"] != split:
            continue
        sets = [("script", c["script_units"], c["id"])] + \
               [("spoken", v["spoken_units"], v["id"]) for v in c["variants"]]
        for kind, gold, name in sets:
            joined = " ".join(gold)
            units = ex.from_script([joined]) if kind == "script" else ex.from_text(joined)
            got = [u.text for u in units if u.weight > 0]
            rec, prec = match(gold, got)
            a = r[kind]
            a[0] += rec
            a[1] += len(gold)
            a[2] += prec
            a[3] += len(got)
            if rec < len(gold):
                misses.append({"set": name, "kind": kind, "gold": gold, "got": got})
    out = {}
    for kind, (rec, n, prec, m) in r.items():
        out[kind] = {"gold_units": n, "extracted_units": m, "recall": round(rec / n, 3) if n else None,
                     "precision": round(prec / m, 3) if m else None}
    out["misses"] = misses
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=4, help="print this many mis-segmented sets")
    args = ap.parse_args()
    res = {}
    for split in ("dev", "test"):
        r = run(split)
        res[split] = r
        for kind in ("script", "spoken"):
            k = r[kind]
            print(f"[{split}] {kind:6s} gold {k['gold_units']:3d} extracted {k['extracted_units']:3d} | "
                  f"unit recall {k['recall']} precision {k['precision']}", flush=True)
        for m in r["misses"][: args.show]:
            print(f"   {m['set']} ({m['kind']}): gold {m['gold']}\n      got {m['got']}", flush=True)
    print("saved", save("segmentation.json", res))


if __name__ == "__main__":
    main()
