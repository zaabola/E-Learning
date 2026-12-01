"""Real-world CHECK cases (correction plan, Phase 0): confirm fixes, never tune on them.

    python -m eval.check_real                    # every test_*/check_case.json found locally

A check case lives in a git-ignored test_*/ folder: the recording, script.md, result.json
(the app's run) and check_case.json (true narration + expected units with labels). The text
path is run on (a) the TRUE narration and (b) the Whisper transcript saved in result.json, so
recognition problems and matching problems can be told apart. Extracted script units are mapped
to expected units by token containment. Nothing is written to the repository.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from eval.common import ROOT
from psa.config import MatchingConfig
from psa.schemas import PipelineResult
from psa.stages.compare import SemanticComparator
from psa.stages.ideas import RuleBasedIdeaExtractor
from psa.stages.script import load_script

POS = ("equivalent", "partial")


def toks(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def owner(unit: str, expected: list[dict]) -> int:
    """Index of the expected unit that contains most of this extracted unit."""
    u = toks(unit)
    return max(range(len(expected)), key=lambda i: len(u & toks(expected[i]["unit"])) / (len(u) or 1))


def check(folder: Path) -> None:
    case = json.loads((folder / "check_case.json").read_text(encoding="utf-8"))
    exp = case["expected"]
    script = load_script(text=(folder / "script.md").read_text(encoding="utf-8"))
    ex = RuleBasedIdeaExtractor()
    S = [u for u in ex.from_script(script.paragraphs) if u.weight > 0]
    comp = SemanticComparator(MatchingConfig())
    speeches = {"true narration": case["narration"]}
    if (folder / "result.json").exists():
        r = PipelineResult.model_validate_json((folder / "result.json").read_text(encoding="utf-8"))
        speeches["Whisper (saved run)"] = r.transcript.text
    print(f"== {folder.name}: {len(S)} extracted script units vs {len(exp)} expected units")
    for name, text in speeches.items():
        m = {x.script_id: x.label.value for x in comp.compare(S, ex.from_text(text)) if x.script_id}
        got = {}                                   # expected index -> best label among its units
        rank = {"equivalent": 4, "partial": 3, "uncertain": 2, "contradiction": 1, "not_detected": 0}
        for u in S:
            i = owner(u.text, exp)
            lab = m.get(u.id, "not_detected")
            if lab == "contradiction":
                got.setdefault(i, set()).add("contradiction")
            got.setdefault(i, set()).add(lab)
        n_pos = sum(e["label"] in POS for e in exp)
        found = sum(1 for i, e in enumerate(exp) if e["label"] in POS and got.get(i, set()) & set(POS))
        exact = sum(1 for i, e in enumerate(exp)
                    if max(got.get(i, {"not_detected"}), key=lambda x: rank[x]) == e["label"])
        false_c = sum(1 for i, e in enumerate(exp) if "contradiction" in got.get(i, set())
                      and e["label"] != "contradiction")
        print(f"  [{name}] communicated ideas found {found}/{n_pos} | exact label {exact}/{len(exp)} | "
              f"false contradictions {false_c}")
        for i, e in enumerate(exp):
            print(f"     {e['label']:12s} <- {sorted(got.get(i, {'-'}))}  {e['unit'][:70]!r}")


def main() -> None:
    folders = sorted(p.parent for p in ROOT.glob("test_*/check_case.json"))
    if not folders:
        raise SystemExit("No local check case (test_*/check_case.json).")
    for f in folders:
        check(f)


if __name__ == "__main__":
    main()
