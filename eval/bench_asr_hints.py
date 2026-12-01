"""Script-term hints for Whisper (P5): do they help, and do they harm?

    python -m eval.bench_asr_hints              # dev recordings, 3 conditions (~15 min)
    python -m eval.bench_asr_hints --upload <session folder>   # qualitative check on a real upload

Conditions, same audio, same Whisper small.en settings as the app:
  none        no hints (current default)
  own         the recording's own script terms (psa.stages.asr.script_terms)
  unrelated   a fixed list of technical terms that the speaker never says (negative
              control: a hint must not make Whisper hear words that were not spoken)

Measured on the DEV synthetic recordings (52, gold labels) and the dev pitch recordings:
  WER vs the text the TTS voice read (fillers removed on both sides)
  matching macro-F1 of the text path vs gold (synthetic set; UNCERTAIN = not_detected), to
  catch the risk that hints make the transcript look closer to the script than the speech
  hint words inserted: hint terms in the hypothesis that are absent from the reference
Most synthetic scripts contain no rare terms, so this mainly tests "no harm"; the --upload
mode shows the effect on a technical script (qualitative: no reference transcript).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.bench_asr import norm_words, strip_fillers, wer
from eval.common import ROOT, SCRIPT_LABELS, Progress, load_cases, oracle_units, prf, save

AUDIO = ROOT / "data" / "synthetic" / "audio"
UNRELATED = ["AIS", "SAR", "DAS", "ECDSA", "HSM", "LoRa", "Iridium", "P-256", "TIP", "SBD",
             "Sentinel", "Subsea"]


def items(split: str) -> list[dict]:
    man = json.loads((AUDIO / "manifest.json").read_text(encoding="utf-8"))
    out = [dict(m, path=str(AUDIO / m["file"]), kind="synthetic") for m in man if m["split"] == split]
    pc = json.loads((ROOT / "data" / "synthetic" / "pitch_cases.json").read_text(encoding="utf-8"))
    for c in pc["cases"]:
        if c["split"] != split:
            continue
        for w in sorted((AUDIO / "pitch").glob(f"{c['id']}__*.wav")):
            out.append({"file": w.name, "path": str(w), "kind": "pitch", "reference": c["pitch"],
                        "script_text": c["script"], "case": c["id"]})
    return out


def hints_for(it: dict, cond: str) -> str | None:
    from psa.stages.asr import script_terms
    from psa.stages.ideas import RuleBasedIdeaExtractor
    from psa.stages.script import load_script

    if cond == "none":
        return None
    if cond == "unrelated":
        return ", ".join(UNRELATED)
    if it["kind"] == "pitch":
        texts = [u.text for u in RuleBasedIdeaExtractor().from_script(
            load_script(text=it["script_text"]).paragraphs)]
    else:
        texts = it["script_units"]
    return ", ".join(script_terms(texts)) or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--upload", default=None, help="session folder with result.json (qualitative)")
    args = ap.parse_args()
    from psa.config import Settings
    from psa.stages.asr import FasterWhisperASR

    asr = FasterWhisperASR(Settings().asr)
    if args.upload:
        return upload_check(asr, Path(args.upload))
    from psa.stages.audio import preprocess_audio
    from psa.stages.compare import SemanticComparator
    from psa.stages.ideas import RuleBasedIdeaExtractor
    from psa.schemas import CaptureMode, MatchLabel

    s = Settings()
    its = items(args.split)
    conds = ["none", "own", "unrelated"]
    cases = {c["id"]: c for c in load_cases()}
    variants = {v["id"]: (c, v) for c in load_cases() for v in c["variants"]}
    comp, ex = SemanticComparator(s.matching), RuleBasedIdeaExtractor()
    work = ROOT / "data" / "cache" / "hints_wav"
    res = {c: {"err": 0, "n": 0, "inserted": 0, "gold": [], "pred": [], "hinted_items": 0} for c in conds}
    prog = Progress(len(its) * len(conds), f"asr hints {args.split}")
    for it in its:
        wav = preprocess_audio(it["path"], CaptureMode.UPLOAD, s.quality, work_dir=work).path
        ref = strip_fillers(norm_words(it.get("reference_clean") or it["reference"]))
        for cond in conds:
            h = hints_for(it, cond)
            tr = asr.transcribe(wav, hotwords=h)
            hyp = strip_fillers(norm_words(tr.text))
            e, n = wer(ref, hyp)
            r = res[cond]
            r["err"] += e
            r["n"] += n
            r["hinted_items"] += bool(h)
            if h:
                ref_set = set(ref)
                hint_words = {w for t in h.split(", ") for w in norm_words(t)}
                r["inserted"] += sum(1 for w in hyp if w in hint_words and w not in ref_set)
            if it["kind"] == "synthetic":
                c, v = variants[it["variant"]]
                S = oracle_units(c["script_units"], "script", "S")
                by = {m.script_id: m for m in comp.compare(S, ex.from_transcript(tr), topic=c["topic"])
                      if m.script_id}
                for g in v["gold"]:
                    lab = by[S[g["s"]].id].label.value
                    r["gold"].append(g["label"])
                    r["pred"].append("not_detected" if lab == MatchLabel.UNCERTAIN.value else lab)
            prog.step(note=f"{it['file']} {cond}: WER {e}/{n}")
    out = {}
    for cond, r in res.items():
        out[cond] = {"wer": round(r["err"] / r["n"], 4) if r["n"] else None,
                     "inserted_hint_words": r["inserted"], "items_with_hints": r["hinted_items"],
                     "matching": prf(r["gold"], r["pred"], SCRIPT_LABELS) if r["gold"] else None}
        m = out[cond]["matching"]
        print(f"{cond:10s} WER {out[cond]['wer']:.4f} | inserted hint words {r['inserted']} | "
              f"items with hints {r['hinted_items']}/{len(its)} | matching macro-F1 "
              f"{m['macro_f1'] if m else '-'}", flush=True)
    print("saved", save(f"asr_hints_{args.split}.json", out))


def upload_check(asr, folder: Path) -> None:
    from psa.schemas import PipelineResult
    from psa.stages.asr import script_terms
    from psa.stages.ideas import RuleBasedIdeaExtractor

    r = PipelineResult.model_validate_json((folder / "result.json").read_text(encoding="utf-8"))
    ideas = RuleBasedIdeaExtractor().from_script(r.script.paragraphs)
    h = ", ".join(script_terms([u.text for u in ideas]))
    print("hints:", h, flush=True)
    for name, hw in (("without hints", None), ("with hints", h)):
        tr = asr.transcribe(r.audio.path, hotwords=hw)
        print(f"\n== {name}:\n{tr.text}", flush=True)
        low = sum(1 for w in tr.words if (w.raw_probability or 1) < 0.5)
        print(f"   words {len(tr.words)}, below 0.5 raw probability: {low}", flush=True)


if __name__ == "__main__":
    main()
