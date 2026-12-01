"""Stage 2 ASR benchmark: WER, real-time factor, filler retention.

    python -m eval.bench_asr                                  # tiny/base/small.en, both sets
    python -m eval.bench_asr --models base.en --so-n 100
    python -m eval.bench_asr --alt UsefulSensors/moonshine-base   # + alternative ASR (spec Stage 2)

Sets:
- synthetic: data/synthetic/audio (scripts.make_tts_audio). Clean TTS read speech, so an EASY
  case. Its value is filler retention: disfluent files contain known "um/uh" and repetitions;
  run with and without the disfluent initial_prompt (ablation).
- speechocean762 test: a fixed random sample of real L2 read sentences (Mandarin L1, many
  children). Reported overall and by age group (<= 12 vs adult).
- EdAcc test shard (``--edacc-n``, CC BY-SA 4.0): real *spontaneous* conversational English,
  many accents and L1s. Closest public proxy for unscripted student speech.

WER is computed after lower-casing and stripping punctuation. ``wer_verbatim`` keeps fillers
(they are part of the reference); ``wer_content`` removes fillers from both sides.
RTF = transcription seconds / audio seconds on this CPU (lower is faster; < 1 = faster than
real time). Nothing here is tuned, so no dev/test split is needed; both sets are reported.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import tempfile
import time
from pathlib import Path

import soundfile as sf

from eval.common import ROOT, Progress, save
from psa.config import ASRConfig
from psa.stages.asr import FILLERS, FasterWhisperASR, TransformersASR

AUDIO = ROOT / "data" / "synthetic" / "audio"
SO = ROOT / "data" / "external" / "speechocean762" / "default" / "test" / "0000.parquet"
EDACC_DIR = ROOT / "data" / "external" / "edacc"
_TAG = re.compile(r"<[^>]*>|\[[^\]]*\]")


_NUMS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen twenty").split()


def norm_words(text: str) -> list[str]:
    """Lower-case, strip punctuation, spell out 0-20, join dotted abbreviations (A.I. -> ai)."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b((?:[a-z] ?\.\s?){2,})", lambda m: re.sub(r"[\s.]", "", m.group(1)) + " ", text)
    text = re.sub(r"[^\w' ]+", " ", text)
    out = []
    for w in text.split():
        w = w.strip("'")
        if not w:
            continue
        out.append(_NUMS[int(w)] if w.isdigit() and int(w) <= 20 else w)
    return out


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """(edit distance, reference length) - summed over files, then divided (corpus WER)."""
    import jiwer

    if not ref:
        return len(hyp), 0
    out = jiwer.process_words(" ".join(ref), " ".join(hyp) if hyp else "")
    return out.substitutions + out.deletions + out.insertions, len(ref)


def strip_fillers(ws: list[str]) -> list[str]:
    return [w for w in ws if w not in FILLERS]


def make_asr(model: str, prompt: bool):
    if "/" in model:
        return TransformersASR(model)
    return FasterWhisperASR(ASRConfig(model=model, keep_disfluencies=prompt))


def run_set(asr, items: list[dict], label: str = "") -> dict:
    e_v = n_v = e_c = n_c = 0
    secs = dur = 0.0
    fill_ref = fill_hyp = 0
    rows = []
    prog = Progress(len(items), label or asr.model_id, every=max(1, len(items) // 20))
    for it in items:
        t0 = time.time()
        tr = asr.transcribe(it["path"])
        dt = time.time() - t0
        hyp = norm_words(tr.text)
        ref = norm_words(it["reference"])
        a, b = wer(ref, hyp)
        c, d = wer(strip_fillers(ref), strip_fillers(hyp))
        e_v, n_v, e_c, n_c = e_v + a, n_v + b, e_c + c, n_c + d
        secs += dt
        dur += it["duration"]
        if it.get("n_fillers"):
            fill_ref += it["n_fillers"]
            fill_hyp += min(sum(w in FILLERS for w in hyp), it["n_fillers"])
        rows.append({"id": it["id"], "wer_content": round(c / d, 3) if d else None,
                     "hyp": tr.text, "ref": it["reference"], **{k: it[k] for k in it.get("keep", [])}})
        prog.step(note=f"RTF so far {secs / dur:.2f}")
    return {"n": len(items), "audio_min": round(dur / 60, 2),
            "wer_verbatim": round(e_v / n_v, 4) if n_v else None,
            "wer_content": round(e_c / n_c, 4) if n_c else None,
            "rtf": round(secs / dur, 3) if dur else None,
            "filler_retention": round(fill_hyp / fill_ref, 3) if fill_ref else None,
            "rows": rows}


def synthetic_items(style: str | None = None) -> list[dict]:
    man = json.loads((AUDIO / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for m in man:
        if style and m["style"] != style:
            continue
        p = AUDIO / m["file"]
        out.append({"id": m["file"], "path": str(p), "reference": m["reference"],
                    "duration": sf.info(p).duration, "n_fillers": m["n_fillers"],
                    "voice": m["voice"], "style": m["style"], "keep": ["voice", "style"]})
    return out


def speechocean_items(n: int, seed: int = 0) -> list[dict]:
    import pyarrow.parquet as pq

    from eval.common import require_dataset

    require_dataset([SO], "speechocean762")
    t = pq.read_table(SO, columns=["text", "age", "speaker", "audio", "fluency", "accuracy"])
    idx = sorted(random.Random(seed).sample(range(t.num_rows), min(n, t.num_rows)))
    tmp = Path(tempfile.mkdtemp(prefix="psa_so762_"))
    out = []
    for i in idx:
        r = t.slice(i, 1).to_pylist()[0]
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        p = tmp / f"so_{i:04d}.wav"
        sf.write(p, x, sr)
        out.append({"id": f"so_{i:04d}", "path": str(p), "reference": r["text"],
                    "duration": x.shape[0] / sr, "age": r["age"], "speaker": r["speaker"],
                    "group": "child<=12" if r["age"] <= 12 else "adult",
                    "keep": ["age", "group", "speaker"]})
    return out


def edacc_items(n: int, seed: int = 0, min_words: int = 4) -> list[dict]:
    """EdAcc (CC BY-SA 4.0): real spontaneous conversational English from speakers with
    many accents and first languages (shards in data/external/edacc/). Non-speech tags
    (<laugh>, [noise], ...) are removed from the reference; fillers (um, hmm, ah) are kept,
    so filler retention is measured on real speech. Segments with fewer than ``min_words``
    words are skipped. The sample is spread evenly over speakers. Grouped by L1."""
    import pyarrow.parquet as pq

    from eval.common import require_dataset

    require_dataset(sorted(EDACC_DIR.glob("test-*.parquet")), "edacc")
    meta_cols = ["speaker", "text", "accent", "l1", "gender"]
    pool = []
    for f in sorted(EDACC_DIR.glob("test-*.parquet")):
        t = pq.read_table(f, columns=meta_cols)
        for i, r in enumerate(t.to_pylist()):
            if len(_TAG.sub(" ", r["text"]).split()) >= min_words:
                pool.append((f, i, r))
    rng = random.Random(seed)
    by_spk: dict[str, list] = {}
    for x in pool:
        by_spk.setdefault(x[2]["speaker"], []).append(x)
    for v in by_spk.values():
        rng.shuffle(v)
    pick, k = [], 0
    while len(pick) < n and any(k < len(v) for v in by_spk.values()):   # round-robin speakers
        pick += [v[k] for v in by_spk.values() if k < len(v)]
        k += 1
    pick = sorted(pick[:n], key=lambda x: (str(x[0]), x[1]))
    tmp = Path(tempfile.mkdtemp(prefix="psa_edacc_"))
    out, audio_cache = [], {}
    for f, i, r in pick:
        if f not in audio_cache:
            audio_cache.clear()
            audio_cache[f] = pq.read_table(f, columns=["audio"]).column("audio")
        a = audio_cache[f][i].as_py()
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        p = tmp / f"edacc_{f.stem}_{i:05d}.wav"
        sf.write(p, x, sr)
        ref = " ".join(_TAG.sub(" ", r["text"]).split())
        out.append({"id": p.stem, "path": str(p), "reference": ref, "duration": x.shape[0] / sr,
                    "speaker": r["speaker"], "l1": r["l1"], "accent": r["accent"],
                    "n_fillers": sum(w in FILLERS for w in norm_words(ref)),
                    "group": "english_l1" if "english" in r["l1"].lower() else "other_l1",
                    "keep": ["speaker", "l1", "accent", "group"]})
    return out


def group_wer(r: dict, items: list[dict], key: str = "group") -> None:
    hyp = {x["id"]: x["hyp"] for x in r["rows"]}
    for g in sorted({it[key] for it in items}):
        e = n = 0
        sub = [it for it in items if it[key] == g]
        for it in sub:
            a, b = wer(strip_fillers(norm_words(it["reference"])),
                       strip_fillers(norm_words(hyp[it["id"]])))
            e, n = e + a, n + b
        r[f"wer_{g}"] = round(e / n, 4) if n else None
        r[f"n_{g}"] = len(sub)


def rescore() -> None:
    from eval.common import RESULTS

    path = RESULTS / "asr_benchmark.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    for model, row in res["models"].items():
        for key in ("synthetic", "synthetic_disfluent_no_prompt", "speechocean762"):
            if key not in row:
                continue
            r = row[key]
            tot = {"all": [0, 0]}
            for x in r["rows"]:
                ref, hyp = strip_fillers(norm_words(x["ref"])), strip_fillers(norm_words(x["hyp"]))
                e, n = wer(ref, hyp)
                x["wer_content"] = round(e / n, 3) if n else None
                for g in ("all", x.get("group")):
                    if g:
                        tot.setdefault(g, [0, 0])
                        tot[g][0] += e
                        tot[g][1] += n
            r["wer_content"] = round(tot["all"][0] / tot["all"][1], 4)
            for g in ("child<=12", "adult"):
                if g in tot:
                    r[f"wer_{g}"] = round(tot[g][0] / tot[g][1], 4)
        print(f"{model:10s} syn WER={row['synthetic']['wer_content']} | so762 WER="
              f"{row['speechocean762']['wer_content']} child={row['speechocean762'].get('wer_child<=12')} "
              f"adult={row['speechocean762'].get('wer_adult')}")
    res["rescored"] = "number/abbreviation normalisation (norm_words), " + time.strftime("%Y-%m-%d %H:%M")
    print("->", save("asr_benchmark.json", res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["tiny.en", "base.en", "small.en"])
    ap.add_argument("--alt", nargs="*", default=[], help="HF ASR model ids (alternative ASR)")
    ap.add_argument("--so-n", type=int, default=150, help="speechocean762 sample size")
    ap.add_argument("--edacc-n", type=int, default=0, help="EdAcc spontaneous-speech sample size")
    ap.add_argument("--out", default="asr_benchmark.json", help="results file in eval/results/")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute WER from the saved transcripts (after a normalisation change)")
    args = ap.parse_args()
    if args.rescore:
        return rescore()

    syn = [] if args.no_synthetic else synthetic_items()
    so = speechocean_items(args.so_n) if args.so_n else []
    ed = edacc_items(args.edacc_n) if args.edacc_n else []
    print(f"synthetic: {len(syn)} files; speechocean762: {len(so)} utterances; "
          f"EdAcc: {len(ed)} segments", flush=True)
    res: dict = {"date": time.strftime("%Y-%m-%d %H:%M"), "models": {},
                 "notes": "synthetic = clean TTS (easy); speechocean762 = real L2 read speech"}
    for model in args.models + args.alt:
        asr = make_asr(model, prompt=True)
        t0 = time.time()
        asr.transcribe((syn or so or ed)[0]["path"])            # warm-up / model load
        row: dict = {"model_id": asr.model_id, "load_and_first_s": round(time.time() - t0, 1)}
        if syn:
            row["synthetic"] = run_set(asr, syn, f"{model} synthetic")
            if "/" not in model:  # ablation: disfluent files without the disfluent prompt
                dis = [it for it in syn if it["style"] == "disfluent"]
                row["synthetic_disfluent_no_prompt"] = run_set(make_asr(model, prompt=False), dis,
                                                               f"{model} disfluent, no prompt")
                with_prompt = [r for r in row["synthetic"]["rows"] if r["style"] == "disfluent"]
                row["synthetic_disfluent_with_prompt_n"] = len(with_prompt)
        if so:
            r = run_set(asr, so, f"{model} speechocean762")
            grp = {it["id"]: it["group"] for it in so}
            for g in ("child<=12", "adult"):
                sub = [it for it in so if grp[it["id"]] == g]
                if sub:
                    e = n = 0
                    for it in sub:
                        hyp = norm_words(next(x["hyp"] for x in r["rows"] if x["id"] == it["id"]))
                        a, b = wer(norm_words(it["reference"]), hyp)
                        e, n = e + a, n + b
                    r[f"wer_{g}"] = round(e / n, 4) if n else None
                    r[f"n_{g}"] = len(sub)
            row["speechocean762"] = r
        if ed:
            r = run_set(asr, ed, f"{model} EdAcc")
            group_wer(r, ed)
            tmp = {"rows": r["rows"]}
            group_wer(tmp, ed, "l1")
            r["by_l1"] = {k[4:]: v for k, v in tmp.items() if k.startswith("wer_")}
            row["edacc"] = r
            print(f"{model:32s} EdAcc WER={r['wer_content']} RTF={r['rtf']} "
                  + " ".join(f"{k}={v}" for k, v in r.items() if k.startswith("wer_") and k != "wer_verbatim"),
                  flush=True)
        res["models"][model] = row
        s, o = row.get("synthetic", {}), row.get("speechocean762", {})
        nop = row.get("synthetic_disfluent_no_prompt", {})
        print(f"{model:32s} syn WER={s.get('wer_content')} RTF={s.get('rtf')} "
              f"fillers kept={s.get('filler_retention')} (no prompt: {nop.get('filler_retention')}) | "
              f"so762 WER={o.get('wer_content')} child={o.get('wer_child<=12')} "
              f"adult={o.get('wer_adult')} RTF={o.get('rtf')}", flush=True)
        save(args.out, res)
    print("->", save(args.out, res))


if __name__ == "__main__":
    main()
