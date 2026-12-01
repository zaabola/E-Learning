"""Calibrate the Stage 8 fluency cut-offs against speechocean762 expert fluency ratings.

    python -m eval.calibrate_fluency --n-train 600 --n-test 300     # ~35 min (ASR on CPU)
    python -m eval.calibrate_fluency --analyse-only                  # re-analyse cached features

Method:
1. Extract (cached in data/cache/fluency_features_<split>.jsonl, so the run can resume).
   For each clip, run the production path: Silero VAD, then faster-whisper (ASRConfig),
   then ``psa.stages.proficiency.fluency``.
2. Expert band, from the speechocean762 fluency rubric (0–10):
   8–10 "fluent without noticeable pauses" → 4; 6–7 "a few pauses" → 3;
   4–5 "many pauses" → 2; 0–3 "intermittent" → 1.
3. On TRAIN only: Spearman rho of each feature with the expert score (bootstrap 95 % CI).
   For each feature whose direction matches the rubric and |rho| ≥ MIN_RHO, grid-search
   3 monotone cut-offs (train quantiles) that maximise quadratic-weighted kappa (QWK).
4. On TEST (held-out speakers' clips): compare placeholder vs fitted cut-offs. Use the
   combined band (floor of the median, as in ``psa.scoring``) with QWK, Spearman, and
   exact and within-one agreement.

Limits (recorded with the result): read single sentences, Mandarin-L1 speakers, many
children. Presentations are longer and spontaneous, so the result is evidence, not proof.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from eval.common import ROOT, Progress, save
from psa.config import ASRConfig, FluencyConfig, QualityConfig, ScoringConfig
from psa.scoring import band_down, band_up, combine

PARQUET = {
    "train": ROOT / "data/external/speechocean762/hf/data/train-00000-of-00001.parquet",
    "test": ROOT / "data/external/speechocean762/default/test/0000.parquet",
}
CACHE = ROOT / "data" / "cache"
MIN_RHO = 0.30
# feature -> (ScoringConfig field, direction the rubric expects: +1 higher is better)
FEATURES = {
    "speech_rate_wpm": ("speech_rate_wpm", +1),
    "mid_clause_pauses_per_min": ("mid_clause_pauses_per_min", -1),
    "long_pauses_per_min": ("long_pauses_per_min", -1),
    "filled_pauses_per_100w": ("filled_pauses_per_100w", -1),
    "mean_length_of_run": ("mean_length_of_run", +1),
}
EXTRA = ["pauses_per_min", "phonation_ratio", "articulation_rate_wpm", "mean_pause_s",
         "repetitions_per_100w"]


def expert_band(score: float) -> int:
    return 4 if score >= 8 else 3 if score >= 6 else 2 if score >= 4 else 1


def extract(split: str, n: int, seed: int = 0) -> list[dict]:
    import pyarrow.parquet as pq
    import soundfile as sf

    from psa.schemas import AudioObject, CaptureMode, Transcript
    from psa.stages.asr import FasterWhisperASR, load_16k
    from psa.stages.audio import detect_speech
    from psa.stages.proficiency import _Ev, fluency

    cache = CACHE / f"fluency_features_{split}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["idx"]] = r
    from eval.common import require_dataset

    require_dataset([PARQUET[split]], "speechocean762")
    t = pq.read_table(PARQUET[split], columns=["text", "age", "speaker", "audio", "fluency"])
    idx = sorted(random.Random(seed).sample(range(t.num_rows), min(n, t.num_rows)))
    todo = [i for i in idx if i not in done]
    asr, fcfg, low = FasterWhisperASR(ASRConfig()), FluencyConfig(), QualityConfig().low_word_prob
    prog = Progress(len(todo), f"fluency features {split}", every=10)
    tmp = Path(tempfile.mkdtemp(prefix="psa_flu_"))
    with cache.open("a", encoding="utf-8") as fh:
        for i in todo:
            r = t.slice(i, 1).to_pylist()[0]
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            wav = tmp / f"{split}_{i}.wav"
            sf.write(wav, x, sr)
            samples = load_16k(str(wav))
            segs = detect_speech(samples)
            tr: Transcript = asr.transcribe(str(wav))
            audio = AudioObject(path=str(wav), duration_s=samples.size / 16000, sample_rate=16000,
                                channels=1, capture_mode=CaptureMode.UPLOAD, speech_segments=segs)
            feats, _ = fluency(tr, audio, _Ev(), fcfg, low)
            row = {"idx": i, "speaker": r["speaker"], "age": r["age"],
                   "fluency": r["fluency"], "text": r["text"], "hyp": tr.text,
                   "features": {k: feats.get(k) for k in list(FEATURES) + EXTRA + ["n_words"]}}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            wav.unlink(missing_ok=True)
            done[i] = row
            prog.step(note=f"fluency={r['fluency']} wpm={feats.get('speech_rate_wpm')}")
    return [done[i] for i in idx]


def qwk(a: list[int], b: list[int], k: int = 4) -> float:
    a, b = np.asarray(a) - 1, np.asarray(b) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (w * E).sum()
    return float(1 - (w * O).sum() / den) if den else 0.0


def spearman_ci(x, y, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.integers(0, len(x), len(x))
        r = spearmanr(x[s], y[s]).statistic
        if not np.isnan(r):
            boots.append(r)
    if not boots or np.isnan(rho):          # feature (almost) constant: no correlation estimable
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(rho, 3), round(float(lo), 3), round(float(hi), 3)


def band_of(feat: str, x, cuts) -> int | None:
    return band_up(x, cuts) if FEATURES[feat][1] > 0 else band_down(x, cuts)


def fit_cuts(feat: str, xs: list[float], gold: list[int]) -> tuple[list[float], float]:
    qs = sorted(set(np.round(np.quantile(xs, np.linspace(0.02, 0.98, 25)), 2).tolist()))
    best, best_k = None, -2.0
    for c in itertools.combinations(qs, 3):
        cuts = list(c) if FEATURES[feat][1] > 0 else list(c)[::-1]   # band_down wants descending
        k = qwk([band_of(feat, x, cuts) for x in xs], gold)
        if k > best_k:
            best, best_k = cuts, k
    return best, round(best_k, 3)


def evaluate(rows: list[dict], cuts: dict[str, list[float]], use: list[str], fast_wpm: float) -> dict:
    from scipy.stats import spearmanr

    pred, gold, score = [], [], []
    for r in rows:
        f = r["features"]
        bands = []
        for k in use:
            b = band_of(k, f.get(k), cuts[k])
            if k == "speech_rate_wpm" and b is not None and (f.get(k) or 0) > fast_wpm:
                b = min(b, 3)
            bands.append(b)
        b = combine(bands)
        if b is None:
            continue
        pred.append(b)
        gold.append(expert_band(r["fluency"]))
        score.append(r["fluency"])
    p, g = np.asarray(pred), np.asarray(gold)
    return {"n": len(pred), "qwk": round(qwk(pred, gold), 3),
            "spearman_vs_score": round(float(spearmanr(pred, score).statistic), 3),
            "exact": round(float((p == g).mean()), 3), "within_one": round(float((abs(p - g) <= 1).mean()), 3),
            "pred_bands": {b: int((p == b).sum()) for b in (1, 2, 3, 4)},
            "gold_bands": {b: int((g == b).sum()) for b in (1, 2, 3, 4)}}


def analyse(train: list[dict], test: list[dict]) -> dict:
    sc = ScoringConfig()
    usable = lambda rows, k: [r for r in rows if r["features"].get(k) is not None]  # noqa: E731
    corr = {}
    for k in list(FEATURES) + EXTRA:
        rr = usable(train, k)
        if len(rr) > 20 and len({r["features"][k] for r in rr}) > 1:
            corr[k] = spearman_ci([r["features"][k] for r in rr], [r["fluency"] for r in rr])
    fitted, selected = {}, []
    for k, (_, direction) in FEATURES.items():
        if k not in corr:
            continue
        rho = corr[k][0]
        if np.sign(rho) == direction and abs(rho) >= MIN_RHO:
            rr = usable(train, k)
            fitted[k], kq = fit_cuts(k, [r["features"][k] for r in rr],
                                     [expert_band(r["fluency"]) for r in rr])
            selected.append(k)
            print(f"  fitted {k}: cuts={fitted[k]} train QWK={kq}", flush=True)
    placeholder = {k: getattr(sc, f) for k, (f, _) in FEATURES.items()}
    out = {
        "n_train": len(train), "n_test": len(test),
        "train_fluency_dist": {s: sum(r["fluency"] == s for r in train) for s in range(11)},
        "train_spearman_rho_ci95": corr, "min_rho": MIN_RHO, "selected_features": selected,
        "fitted_cuts": fitted, "placeholder_cuts": placeholder,
        "test_placeholder_all_features": evaluate(test, placeholder, list(FEATURES), sc.fast_wpm),
        "train_placeholder_all_features": evaluate(train, placeholder, list(FEATURES), sc.fast_wpm),
    }
    # Is a gain due to new cut-offs or to the feature choice? Same features, placeholder cuts:
    if selected:
        out["test_placeholder_selected"] = evaluate(test, placeholder, selected, sc.fast_wpm)
    if selected:
        cuts = {**placeholder, **fitted}
        out["test_fitted_selected"] = evaluate(test, cuts, selected, sc.fast_wpm)
        out["train_fitted_selected"] = evaluate(train, cuts, selected, sc.fast_wpm)
        out["test_fitted_all_features"] = evaluate(test, cuts, list(FEATURES), sc.fast_wpm)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    if args.analyse_only:
        load = lambda s: [json.loads(x) for x in (CACHE / f"fluency_features_{s}.jsonl")  # noqa: E731
                          .read_text(encoding="utf-8").splitlines()]
        train, test = load("train"), load("test")
    else:
        train = extract("train", args.n_train)
        test = extract("test", args.n_test, seed=1)
    res = analyse(train, test)
    for k, v in res["train_spearman_rho_ci95"].items():
        print(f"  rho({k}, expert fluency) = {v[0]} [{v[1]}, {v[2]}]")
    for k in ("test_placeholder_all_features", "test_placeholder_selected", "test_fitted_selected",
              "test_fitted_all_features"):
        if k in res:
            print(f"  {k}: {res[k]}")
    print("->", save("fluency_calibration.json", res))


if __name__ == "__main__":
    main()
