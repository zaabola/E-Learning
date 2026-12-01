"""Stage 5 benchmark (spec 13.4): lexical vs embedding vs embedding+NLI vs cascade vs LLM.

Thresholds are grid-searched on the DEV cases only, then frozen and scored on TEST.
Oracle idea units are used, so this measures matching, not segmentation.
UNCERTAIN is scored as not_detected (an abstention is never counted as correct) and its
count is reported separately.

    python -m eval.bench_matching                              # all non-LLM arms
    python -m eval.bench_matching --quick                      # spec embedding model only
    python -m eval.bench_matching --arms cascade               # only the NLI cascade (no LLM)
    python -m eval.bench_matching --arms cascade --llm qwen3-4b-instruct-2507
                                   # + cascade with local LLM judge, + LLM-only verifier
LLM judgements are cached in data/cache/, so threshold grids do not repeat calls.
"""

from __future__ import annotations

import argparse
import itertools
import time

from eval.common import (SCRIPT_LABELS, Progress, confusion, iter_variants, oracle_units, prf, save)
from psa.config import MatchingConfig
from psa.schemas import MatchLabel
from psa.stages.adherence import compute_adherence
from psa.stages.compare import (CascadeVerifier, EmbeddingVerifier, LexicalVerifier, NLIVerifier,
                                SemanticComparator)

EMBEDDINGS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # spec candidate
    "sentence-transformers/all-MiniLM-L6-v2",                       # English, small
    "sentence-transformers/all-mpnet-base-v2",                      # English, larger
]
NLI_MODELS = ["cross-encoder/nli-deberta-v3-small", "cross-encoder/nli-deberta-v3-base"]


def run_split(comp: SemanticComparator, split: str) -> dict:
    gold_l, pred_l, add_g, add_p, align_ok, align_n, cov_err = [], [], [], [], 0, 0, []
    n_uncertain = 0
    unc_l: list[bool] = []
    per_variant = []
    for case, var in iter_variants(split):
        S = oracle_units(case["script_units"], "script", "S")
        O = oracle_units(var["spoken_units"], "speech", "O")
        matches = comp.compare(S, O, topic=case.get("topic"))
        by_s = {m.script_id: m for m in matches if m.script_id}
        gold_used = set()
        for g in var["gold"]:
            sid = S[g["s"]].id
            m = by_s[sid]
            lab = m.label.value
            unc_l.append(lab == MatchLabel.UNCERTAIN.value)
            if lab == MatchLabel.UNCERTAIN.value:
                n_uncertain += 1
                lab = "not_detected"
            gold_l.append(g["label"])
            pred_l.append(lab)
            gold_used.update(g["o"])
            if g["label"] in ("equivalent", "partial", "contradiction") and lab == g["label"]:
                align_n += 1
                align_ok += bool(set(m.spoken_ids) & {O[j].id for j in g["o"]})
        pred_add = {m.spoken_ids[0] for m in matches if m.label == MatchLabel.ADDITIONAL}
        for j, o in enumerate(O):
            add_g.append("additional" if j not in gold_used else "matched")
            add_p.append("additional" if o.id in pred_add else "matched")
        gold_cov = sum(g["label"] == "equivalent" for g in var["gold"]) / len(S)
        adh = compute_adherence(matches, S, O)
        cov_err.append(abs(adh.covered_rate - gold_cov))
        per_variant.append({"variant": var["id"], "gold_covered": round(gold_cov, 3),
                            "pred_covered": adh.covered_rate, "label": adh.adherence_label.value})
    answered = [(g, p) for g, p, u in zip(gold_l, pred_l, unc_l) if not u]
    return {
        "script_labels": prf(gold_l, pred_l, SCRIPT_LABELS),
        # selective view: only the labels the system committed to (abstentions removed)
        "answered_accuracy": round(sum(g == p for g, p in answered) / len(answered), 3)
        if answered else None,
        "uncertain_gold": dict(sorted({g: sum(1 for gg, u in zip(gold_l, unc_l) if u and gg == g)
                                       for g in set(gold_l)}.items())),
        "confusion": confusion(gold_l, pred_l),
        "additional": prf(add_g, add_p, ["additional"])["additional"],
        "alignment_accuracy": round(align_ok / align_n, 3) if align_n else None,
        "coverage_mae": round(sum(cov_err) / len(cov_err), 3),
        "n_labels": len(gold_l),
        "n_uncertain": n_uncertain,
        "per_variant": per_variant,
    }


def tune(make, grid: dict[str, list]) -> tuple[dict, dict]:
    best_params, best_dev, best_key = None, None, -1.0
    keys = list(grid)
    combos = list(itertools.product(*(grid[k] for k in keys)))
    prog = Progress(len(combos), "dev grid", every=max(1, len(combos) // 10))
    for values in combos:
        params = dict(zip(keys, values))
        dev = run_split(make(params), "dev")
        key = dev["script_labels"]["macro_f1"] + 0.25 * dev["additional"]["f1"]
        if key > best_key:
            best_key, best_params, best_dev = key, params, dev
        prog.step(note=f"best dev macro-F1 {best_dev['script_labels']['macro_f1']:.3f}")
    return best_params, best_dev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[],
                    help="local GGUF model names (psa.llm.providers.LOCAL_MODELS) for the LLM arms")
    ap.add_argument("--quick", action="store_true", help="only the spec embedding model")
    ap.add_argument("--arms", nargs="*", default=["lexical", "embedding", "nli", "cascade"],
                    help="subset of: lexical embedding nli nli-uncertain cascade")
    ap.add_argument("--cascade-embedding", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--cascade-nli", default="cross-encoder/nli-deberta-v3-small")
    args = ap.parse_args()
    embs = EMBEDDINGS[:1] if args.quick else EMBEDDINGS
    report: dict = {"configs": []}
    full = set(args.arms) >= {"lexical", "embedding", "nli", "cascade"} and not args.llm

    def record(name, params, dev, t0, make, extra=None):
        comp = make(params)
        test = run_split(comp, "test")
        row = {"config": name, "params": params, "dev": dev, "test": test,
               "seconds": round(time.time() - t0, 1)}
        if hasattr(comp.verifier, "stats"):
            row["test_routing"] = dict(comp.verifier.stats)  # NLI-decided vs LLM calls (test only)
        if extra:
            row.update(extra)
        report["configs"].append(row)
        print(f"{name:70s} dev F1={dev['script_labels']['macro_f1']:.3f} "
              f"test F1={test['script_labels']['macro_f1']:.3f} "
              f"test add-F1={test['additional']['f1']:.3f} test covMAE={test['coverage_mae']:.3f} "
              f"test uncertain={test['n_uncertain']}/{test['n_labels']} "
              f"test answered-acc={test['answered_accuracy']}",
              flush=True)

    # 1. exact word overlap baseline
    t0 = time.time()
    def mk_lex(p):
        cfg = MatchingConfig(retrieval_floor=-1.0, top_k=50, allow_span_pairs=False,
                             additional_max_similarity=p["partial"])
        return SemanticComparator(cfg, verifier=LexicalVerifier(p["eq"], p["partial"]))
    if "lexical" in args.arms:
        params, dev = tune(mk_lex, {"eq": [0.3, 0.4, 0.5, 0.6], "partial": [0.1, 0.15, 0.2, 0.25]})
        record("lexical-jaccard", params, dev, t0, mk_lex)

    for emb in (embs if {"embedding", "nli"} & set(args.arms) else []):
        # 2. embedding-similarity baseline
        t0 = time.time()
        def mk_emb(p, emb=emb):
            cfg = MatchingConfig(embedding_model=emb, verifier="none", **p)
            return SemanticComparator(cfg, verifier=EmbeddingVerifier(cfg))
        if "embedding" in args.arms:
            params, dev = tune(mk_emb, {"equivalent_similarity": [0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
                                        "partial_similarity": [0.35, 0.4, 0.45, 0.5, 0.55]})
            record(f"embedding:{emb.split('/')[-1]}", params, dev, t0, mk_emb)

        # 3. embedding retrieval + NLI cross-encoder verification
        for nli in (NLI_MODELS if "nli" in args.arms else []):
            t0 = time.time()
            shared = NLIVerifier(MatchingConfig(nli_model=nli))  # shares the score cache
            def mk_nli(p, emb=emb, nli=nli, shared=shared):
                cfg = MatchingConfig(embedding_model=emb, nli_model=nli, **p)
                shared.cfg = cfg
                return SemanticComparator(cfg, verifier=shared)
            params, dev = tune(mk_nli, {"entail_threshold": [0.3, 0.5, 0.7],
                                        "partial_similarity": [0.4, 0.5, 0.6],
                                        "contradiction_threshold": [0.5, 0.7, 0.9],
                                        "retrieval_floor": [0.2, 0.3]})
            record(f"embedding:{emb.split('/')[-1]} + nli:{nli.split('/')[-1]}", params, dev, t0, mk_nli)

    # 3b. selected embedding + NLI, ambiguous pairs -> UNCERTAIN vs PARTIAL (same grid)
    if "nli-uncertain" in args.arms:
        emb, nli = args.cascade_embedding, args.cascade_nli
        shared = NLIVerifier(MatchingConfig(nli_model=nli))
        for amb in ("partial", "uncertain"):
            t0 = time.time()
            def mk_nu(p, amb=amb, shared=shared):
                cfg = MatchingConfig(embedding_model=emb, nli_model=nli, ambiguous_label=amb, **p)
                shared.cfg = cfg
                return SemanticComparator(cfg, verifier=shared)
            params, dev = tune(mk_nu, {"entail_threshold": [0.3, 0.5, 0.7],
                                       "partial_similarity": [0.4, 0.5, 0.6],
                                       "contradiction_threshold": [0.5, 0.7, 0.9],
                                       "retrieval_floor": [0.2, 0.3]})
            record(f"embedding:{emb.split('/')[-1]} + nli:{nli.split('/')[-1]} "
                   f"(ambiguous={amb})", params, dev, t0, mk_nu)

    # 4. NLI cascade. Wider retrieval (top_k 5, lower floor) so the judge sees low-cosine
    #    paraphrases; confident NLI cases decided directly; ambiguous -> LLM or UNCERTAIN.
    emb, nli = args.cascade_embedding, args.cascade_nli
    shared = NLIVerifier(MatchingConfig(nli_model=nli))
    cascade_grid = {"entail_threshold": [0.5, 0.7, 0.9],
                    "contradiction_threshold": [0.5, 0.7, 0.9],
                    "partial_similarity": [0.4, 0.5, 0.6],
                    "llm_min_similarity": [0.3, 0.4, 0.5],
                    "retrieval_floor": [0.1, 0.15, 0.2], "top_k": [5]}
    if "cascade" in args.arms:
        for fallback in ("uncertain", "partial"):
            t0 = time.time()
            def mk_cas(p, fallback=fallback):
                cfg = MatchingConfig(embedding_model=emb, nli_model=nli, verifier="cascade",
                                     cascade_fallback=fallback, **p)
                return SemanticComparator(cfg, verifier=CascadeVerifier(cfg, nli=shared))
            params, dev = tune(mk_cas, cascade_grid)
            record(f"cascade(no LLM, fallback={fallback}):{emb.split('/')[-1]} + "
                   f"nli:{nli.split('/')[-1]}", params, dev, t0, mk_cas)

    # 5. local LLM arms: cascade + judge (tuned on dev, judgements cached) and LLM-only.
    if args.llm:
        from psa.llm.providers import available_models, get_provider
        from psa.llm.tasks import LLMJudge, LLMVerifier

        llm_grid = {"entail_threshold": [0.5, 0.7, 0.9], "contradiction_threshold": [0.7, 0.9],
                    "partial_similarity": [0.5], "llm_min_similarity": [0.3, 0.4],
                    "retrieval_floor": [0.15], "top_k": [5]}
        for name in args.llm:
            if name not in available_models():
                print(f"skip {name}: GGUF file not found")
                continue
            judge = LLMJudge(get_provider(name, temperature=0.0, n_ctx=2048))
            t0 = time.time()
            def mk_cj(p, judge=judge):
                cfg = MatchingConfig(embedding_model=emb, nli_model=nli, verifier="cascade", **p)
                return SemanticComparator(cfg, verifier=CascadeVerifier(cfg, judge=judge, nli=shared))
            params, dev = tune(mk_cj, llm_grid)
            n_log = len(judge.log)
            record(f"cascade:{emb.split('/')[-1]} + nli:{nli.split('/')[-1]} + llm:{name}",
                   params, dev, t0, mk_cj)
            calls = [r for r in judge.log[n_log:]]
            secs = [r["seconds"] for r in calls if r["seconds"]]
            report["configs"][-1]["llm_test_calls"] = {
                "n": len(calls), "valid_rate": round(sum(r["valid"] for r in calls) / len(calls), 3)
                if calls else None, "mean_seconds": round(sum(secs) / len(secs), 2) if secs else None}

            t0 = time.time()
            def mk_lo(p, judge=judge):
                cfg = MatchingConfig(embedding_model=emb, retrieval_floor=0.15, top_k=5)
                return SemanticComparator(cfg, verifier=LLMVerifier(judge))
            dev = run_split(mk_lo({}), "dev")
            record(f"embedding:{emb.split('/')[-1]} + llm-only:{name}", {}, dev, t0, mk_lo)

    best = max(report["configs"], key=lambda r: r["dev"]["script_labels"]["macro_f1"])
    report["selected_by_dev"] = best["config"]
    name = ("matching_benchmark.json" if full else
            "matching_benchmark_" + "_".join(args.arms + (["llm"] if args.llm else [])) + ".json")
    out = save(name, report)
    print("selected (by dev macro-F1):", best["config"], "->", out)


if __name__ == "__main__":
    main()
