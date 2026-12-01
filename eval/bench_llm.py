"""Pick the local LLM (spec 9 'Model selection rules'): DEV split only.

    python -m eval.bench_llm --speed                      # tok/s per model (and thread counts)
    python -m eval.bench_llm --verifier                   # judge F1 on cascade-routed dev units
    python -m eval.bench_llm --report                     # report JSON validity / grounding
    python -m eval.bench_llm --all --models qwen3-4b-instruct-2507 phi-4-mini-instruct

Criteria, in order: verifier macro-F1 on routed dev units, report first-attempt validator
pass rate (grounding violations), valid-JSON rate, latency. Results go to
eval/results/llm_benchmark.json (merged per section, so sections can run separately).

Run on an IDLE machine: CPU load at the start of each section is recorded, and numbers taken
while a render/simulation is running are not comparable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from eval.common import RESULTS, SCRIPT_LABELS, Progress, iter_variants, oracle_units, prf, save
from psa.config import MatchingConfig
from psa.llm.providers import LOCAL_MODELS, available_models, default_threads, get_provider
from psa.schemas import Tone
from psa.stages.compare import CascadeVerifier, JudgeDecision, NLIVerifier, SemanticComparator

OUT = "llm_benchmark.json"
# Dev-best NLI settings (matching_benchmark.json) with the wider cascade retrieval.
CASCADE_CFG = dict(embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                   nli_model="cross-encoder/nli-deberta-v3-small", verifier="cascade",
                   entail_threshold=0.7, contradiction_threshold=0.5, partial_similarity=0.6,
                   llm_min_similarity=0.3, retrieval_floor=0.15, top_k=5)


def machine_load() -> dict:
    out: dict = {}
    try:
        import psutil

        out["cpu_percent"] = psutil.cpu_percent(interval=1.0)
        out["free_ram_gb"] = round(psutil.virtual_memory().available / 2**30, 1)
    except ImportError:
        try:
            ps = ("(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average;"
                  "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)")
            vals = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                  text=True, timeout=30).stdout.split()
            out = {"cpu_percent": float(vals[0]), "free_ram_gb": float(vals[1].replace(",", "."))}
        except Exception as exc:  # noqa: BLE001 - informational only
            out["error"] = str(exc)
    return out


def load_results() -> dict:
    p = RESULTS / OUT
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --------------------------------------------------------------------------- speed

SPEED_PROMPT = ("Summarise in three short sentences why linking words help a listener follow a "
                "presentation. " + "Context: a student gave a talk about online learning. " * 12)


def bench_speed(models: list[str], threads: list[int], n_ctx: int) -> dict:
    from psa.llm import providers

    rows = []
    prog = Progress(len(models) * len(threads), "speed")
    for name in models:
        for th in threads:
            providers._load.cache_clear()
            llm = get_provider(name, temperature=0.0, n_ctx=n_ctx, n_threads=th)
            t0 = time.time()
            model = providers._load(name, n_ctx, th)
            load_s = round(time.time() - t0, 1)
            # reset() drops the KV cache so the 2nd call re-evaluates the prompt too
            # (llama.cpp otherwise reuses a matching prefix and the subtraction is wrong).
            model.reset()
            first = llm.chat("You are concise.", SPEED_PROMPT, max_tokens=1)    # ~ prompt eval
            model.reset()
            gen = llm.chat("You are concise.", SPEED_PROMPT, max_tokens=96)
            gen_s = max(gen.seconds - first.seconds, 1e-6)
            rows.append({"model": name, "threads": th, "n_ctx": n_ctx, "load_s": load_s,
                         "prompt_tokens": first.prompt_tokens,
                         "prompt_tok_per_s": round((first.prompt_tokens or 0) / max(first.seconds, 1e-6), 1),
                         "gen_tokens": gen.completion_tokens,
                         "gen_tok_per_s": round(((gen.completion_tokens or 1) - 1) / gen_s, 2)})
            prog.step(note=str(rows[-1]))
    return {"rows": rows}


# --------------------------------------------------------------------------- verifier


class _Recorder:
    """Judge stand-in: records what the cascade would send to the LLM, returns no decision."""

    model_id = "recorder"

    def __init__(self):
        self.calls: list[dict] = []
        self.script, self.topic = [], None

    def set_context(self, script_texts, topic):
        self.script, self.topic = list(script_texts), topic

    def judge(self, script_text, candidates):
        self.calls.append({"script": script_text, "candidates": list(candidates),
                           "context": list(self.script), "topic": self.topic})
        return None


def routed_units(split: str = "dev") -> list[dict]:
    """Script units the cascade routes to the LLM, with their gold label and gold spoken text."""
    cfg = MatchingConfig(**CASCADE_CFG)
    nli = NLIVerifier(cfg)
    units = []
    for case, var in iter_variants(split):
        S = oracle_units(case["script_units"], "script", "S")
        O = oracle_units(var["spoken_units"], "speech", "O")
        rec = _Recorder()
        SemanticComparator(cfg, verifier=CascadeVerifier(cfg, judge=rec, nli=nli)).compare(
            S, O, topic=case["topic"])
        gold = {S[g["s"]].text: g for g in var["gold"]}
        for c in rec.calls:
            g = gold[c["script"]]
            c.update(variant=var["id"], gold_label=g["label"],
                     gold_texts=[O[j].text for j in g["o"]])
            units.append(c)
    return units


def bench_verifier(models: list[str], limit: int | None, checkpoint=None) -> dict:
    from psa.llm.tasks import LLMJudge

    units = routed_units("dev")[:limit] if limit else routed_units("dev")
    print(f"{len(units)} routed dev units", flush=True)
    out = {"n_units": len(units),
           "gold_distribution": {lab: sum(u["gold_label"] == lab for u in units)
                                 for lab in SCRIPT_LABELS},
           "models": {}}
    for name in models:
        judge = LLMJudge(get_provider(name, temperature=0.0, n_ctx=2048))
        gold, pred, aligned, n_align, secs, toks, valid = [], [], 0, 0, [], [], 0
        prog = Progress(len(units), f"judge {name}")
        for u in units:
            judge.set_context(u["context"], u["topic"])
            d: JudgeDecision | None = judge.judge(u["script"], u["candidates"])
            r = judge.log[-1]
            valid += d is not None
            if r.get("seconds") and not r["cached"]:
                secs.append(r["seconds"])
                toks.append(r.get("completion_tokens") or 0)
            lab = d.label.value if d else "uncertain"
            gold.append(u["gold_label"])
            pred.append("not_detected" if lab == "uncertain" else lab)
            if d and d.candidate is not None and lab == u["gold_label"]:
                n_align += 1
                chosen = u["candidates"][d.candidate]
                aligned += any(t in chosen for t in u["gold_texts"])
            prog.step(note=f"gold={u['gold_label']} pred={lab}"
                      + (" (cached)" if r["cached"] else f" {r.get('seconds')}s"))
        out["models"][name] = {
            "model_id": judge.model_id, "licence": LOCAL_MODELS[name][2],
            "labels": prf(gold, pred, SCRIPT_LABELS),
            "valid_rate": round(valid / len(units), 3) if units else None,
            "alignment_accuracy": round(aligned / n_align, 3) if n_align else None,
            "mean_seconds": round(sum(secs) / len(secs), 2) if secs else None,
            "n_timed_calls": len(secs),
            "gen_tok_per_s": round(sum(toks) / sum(secs), 2) if secs else None,
            "predictions": [{"variant": u["variant"], "script": u["script"], "gold": g, "pred": p_}
                            for u, g, p_ in zip(units, gold, pred)],
        }
        m = out["models"][name]
        print(f"{name:28s} F1={m['labels']['macro_f1']:.3f} acc={m['labels']['accuracy']:.3f} "
              f"valid={m['valid_rate']} align={m['alignment_accuracy']} "
              f"s/call={m['mean_seconds']}", flush=True)
        if checkpoint:
            checkpoint(out)          # save after each model: a stopped run keeps finished models
    return out


# --------------------------------------------------------------------------- report


def bench_report(models: list[str], n_payloads: int) -> dict:
    from eval.fixtures import payload_from_case
    from psa.llm.tasks import generate_report

    payloads = []
    for case, var in list(iter_variants("dev"))[:n_payloads]:
        for tone, reliable in ((Tone.NEUTRAL, True), (Tone.PLAYFUL, True), (Tone.PLAYFUL, False)):
            payloads.append((var["id"], tone, reliable, *payload_from_case(case, var, tone, reliable)))
    out = {"n_payloads": len(payloads), "payload_source": "eval/fixtures.py (synthetic Stage 7)",
           "models": {}}
    for name in models:
        llm = get_provider(name, n_ctx=4096)
        rows = []
        prog = Progress(len(payloads), f"report {name}")
        for vid, tone, reliable, p, transcript in payloads:
            report, info = generate_report(p, llm=llm, transcript_text=transcript)
            att = info["attempts"]
            rows.append({"variant": vid, "tone": tone.value, "reliable": reliable,
                         "first_valid_json": bool(att and att[0].get("valid_json")),
                         "first_pass": bool(att and att[0].get("valid_json") and not att[0]["errors"]),
                         "final_pass": info["fallback"] is None,
                         "fallback": info["fallback"],
                         "errors": [e for a in att for e in a["errors"]],
                         "seconds": round(sum(a.get("seconds") or 0 for a in att), 1),
                         "completion_tokens": sum(a.get("completion_tokens") or 0 for a in att),
                         "joke": report.joke})
            prog.step(note=f"{vid} {tone.value} reliable={reliable} "
                      + ("pass" if rows[-1]["final_pass"] else "FALLBACK")
                      + f" {rows[-1]['seconds']}s {rows[-1]['errors'][:2]}")
        n = len(rows)
        out["models"][name] = {
            "first_valid_json_rate": round(sum(r["first_valid_json"] for r in rows) / n, 3),
            "first_attempt_pass_rate": round(sum(r["first_pass"] for r in rows) / n, 3),
            "final_pass_rate": round(sum(r["final_pass"] for r in rows) / n, 3),
            "grounding_violations": sum(len(r["errors"]) for r in rows),
            "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
            "rows": rows,
        }
    return out


def select(res: dict) -> dict:
    ver = res.get("verifier", {}).get("models", {})
    rep = res.get("report", {}).get("models", {})
    names = sorted(set(ver) | set(rep))

    def key(n):
        v, r = ver.get(n, {}), rep.get(n, {})
        return (v.get("labels", {}).get("macro_f1", 0.0), r.get("first_attempt_pass_rate", 0.0),
                v.get("valid_rate", 0.0), -(v.get("mean_seconds") or 1e9))

    ranked = sorted(names, key=key, reverse=True)
    return {"ranking": ranked, "selected": ranked[0] if ranked else None,
            "rule": "dev verifier macro-F1, then report first-attempt pass rate, "
                    "then valid-JSON rate, then latency"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--threads", nargs="*", type=int, default=[default_threads()])
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None, help="max routed units (verifier)")
    ap.add_argument("--n-payloads", type=int, default=3, help="dev variants (x3 tone/reliability)")
    ap.add_argument("--list-routed", action="store_true", help="print routed dev units, no LLM")
    args = ap.parse_args()

    if args.list_routed:
        for u in routed_units("dev"):
            print(f"[{u['gold_label']:12s}] {u['script']}\n    " + "\n    ".join(u["candidates"]))
        return
    models = args.models or available_models()
    res = load_results()
    sections = [s for s in ("speed", "verifier", "report") if args.all or getattr(args, s)]
    for sec in sections:
        load = machine_load()
        print(f"== {sec}: machine load {load}", flush=True)
        if sec == "speed":
            data = bench_speed(models, args.threads, args.n_ctx)
        elif sec == "verifier":
            from psa.llm.tasks import JUDGE_PROMPT_VERSION

            def ckpt(partial, load=load):
                res["verifier"] = dict(partial, machine_at_start=load, partial=True,
                                       prompt_version=JUDGE_PROMPT_VERSION)
                save(OUT, res)
            data = bench_verifier(models, args.limit, checkpoint=ckpt)
            data["prompt_version"] = JUDGE_PROMPT_VERSION
        else:
            data = bench_report(models, args.n_payloads)
        data["machine_at_start"] = load
        data["date"] = time.strftime("%Y-%m-%d %H:%M")
        res[sec] = data
        save(OUT, res)
    res["selection"] = select(res)
    print("selection:", res["selection"])
    print("->", save(OUT, res))


if __name__ == "__main__":
    main()
