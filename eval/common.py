"""Shared helpers for evaluation scripts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from psa.schemas import IdeaUnit, MatchLabel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
CASES = ROOT / "data" / "synthetic" / "cases.json"
SCRIPT_LABELS = ["equivalent", "partial", "contradiction", "not_detected"]


class Progress:
    """Remaining-time counter for long loops (CLAUDE.md rule).

        prog = Progress(len(items), "asr base.en")
        for it in items:
            ...
            prog.step(note=it["id"])     # prints [3/96] 12% elapsed 0:41 ETA 4:52 - note

    ETA = mean seconds per finished item x items left. ``every`` limits printing for fast loops.
    """

    def __init__(self, total: int, label: str = "", every: int = 1):
        import time as _t

        self._time = _t.time
        self.total, self.label, self.every = max(int(total), 0), label, max(1, every)
        self.done, self.t0 = 0, self._time()

    @staticmethod
    def fmt(sec: float) -> str:
        sec = int(max(sec, 0))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

    @property
    def elapsed(self) -> float:
        return self._time() - self.t0

    @property
    def eta(self) -> float | None:
        if not self.done:
            return None
        return self.elapsed / self.done * (self.total - self.done)

    def line(self, note: str = "") -> str:
        pct = 100 * self.done / self.total if self.total else 100.0
        eta = "?" if self.eta is None else self.fmt(self.eta)
        head = f"[{self.label}] " if self.label else ""
        return (f"{head}[{self.done}/{self.total}] {pct:.0f}% elapsed {self.fmt(self.elapsed)} "
                f"ETA {eta}" + (f" - {note}" if note else ""))

    def step(self, n: int = 1, note: str = "") -> None:
        self.done += n
        if self.done % self.every == 0 or self.done >= self.total:
            print(self.line(note), flush=True)


def require_dataset(paths: list[Path], name: str) -> None:
    """Stop with a clear hint when an evaluation corpus is not in data/external/."""
    missing = [p for p in paths if not Path(p).exists()]
    if missing or not paths:
        raise SystemExit(f"{name} is not downloaded (missing: {', '.join(str(p) for p in missing) or name}). "
                         f"Run: python -m scripts.download_datasets --only {name}")


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))["cases"]


def iter_variants(split: str | None = None):
    for case in load_cases():
        if split and case["split"] != split:
            continue
        for var in case["variants"]:
            yield case, var


def oracle_units(texts: list[str], source: str, prefix: str) -> list[IdeaUnit]:
    return [IdeaUnit(id=f"{prefix}{i + 1}", source=source, text=t, position=i, sentence_index=i,
                     sentence_text=t) for i, t in enumerate(texts)]


def prf(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    out = {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
        out[lab] = {"precision": round(p_, 3), "recall": round(r_, 3), "f1": round(f, 3),
                    "support": sum(g == lab for g in gold)}
    present = [lab for lab in labels if out[lab]["support"] > 0]
    out["macro_f1"] = round(sum(out[lab]["f1"] for lab in present) / len(present), 3) if present else 0.0
    out["accuracy"] = round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 3) if gold else 0.0
    return out


def confusion(gold: list[str], pred: list[str]) -> dict[str, dict[str, int]]:
    c = Counter(zip(gold, pred))
    labs = sorted(set(gold) | set(pred))
    return {g: {p: c[(g, p)] for p in labs} for g in labs}


def save(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p


def label_of(m) -> str:
    return m.label.value if isinstance(m.label, MatchLabel) else str(m.label)
