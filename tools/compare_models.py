"""Compare several small classifiers for eye contact, on the same data and the same fair test.

  python tools/compare_models.py              # table + save the best as models/gaze_clf.joblib (if it beats the rule)
  python tools/compare_models.py --dry-run    # table only
  python tools/compare_models.py --only logreg,forest,hgb

Every model gets the same inputs as train_gaze.py (MediaPipe eye scores, head angles, iris position, and the old
rule's verdict) and is tested the same way: GroupKFold by person, so the score is on people it never saw.
CPU only, at most 2 cores, so the PC stays cool. Typically 1-5 minutes in total.

Columns:
  all / glasses / Columbia / web   balanced accuracy = average of "looking" right and "away" right
  ms/frame                         time to decide one webcam frame in the live app (the app needs < ~5 ms)
  fit s                            time to train once on all the data
"""
import argparse
import glob
import inspect
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from coach.gaze import FEATURE_NAMES, GazeModel  # noqa: E402
from train_gaze import load, scores  # noqa: E402

JOBS = 2  # CPU cores a model may use


def candidates():
    """name -> (description, factory, max training rows or None). All are scikit-learn style."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    c = {
        "logreg": ("logistic regression (a weighted sum, the simplest)",
                   lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)), None),
        "linsvm": ("linear SVM (straight-line boundary, max margin)",
                   lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.5, max_iter=20000)), None),
        "rbfsvm": ("RBF SVM (curved boundary)",
                   lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale")), 6000),
        "knn": ("k-nearest neighbours (vote of the 25 most similar examples)",
                lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(25, weights="distance")), None),
        "mlp": ("small neural network (2 layers: 64, 32)",
                lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, max_iter=400,
                                                                      early_stopping=True, random_state=0)),
                None),
        # depth limit: unlimited trees memorise the rare "looking" examples and then never predict it
        "forest": ("random forest (100 trees, each votes)",
                   lambda: RandomForestClassifier(100, max_depth=10, min_samples_leaf=5, n_jobs=JOBS,
                                                  random_state=0), None),
        "hgb": ("gradient-boosted trees (current default)",
                lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                                       l2_regularization=1.0, random_state=0), None),
    }
    try:
        from lightgbm import LGBMClassifier
        c["lightgbm"] = ("LightGBM (boosted trees, another library)",
                         lambda: LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05,
                                                n_jobs=JOBS, verbose=-1, random_state=0), None)
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier
        c["xgboost"] = ("XGBoost (boosted trees, another library)",
                        lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, n_jobs=JOBS,
                                              tree_method="hist", random_state=0), None)
    except ImportError:
        pass
    return c


def fit(model, X, y, w, max_rows, rng):
    """Fit with weights. Models that can't take weights (kNN, some MLPs), or that are too slow on many rows
    (RBF SVM), get a weighted resample instead: same balance between classes, fewer rows."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    takes_w = "sample_weight" in inspect.signature(est.fit).parameters
    if takes_w and (max_rows is None or len(y) <= max_rows):
        key = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
        model.fit(X, y, **{key: w})
        return model
    n = min(len(y), max_rows or len(y))
    idx = rng.choice(len(y), size=n, replace=True, p=w / w.sum())
    if len(set(y[idx])) < 2:
        idx = np.arange(len(y))
    model.fit(X[idx], y[idx])
    return model


def single_thread(model):
    """The app decides one frame at a time: extra threads only add overhead there (40+ ms for a forest)."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "n_jobs"):
        est.set_params(n_jobs=1)
    return model


def ms_per_frame(model, row, repeats=300):
    g = GazeModel.from_estimator(model)  # same code path as the app
    g.looking(row[:-1], row[-1])  # warm-up
    t = time.perf_counter()
    for _ in range(repeats):
        g.looking(row[:-1], row[-1])
    return 1000 * (time.perf_counter() - t) / repeats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/gaze")
    ap.add_argument("--only", default="", help="comma-separated model names to try (default: all)")
    ap.add_argument("--webcam-weight", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="models/gaze_clf.joblib")
    args = ap.parse_args()
    os.chdir(ROOT)

    paths = sorted(glob.glob(os.path.join(args.data, "*.csv")))
    if not paths:
        sys.exit(f"no .csv files in {args.data}")
    df = load(paths).dropna(subset=FEATURE_NAMES + ["label"])
    df["label"] = df["label"].astype(int)
    X = np.column_stack([df[FEATURE_NAMES].to_numpy(np.float32), df["rule"].to_numpy(np.float32)])
    y = df["label"].to_numpy()
    rule = df["rule"].to_numpy()
    # weights: both labels count the same in total, your webcam frames count more than photos
    w = np.where(df["source"] == "webcam", args.webcam_weight, 1.0)
    for k in (0, 1):
        w[y == k] *= len(y) / (2 * max(1, (y == k).sum()))

    for col in ("person", "session", "segment"):
        groups = df[col].astype(str).to_numpy()
        if len(set(groups)) >= 2:
            break
    n_splits = min(5, len(set(groups)))
    if n_splits < 2 or len(set(y)) < 2:
        sys.exit("need both labels and at least two people to test fairly")
    print(f"{len(df)} examples ({(y == 1).sum()} looking, {(y == 0).sum()} away), "
          f"{len(set(groups))} {col}s, testing on unseen {col}s ({n_splits} rounds)\n")

    masks = [("all", np.ones(len(df), bool)),
             ("glasses", (df["glasses"] == "yes").to_numpy()),
             ("Columbia", (df["source"] == "columbia").to_numpy()),
             ("web", (df["source"] == "web").to_numpy()),
             ("webcam", (df["source"] == "webcam").to_numpy())]
    masks = [(n, m) for n, m in masks if m.any()]

    def row_of(pred):
        return [scores(y[m], pred[m])[1] for _, m in masks]

    head = f"{'model':<10}" + "".join(f"{n:>10}" for n, _ in masks) + f"{'ms/frame':>10}{'fit s':>8}"
    print(head)
    print("-" * len(head))
    print(f"{'old rule':<10}" + "".join(f"{v:>10.1%}" for v in row_of(rule)) + f"{'~0':>10}{'-':>8}")

    from sklearn.model_selection import GroupKFold
    cands = candidates()
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    results = []
    for name, (desc, make, max_rows) in cands.items():
        if only and name not in only:
            continue
        rng = np.random.default_rng(0)
        pred = np.zeros_like(y)
        try:
            for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
                if len(set(y[tr])) < 2:
                    pred[te] = y[tr][0]
                    continue
                pred[te] = fit(make(), X[tr], y[tr], w[tr], max_rows, rng).predict(X[te])
            t = time.perf_counter()
            final = single_thread(fit(make(), X, y, w, max_rows, rng))
            fit_s = time.perf_counter() - t
            ms = ms_per_frame(final, X[0])
        except Exception as e:  # one model failing shouldn't stop the comparison
            print(f"{name:<10}failed: {e}")
            continue
        vals = row_of(pred)
        results.append((vals[0], -ms, name, final, ms))
        print(f"{name:<10}" + "".join(f"{v:>10.1%}" for v in vals) + f"{ms:>10.2f}{fit_s:>8.1f}")

    print("\nwhat they are:")
    for name, (desc, _, _) in cands.items():
        if not only or name in only:
            print(f"  {name:<9} {desc}")
    if not results:
        return
    rule_b = row_of(rule)[0]
    best_b, _, best, model, ms = max(results)
    print(f"\nbest: {best} ({best_b:.1%} vs old rule {rule_b:.1%}, {ms:.2f} ms per frame)")
    if args.dry_run:
        return
    if best_b <= rule_b:
        print("NOT saved: no model beat the old rule on unseen people.")
        return
    import joblib
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "uses_rule": True, "threshold": 0.5,
                 "info": {"name": best, "examples": int(len(df)), "files": [os.path.basename(p) for p in paths],
                          "held_out_by": col, "rule_balanced_acc": rule_b, "model_balanced_acc": best_b,
                          "ms_per_frame": ms}}, args.out)
    print(f"saved {args.out}. The app uses it from the next start; delete the file to go back to the old rule.")


if __name__ == "__main__":
    main()
