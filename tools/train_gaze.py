"""Train the eye-contact classifier on the clips from tools/record_gaze.py (+ optional Columbia Gaze rows).

  python tools/train_gaze.py            # report, and save models/gaze_clf.joblib only if it beats the old rule
  python tools/train_gaze.py --dry-run  # report only, save nothing

Runs on the CPU in a few seconds (scikit-learn gradient-boosted trees). No GPU needed.

The report is the important part. It tests on people/sessions the model did NOT see while training
(otherwise near-identical neighbouring frames make any model look perfect), and compares with the old rule
on exactly the same frames, split by glasses / no glasses. A model that loses is not saved, and the app
refuses to load one that lost.
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from coach.gaze import FEATURE_NAMES  # noqa: E402


def load(paths):
    import pandas as pd
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df


def make_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def scores(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    acc = float((y == pred).mean()) if len(y) else float("nan")
    per = [float((pred[y == k] == k).mean()) for k in (1, 0) if (y == k).any()]
    return acc, (sum(per) / len(per)) if per else float("nan"), int(len(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/gaze", help="folder with the .csv files")
    ap.add_argument("--no-columbia", action="store_true", help="ignore columbia*.csv even if present")
    ap.add_argument("--webcam-weight", type=float, default=3.0,
                    help="how much more one of your webcam frames counts than one Columbia photo")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="models/gaze_clf.joblib")
    args = ap.parse_args()
    os.chdir(ROOT)

    paths = sorted(glob.glob(os.path.join(args.data, "*.csv")))
    if args.no_columbia:
        paths = [p for p in paths if not os.path.basename(p).startswith("columbia")]
    if not paths:
        sys.exit(f"no .csv files in {args.data}: record some with tools/record_gaze.py first")
    df = load(paths)
    df = df.dropna(subset=FEATURE_NAMES + ["label"])
    df["label"] = df["label"].astype(int)
    print(f"{len(df)} frames from {len(paths)} files")
    print(df.groupby(["source", "glasses", "label"]).size().rename("frames").to_string(), "\n")

    # the old rule's verdict is one of the inputs: the model starts from the rule and learns its mistakes
    X = np.column_stack([df[FEATURE_NAMES].to_numpy(np.float32), df["rule"].to_numpy(np.float32)])
    y = df["label"].to_numpy()
    w = np.where(df["source"] == "webcam", args.webcam_weight, 1.0)

    # hold out whole people if we have several, else whole sessions, else whole recording bursts
    for col in ("person", "session", "segment"):
        groups = df[col].astype(str).to_numpy()
        if len(set(groups)) >= 2:
            break
    n_splits = min(5, len(set(groups)))
    if n_splits < 2 or len(set(y)) < 2:
        sys.exit("need both labels and at least two people / sessions / bursts to test fairly: record more")
    print(f"testing on unseen {col}s ({n_splits} rounds)")

    from sklearn.model_selection import GroupKFold
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(set(y[tr])) < 2:
            pred[te] = y[tr][0]
            continue
        m = make_model()
        m.fit(X[tr], y[tr], sample_weight=w[tr])
        pred[te] = m.predict(X[te])

    print(f"\n{'frames':<28}{'n':>7}{'old rule':>12}{'new model':>12}   (balanced accuracy = avg of"
          f" 'looking' and 'away' right)")
    for name, mask in [("all", np.ones(len(df), bool)),
                       ("glasses", (df["glasses"] == "yes").to_numpy()),
                       ("no glasses", (df["glasses"] == "no").to_numpy()),
                       ("Columbia photos", (df["source"] == "columbia").to_numpy()),
                       ("web photos", (df["source"] == "web").to_numpy()),
                       ("web photos, glasses", ((df["source"] == "web") & (df["glasses"] == "yes")).to_numpy()),
                       ("your webcam only", (df["source"] == "webcam").to_numpy()),
                       ("your webcam, glasses", ((df["source"] == "webcam") & (df["glasses"] == "yes")).to_numpy())]:
        if mask.sum() == 0:
            continue
        _, rb, n = scores(y[mask], df["rule"].to_numpy()[mask])
        _, mb, _ = scores(y[mask], pred[mask])
        print(f"{name:<28}{n:>7}{rb:>11.0%}{mb:>12.0%}")

    for k, what in ((1, "looking"), (0, "away")):
        if (y == k).sum() < 300:
            print(f"\nnote: only {(y == k).sum()} '{what}' examples; 1000+ gives steadier results")

    if args.dry_run:
        return
    _, rule_b, _ = scores(y, df["rule"].to_numpy())
    _, model_b, _ = scores(y, pred)
    if model_b <= rule_b:
        print(f"\nNOT saved: the model ({model_b:.0%}) did not beat the old rule ({rule_b:.0%}) on unseen data, "
              "so the app keeps using the rule.\nMore examples from your own webcam (tools/record_gaze.py) "
              "usually fix this.")
        return
    import joblib
    model = make_model()
    model.fit(X, y, sample_weight=w)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "uses_rule": True, "threshold": 0.5,
                 "info": {"frames": int(len(df)), "files": [os.path.basename(p) for p in paths],
                          "held_out_by": col, "rule_balanced_acc": rule_b, "model_balanced_acc": model_b}},
                args.out)
    print(f"\nsaved {args.out} (model {model_b:.0%} vs old rule {rule_b:.0%}). The app uses it from the next "
          "start; delete the file to go back to the old rule.")


if __name__ == "__main__":
    main()
