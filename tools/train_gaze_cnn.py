"""Fine-tune a small pretrained image model (CNN) to tell "looking at the camera" from "looking away".

Meant for a free Kaggle GPU (see tools/KAGGLE.md), but also runs on your PC, gently:
  python tools/train_gaze_cnn.py --data data/crops --batch 16 --gpu-duty 0.5 --folds 1   # local GPU, capped
  python tools/train_gaze_cnn.py --data data/crops --device cpu --folds 1 --epochs 5     # no GPU at all

What it does, in plain words:
  1. Starts from MobileNetV3-small, a network already trained on 1.2 million everyday photos (ImageNet), so it
     already "knows" edges, shapes and textures. That is the pretrained part.
  2. Swaps its last layer (1000 ImageNet classes) for a new one with 2 outputs: away / looking.
  3. Shows it the eye strips from make_crops.py many times, nudging all its weights a little each time
     towards the right answer. That is the fine-tuning. Random changes to each picture (brightness, blur,
     lower resolution, mirror, small shifts) stop it from memorising photos and help it on webcams.
  4. Tests it fairly: people are split into 5 groups (folds); it trains on 4 and is scored on the 5th, people
     it has never seen. Same split for the old rule and the feature model, so the table compares like with like.
  5. Trains once more on everyone and saves gaze_cnn.onnx + gaze_cnn.json, which the coach app can run on the
     CPU. It also reports how many milliseconds one frame takes.

Self-contained on purpose (no imports from the coach folder) so it can be pasted into a Kaggle notebook.
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np

H, W = 72, 224  # must match coach/gaze.py STRIP_H, STRIP_W
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def find_data(path):
    if path and os.path.exists(os.path.join(path, "index.csv")):
        return path
    for p in glob.glob("/kaggle/input/**/index.csv", recursive=True) + glob.glob("**/index.csv", recursive=True):
        return os.path.dirname(p)
    raise SystemExit("index.csv not found: pass --data to the folder made by tools/make_crops.py")


def transforms(train: bool):
    from torchvision import transforms as T

    class Downscale:
        """Simulate a low-resolution webcam: shrink then enlarge back."""
        def __call__(self, img):
            if random.random() < 0.5:
                s = random.uniform(0.3, 0.8)
                small = img.resize((max(8, int(img.width * s)), max(4, int(img.height * s))))
                return small.resize(img.size)
            return img

    if not train:
        return T.Compose([T.Resize((H, W)), T.ToTensor(), T.Normalize(MEAN, STD)])
    t = [T.RandomResizedCrop((H, W), scale=(0.75, 1.0), ratio=(2.6, 3.6)),
         T.RandomHorizontalFlip(),  # a mirrored "looking at the camera" is still looking at the camera
         T.RandomApply([T.RandomRotation(6)], p=0.5),
         T.ColorJitter(0.4, 0.4, 0.3, 0.03),
         T.RandomGrayscale(0.1),
         Downscale(),
         T.RandomApply([T.GaussianBlur(3, (0.1, 1.2))], p=0.3)]
    try:
        from torchvision.transforms import v2
        t.append(T.RandomApply([v2.JPEG((30, 90))], p=0.4))
    except Exception:
        pass
    t += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(t)


class Strips:
    def __init__(self, root, files, labels, train):
        self.root, self.files, self.labels, self.tf = root, list(files), list(labels), transforms(train)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(os.path.join(self.root, "images", self.files[i])).convert("RGB")
        return self.tf(img), self.labels[i]


def build(arch, pretrained):
    import torch.nn as nn
    from torchvision import models
    weights = "DEFAULT" if pretrained else None
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=weights)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    elif arch == "resnet18":
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=weights)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    else:
        raise SystemExit(f"unknown --arch {arch}")
    return m


def train_one(args, root, df, device, log=""):
    import torch
    from torch.utils.data import DataLoader
    y = df["label"].to_numpy()
    counts = np.bincount(y, minlength=2).astype(np.float32)
    class_w = torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    dl = DataLoader(Strips(root, df["file"], y, True), batch_size=args.batch, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=device.type == "cuda",
                    persistent_workers=args.workers > 0)
    model = build(args.arch, not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(1, len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for ep in range(args.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in dl:
            tb = time.time()
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(yb), n + len(yb)
            if args.gpu_duty < 1.0 and device.type == "cuda":  # rest between batches: cooler, lower power
                torch.cuda.synchronize()
                busy = time.time() - tb
                time.sleep(busy * (1 - args.gpu_duty) / args.gpu_duty)
        print(f"  {log}epoch {ep + 1}/{args.epochs}  loss {total / max(1, n):.3f}  {time.time() - t0:.0f} s",
              flush=True)
    return model


def predict(model, root, df, device, batch=128):
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(Strips(root, df["file"], df["label"], False), batch_size=batch, num_workers=0)
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in dl:
            out.append(torch.softmax(model(xb.to(device)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def balanced(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    per = [float((pred[y == k] == k).mean()) for k in (0, 1) if (y == k).any()]
    return sum(per) / len(per) if per else float("nan")


def feature_model_preds(df, feat_cols, test_mask):
    """The scikit-learn feature model (same as tools/train_gaze.py), on the same split, for the table."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        return None
    X = np.column_stack([df[feat_cols].to_numpy(np.float32), df["rule"].to_numpy(np.float32)])
    y = df["label"].to_numpy()
    tr = ~test_mask
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                       l2_regularization=1.0, class_weight="balanced", random_state=0)
    m.fit(X[tr], y[tr])
    return m.predict(X[test_mask])


def export(model, out_dir, info):
    import torch
    model = model.cpu().eval()
    x = torch.randn(1, 3, H, W)
    path = os.path.join(out_dir, "gaze_cnn.onnx")
    try:
        torch.onnx.export(model, x, path, input_names=["image"], output_names=["logits"], opset_version=17,
                          dynamo=False)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(model, x, path, input_names=["image"], output_names=["logits"], opset_version=17)
    # speed of one frame on a CPU, as in the app
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        xa = x.numpy()
        sess.run(None, {"image": xa})
        t = time.perf_counter()
        for _ in range(100):
            sess.run(None, {"image": xa})
        info["ms_per_frame"] = 1000 * (time.perf_counter() - t) / 100
        info["ms_measured_with"] = "onnxruntime, 1 CPU thread"
    except ImportError:
        torch.set_num_threads(1)
        with torch.no_grad():
            model(x)
            t = time.perf_counter()
            for _ in range(50):
                model(x)
        info["ms_per_frame"] = 1000 * (time.perf_counter() - t) / 50
        info["ms_measured_with"] = "PyTorch, 1 CPU thread (onnxruntime is usually a bit faster)"
    with open(os.path.join(out_dir, "gaze_cnn.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="folder with index.csv + images/ (auto-found on Kaggle)")
    ap.add_argument("--out", default=None, help="where to save gaze_cnn.onnx (default: /kaggle/working or models/)")
    ap.add_argument("--arch", default="mobilenet_v3_small",
                    help="mobilenet_v3_small (fast, default) | mobilenet_v3_large | resnet18 | efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=5, help="how many of the 5 test folds to run (1 = quick)")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--workers", type=int, default=2, help="CPU processes preparing pictures")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads when training on the CPU")
    ap.add_argument("--gpu-duty", type=float, default=1.0,
                    help="fraction of time the GPU works, e.g. 0.5 = rest as long as it works (cooler PC)")
    ap.add_argument("--no-pretrained", action="store_true", help="start from random weights (for tests)")
    args = ap.parse_args()

    import pandas as pd
    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    root = find_data(args.data)
    out_dir = args.out or ("/kaggle/working" if os.path.exists("/kaggle/working") else "models")
    os.makedirs(out_dir, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"data: {root}\ndevice: {device} ({gpu})  arch: {args.arch}  epochs: {args.epochs}  batch: {args.batch}")

    df = pd.read_csv(os.path.join(root, "index.csv"))
    feat_cols = list(df.columns[df.columns.get_loc("fold") + 1:])
    y = df["label"].to_numpy()
    print(f"{len(df)} eye strips: {int((y == 1).sum())} looking, {int((y == 0).sum())} away, "
          f"{df['person'].nunique()} people\n")

    # --- fair test: train on 4 folds of people, score on the 5th --------------------------------------
    cnn_pred = np.full(len(df), -1)
    feat_pred = np.full(len(df), -1)
    tested = np.zeros(len(df), bool)
    for k in range(min(args.folds, 5)):
        test = (df["fold"] == k).to_numpy()
        if test.sum() == 0 or len(set(y[~test])) < 2:
            continue
        print(f"fold {k + 1}/{min(args.folds, 5)}: training on {(~test).sum()}, testing on {test.sum()} "
              f"({df.loc[test, 'person'].nunique()} unseen people)")
        model = train_one(args, root, df[~test].reset_index(drop=True), device, log=f"fold {k + 1} ")
        p = predict(model, root, df[test].reset_index(drop=True), device)
        cnn_pred[test] = (p >= 0.5).astype(int)
        fp = feature_model_preds(df, feat_cols, test)
        if fp is not None:
            feat_pred[test] = fp
        tested |= test
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    info = {"arch": args.arch, "input_hw": [H, W], "threshold": 0.5, "examples": int(len(df)),
            "people": int(df["person"].nunique()), "epochs": args.epochs, "folds_tested": int(min(args.folds, 5))}
    if tested.any():
        rows = [("all", tested),
                ("glasses", tested & (df["glasses"] == "yes").to_numpy()),
                ("no glasses", tested & (df["glasses"] == "no").to_numpy()),
                ("Columbia", tested & (df["source"] == "columbia").to_numpy()),
                ("web photos", tested & (df["source"] == "web").to_numpy())]
        print(f"\nbalanced accuracy on unseen people (average of 'looking' right and 'away' right)\n"
              f"{'':<12}{'n':>7}{'old rule':>11}{'features':>11}{'CNN':>9}")
        for name, m in rows:
            if not m.any():
                continue
            fb = balanced(y[m], feat_pred[m]) if (feat_pred[m] >= 0).all() else float("nan")
            print(f"{name:<12}{int(m.sum()):>7}{balanced(y[m], df['rule'].to_numpy()[m]):>11.1%}"
                  f"{fb:>11.1%}{balanced(y[m], cnn_pred[m]):>9.1%}")
        info["rule_balanced_acc"] = balanced(y[tested], df["rule"].to_numpy()[tested])
        info["cnn_balanced_acc"] = balanced(y[tested], cnn_pred[tested])
        if (feat_pred[tested] >= 0).all():
            info["feature_model_balanced_acc"] = balanced(y[tested], feat_pred[tested])

    # --- final model on everyone, exported for the app -------------------------------------------------
    print("\ntraining the final model on everyone ...")
    model = train_one(args, root, df, device, log="final ")
    path = export(model, out_dir, info)
    print(f"\nsaved {path} and gaze_cnn.json in {out_dir}")
    print(f"one frame takes {info['ms_per_frame']:.1f} ms ({info['ms_measured_with']}); the app analyses "
          "10 frames a second, so anything under ~20 ms is fine")
    if "cnn_balanced_acc" not in info:
        print("NOTE: no test was run (--folds 0), so the app will refuse this model")
    elif info["cnn_balanced_acc"] <= info["rule_balanced_acc"]:
        print("NOTE: the CNN did not beat the old rule, so the app will refuse it and keep the rule")
    else:
        print("Copy both files into the coach's models/ folder; the app uses them from the next start.")


if __name__ == "__main__":
    main()
