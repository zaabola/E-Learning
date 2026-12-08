"""Label photos by hand: is this person looking at the camera, or away? Feeds tools/train_gaze.py.

  python tools/label_images.py                    # photos in data/web_images (from fetch_web_images.py)
  python tools/label_images.py --folder my_photos --glasses no
  python tools/label_images.py --clean            # after labelling: delete the photos, keep only the numbers

One photo at a time; each key press labels it and jumps straight to the next one:
  Y  looking at you (the camera)  N  looking away
  S or Space  skip (unsure, cartoon, MediaPipe boxed the wrong face, eyes hidden)
  B, Z or Backspace  undo the last label and go back to it
  G  this photo's glasses: flip yes/no (default from --glasses)
  Q / Esc  save and quit. It also autosaves every 25 photos, and the next run carries on where you stopped.
The next photos are prepared in the background, so there is no wait between them.

The right side shows the two eyes enlarged so you can judge where they point. The green box is the face
MediaPipe measured: if it boxed someone else, press S. Photos without a face found are skipped automatically.
Labels go to <folder>/labels.csv; the numbers for training go to data/gaze/web.csv.
"""
import argparse
import csv
import glob
import os
import sys
import threading

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from coach.config import Config  # noqa: E402
from coach.gaze import CSV_HEAD, EYES, from_result, make_landmarker, rule_looking  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def analyse(landmarker, path):
    """(feature row, rule, face points, image) or None if no face / unreadable."""
    import mediapipe as mp
    img = cv2.imread(path)
    if img is None:
        return None
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    got = from_result(res, img.shape[1], img.shape[0])
    if got is None:
        return None
    bs, yaw, pitch, row = got
    pts = [(p.x, p.y) for p in res.face_landmarks[0]]
    return row, rule_looking(bs, yaw, pitch, Config()), pts, img


def show(img, pts, name, glasses, done, total):
    h, w = img.shape[:2]
    view = img.copy()
    xs = [int(x * w) for x, _ in pts]
    ys = [int(y * h) for _, y in pts]
    cv2.rectangle(view, (min(xs), min(ys)), (max(xs), max(ys)), (80, 220, 80), 2)
    # enlarged eye strip
    ids = [i for e in EYES.values() for i in e]
    ex = [xs[i] for i in ids]
    ey = [ys[i] for i in ids]
    pad = max(8, (max(ex) - min(ex)) // 4)
    x0, x1 = max(0, min(ex) - pad), min(w, max(ex) + pad)
    y0, y1 = max(0, min(ey) - pad), min(h, max(ey) + pad)
    eyes = img[y0:y1, x0:x1]
    if eyes.size:
        s = 420 / max(1, eyes.shape[1])
        eyes = cv2.resize(eyes, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    else:
        eyes = np.zeros((100, 420, 3), np.uint8)
    # fit the photo into 640 px height
    s = min(1.0, 640 / h, 800 / w)
    view = cv2.resize(view, None, fx=s, fy=s)
    right = np.zeros((max(view.shape[0], eyes.shape[0] + 160), 440, 3), np.uint8)
    right[10:10 + eyes.shape[0], 10:10 + eyes.shape[1]] = eyes[:, :420]
    y = eyes.shape[0] + 40
    for line, col in [(f"{done}/{total}  {name[:34]}", (200, 200, 200)),
                      (f"glasses: {'yes' if glasses else 'no'}  (G to flip)", (255, 255, 255)),
                      ("Y = looking at you   N = away", (80, 220, 80)),
                      ("S = skip   B = undo   Q = save+quit", (200, 200, 200))]:
        cv2.putText(right, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
        y += 28
    canvas = np.zeros((max(view.shape[0], right.shape[0]), view.shape[1] + 440, 3), np.uint8)
    canvas[:view.shape[0], :view.shape[1]] = view
    canvas[:right.shape[0], view.shape[1]:] = right
    cv2.imshow("label eye contact", canvas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="data/web_images")
    ap.add_argument("--glasses", choices=["yes", "no"], default="yes", help="default for each photo")
    ap.add_argument("--out", default="data/gaze/web.csv")
    ap.add_argument("--clean", action="store_true", help="delete photos that are already labelled, then quit")
    args = ap.parse_args()
    os.chdir(ROOT)

    lab_path = os.path.join(args.folder, "labels.csv")
    labels = {}  # file -> (label "1"/"0"/"skip"/"noface", glasses "yes"/"no")
    if os.path.exists(lab_path):
        with open(lab_path, encoding="utf-8") as f:
            labels = {r["file"]: (r["label"], r["glasses"]) for r in csv.DictReader(f)}

    # rows already in web.csv for photos that may have been deleted with --clean
    rows = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for r in csv.reader(f):
                if r and r[0] == "web":
                    rows[r[1]] = r

    if args.clean:
        n = 0
        for name in labels:
            p = os.path.join(args.folder, name)
            if os.path.exists(p) and (labels[name][0] in ("skip", "noface") or name in rows):
                os.remove(p)
                n += 1
        print(f"deleted {n} labelled photos; labels, credits (manifest.csv) and training numbers are kept")
        return

    cfg = Config()
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.folder, "*"))
                   if p.lower().endswith(IMG_EXT))
    todo = [f for f in files if f not in labels]
    print(f"{len(files)} photos, {len(todo)} to label")

    def save():
        with open(lab_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "glasses"])
            for k, (lab, g) in labels.items():
                w.writerow([k, lab, g])
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEAD)
            for k, r in rows.items():
                if labels.get(k, ("",))[0] in ("0", "1"):
                    w.writerow(r)

    # preloading: a helper thread runs MediaPipe on the next photos while you look at this one
    AHEAD, BEHIND = 12, 30
    cache, cond, state = {}, threading.Condition(), {"pos": 0, "stop": False}

    def preload():
        lm = make_landmarker(cfg.face_landmarker_path, video=False)
        while True:
            with cond:
                if state["stop"]:
                    break
                lo = state["pos"]
                nxt = next((j for j in range(lo, min(len(todo), lo + AHEAD)) if todo[j] not in cache), None)
                if nxt is None:
                    cond.wait(0.2)
                    continue
            try:
                got = analyse(lm, os.path.join(args.folder, todo[nxt]))
            except Exception:  # unreadable / odd file: treat like "no face"
                got = None
            with cond:
                cache[todo[nxt]] = got
                cond.notify_all()
        lm.close()

    def get(j):
        with cond:
            state["pos"] = j
            cond.notify_all()
            while todo[j] not in cache:
                cond.wait()
            for k in [k for k in cache if index[k] < j - BEHIND]:  # free memory behind you
                del cache[k]
            return cache[todo[j]]

    index = {f: j for j, f in enumerate(todo)}
    helper = threading.Thread(target=preload, daemon=True)
    helper.start()
    keys_yes, keys_no = (ord("y"), ord("l")), (ord("n"), ord("a"))
    keys_skip, keys_undo = (ord("s"), ord(" ")), (ord("b"), ord("z"), 8)
    history, i, gflip, since_save = [], 0, {}, 0
    while i < len(todo):
        name = todo[i]
        got = get(i)
        if got is None:
            labels[name] = ("noface", args.glasses)
            history.append(name)
            i += 1
            continue
        row, rule, pts, img = got
        glasses = gflip.get(name, args.glasses == "yes")
        show(img, pts, name, glasses, i, len(todo))
        key = cv2.waitKey(0) & 0xFF
        if 65 <= key <= 90:
            key += 32  # caps lock on
        if key in (27, ord("q")):
            break
        if key == ord("g"):
            gflip[name] = not glasses
            continue
        if key in keys_undo:
            while history:  # undo back to the last photo you actually saw
                prev = history.pop()
                lab = labels.pop(prev, None)
                rows.pop(prev, None)
                i = index[prev]
                if lab and lab[0] != "noface":
                    break
            continue
        if key in keys_yes + keys_no + keys_skip:
            g = "yes" if glasses else "no"
            if key in keys_skip:
                labels[name] = ("skip", g)
            else:
                lab = 1 if key in keys_yes else 0
                labels[name] = (str(lab), g)
                rows[name] = ["web", name, g, "web", len(rows), lab, 0, int(rule)] + [f"{v:.5f}" for v in row]
            history.append(name)
            i += 1
            since_save += 1
            if since_save >= 25:  # autosave
                save()
                since_save = 0
    with cond:
        state["stop"] = True
        cond.notify_all()
    save()
    cv2.destroyAllWindows()
    n1 = sum(1 for v in labels.values() if v[0] == "1")
    n0 = sum(1 for v in labels.values() if v[0] == "0")
    print(f"saved: {n1} looking, {n0} away -> {args.out}. Next: python tools/train_gaze.py")


if __name__ == "__main__":
    main()
