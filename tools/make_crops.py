"""Cut a small "both eyes" picture out of every labelled photo, for training the image model on Kaggle.

  python tools/make_crops.py --columbia "C:\\...\\Columbia Gaze Data Set" --glasses-ids 0003,0011,...
  python tools/make_crops.py --columbia "..." --web data/web_images      # + your labelled web photos

Runs MediaPipe on your CPU (about 5-15 minutes for Columbia). Output:
  data/crops/images/*.jpg    one eye strip per photo (both eyes, levelled), 144 x 448 px
  data/crops/index.csv       file, person, label, glasses, old rule's verdict, test fold, MediaPipe numbers
  data/crops/preview.jpg     a grid of examples: check the strips really show the eyes
  data/gaze_crops.zip        everything above in one file (tens of MB): upload this to Kaggle

Labels: Columbia 0V_0H = looking into the camera; 10 deg or more away, or any up/down = away; 5 deg sideways
is left out (too close to call). Web photos use your Y/N labels from label_images.py.
The fold (0-4) is fixed per person, so every script tests on the same unseen people.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from coach.config import Config  # noqa: E402
from coach.gaze import FEATURE_NAMES, STRIP_H, STRIP_W, eye_strip, from_result, make_landmarker, rule_looking  # noqa: E402

NAME = re.compile(r"(\d+)_\dm_(-?\d+)P_(-?\d+)V_(-?\d+)H", re.I)
HEAD = ["file", "source", "person", "glasses", "label", "rule", "fold"] + FEATURE_NAMES


def fold_of(person: str) -> int:
    return zlib.crc32(person.encode()) % 5


def columbia_items(folder, glasses_ids):
    for p in sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)):
        m = NAME.search(os.path.basename(p))
        if not m:
            continue
        subj, v, h = m.group(1).zfill(4), int(m.group(3)), int(m.group(4))
        if v == 0 and h == 0:
            label = 1
        elif v != 0 or abs(h) >= 10:
            label = 0
        else:
            continue
        g = "yes" if subj in glasses_ids else ("no" if glasses_ids else "unknown")
        yield p, "columbia", f"columbia-{subj}", g, label


def web_items(folder):
    lab = os.path.join(folder, "labels.csv")
    if not os.path.exists(lab):
        print(f"no {lab}: label the web photos first (tools/label_images.py)")
        return
    missing = 0
    with open(lab, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] not in ("0", "1"):
                continue
            p = os.path.join(folder, r["file"])
            if not os.path.exists(p):
                missing += 1
                continue
            yield p, "web", f"web-{os.path.splitext(r['file'])[0]}", r["glasses"], int(r["label"])
    if missing:
        print(f"note: {missing} labelled web photos were deleted (--clean), so they can't be cropped")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--columbia", help="the unzipped Columbia Gaze folder")
    ap.add_argument("--glasses-ids", default="", help="Columbia people who wear glasses, e.g. 0003,0011")
    ap.add_argument("--web", help="folder with web photos + labels.csv (default data/web_images if it exists)")
    ap.add_argument("--out", default="data/crops")
    args = ap.parse_args()
    columbia = os.path.abspath(args.columbia) if args.columbia else None
    web = os.path.abspath(args.web) if args.web else None
    os.chdir(ROOT)
    if web is None and os.path.exists("data/web_images/labels.csv"):
        web = os.path.abspath("data/web_images")
    if not columbia and not web:
        sys.exit("give --columbia and/or --web")
    glasses_ids = {g.strip().zfill(4) for g in args.glasses_ids.split(",") if g.strip()}

    items = []
    if columbia:
        items += list(columbia_items(columbia, glasses_ids))
    if web:
        items += list(web_items(web))
    print(f"{len(items)} labelled photos to crop")

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(os.path.join(args.out, "images"))
    cfg = Config()
    landmarker = make_landmarker(cfg.face_landmarker_path, video=False)
    import mediapipe as mp
    n_ok, n_noface, preview = 0, 0, {0: [], 1: []}
    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for k, (path, source, person, glasses, label) in enumerate(items):
            img = cv2.imread(path)
            if img is None:
                continue
            if img.shape[1] > 1280:  # Columbia photos are 5184 px wide: plenty at 1280
                s = 1280 / img.shape[1]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            got = from_result(res, img.shape[1], img.shape[0])
            if got is None:
                n_noface += 1
                continue
            bs, yaw, pitch, row = got
            pts = [(p.x, p.y) for p in res.face_landmarks[0]]
            strip = eye_strip(img, pts, STRIP_H * 2, STRIP_W * 2)  # 2x: training shrinks it, with variety
            name = f"{person}-{k:05d}.jpg"
            cv2.imwrite(os.path.join(args.out, "images", name), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
            w.writerow([name, source, person, glasses, label, int(rule_looking(bs, yaw, pitch, cfg)),
                        fold_of(person)] + [f"{x:.5f}" for x in row])
            n_ok += 1
            if len(preview[label]) < 12 and k % 7 == 0:
                preview[label].append(strip)
            if k % 200 == 0:
                print(f"{k}/{len(items)}")

    # preview: top rows "looking", bottom rows "away"
    tiles = []
    for lab in (1, 0):
        t = preview[lab] + [np.zeros((STRIP_H * 2, STRIP_W * 2, 3), np.uint8)] * (12 - len(preview[lab]))
        for i in range(0, 12, 4):
            tiles.append(np.hstack([cv2.resize(x, (STRIP_W, STRIP_H)) for x in t[i:i + 4]]))
    cv2.imwrite(os.path.join(args.out, "preview.jpg"), np.vstack(tiles))

    zip_base = os.path.join(os.path.dirname(args.out), "gaze_crops")
    shutil.make_archive(zip_base, "zip", args.out)
    mb = os.path.getsize(zip_base + ".zip") / 1e6
    print(f"\n{n_ok} eye strips ({n_noface} photos without a face found) -> {args.out}")
    print(f"check {args.out}/preview.jpg (top: looking, bottom: away), then upload {zip_base}.zip ({mb:.0f} MB) "
          "to Kaggle as a private dataset")


if __name__ == "__main__":
    main()
