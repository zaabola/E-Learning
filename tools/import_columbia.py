"""Turn the Columbia Gaze Data Set into training rows (optional extra data, 56 people, 21 in glasses).

Get it (free, non-commercial use only) from https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/
unzip it anywhere, then:

  python tools/import_columbia.py path/to/columbia_gaze_data_set --contact-sheet   # 1. see who wears glasses
  python tools/import_columbia.py path/to/columbia_gaze_data_set --glasses-ids 0003,0011,0020   # 2. import

File names say where each person looked, e.g. 0001_2m_-15P_10V_-5H.jpg = head turned -15 deg,
eyes 10 deg up and 5 deg sideways from the camera. 0V_0H = looking straight into the camera ("looking").
10 deg or more away, or any up/down = "away". The 5 deg sideways shots are left out: too close to call.
Each photo is also added as two shrunk, JPEG-compressed copies so it looks more like a laptop webcam.
Writes data/gaze/columbia.csv. Takes about 10-20 minutes on CPU (5,880 big photos x 3); no GPU.
"""
import argparse
import csv
import glob
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from coach.config import Config  # noqa: E402
from coach.gaze import CSV_HEAD, from_result, make_landmarker, rule_looking  # noqa: E402

NAME = re.compile(r"(\d+)_\dm_(-?\d+)P_(-?\d+)V_(-?\d+)H", re.I)


def webcam_like(img, width: int, quality: int, rng):
    """Shrink + JPEG-compress (+ a little noise) so studio photos look more like a laptop webcam."""
    s = width / img.shape[1]
    out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if quality < 100:
        noise = rng.normal(0, 3, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


# (width, JPEG quality): one clean version + two webcam-like ones per photo
VERSIONS = [(1280, 100), (640, 60), (480, 45)]


def detect(landmarker, img):
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))


def contact_sheet(landmarker, paths, out_path):
    """One face per person, numbered, so you can see who wears glasses."""
    faces = {}
    for p in paths:
        m = NAME.search(os.path.basename(p))
        if not m or m.group(1).zfill(4) in faces or m.groups()[1:] != ("0", "0", "0"):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        img = webcam_like(img, 1280, 100, None)
        res = detect(landmarker, img)
        if res.face_landmarks:
            h, w = img.shape[:2]
            xs = [q.x * w for q in res.face_landmarks[0]]
            ys = [q.y * h for q in res.face_landmarks[0]]
            pad = 0.15 * (max(xs) - min(xs))
            img = img[int(max(0, min(ys) - pad)):int(max(ys) + pad), int(max(0, min(xs) - pad)):int(max(xs) + pad)]
        tile = cv2.resize(img, (180, 200))
        cv2.rectangle(tile, (0, 0), (70, 26), (0, 0, 0), -1)
        cv2.putText(tile, m.group(1).zfill(4), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        faces[m.group(1).zfill(4)] = tile
    tiles = [faces[k] for k in sorted(faces)]
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(out_path, np.vstack(rows))
    print(f"wrote {out_path}: {len(faces)} people. Open it, note the numbers of those wearing glasses, then run\n"
          f"  python tools/import_columbia.py <folder> --glasses-ids 0003,0011,...")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--glasses-ids", default="", help="comma-separated subject numbers who wear glasses")
    ap.add_argument("--contact-sheet", action="store_true",
                    help="only make data/gaze/columbia_people.jpg (one face per person) to find who wears glasses")
    ap.add_argument("--keep-5deg", action="store_true", help="count 5 deg sideways as 'away' instead of dropping")
    ap.add_argument("--clean-only", action="store_true", help="no webcam-like copies (3x faster, less robust)")
    ap.add_argument("--out", default="data/gaze/columbia.csv")
    args = ap.parse_args()
    folder = os.path.abspath(args.folder)
    os.chdir(ROOT)
    glasses_ids = {g.strip().zfill(4) for g in args.glasses_ids.split(",") if g.strip()}

    cfg = Config()
    landmarker = make_landmarker(cfg.face_landmarker_path, video=False)
    paths = sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True))
    if not paths:
        sys.exit(f"no .jpg files under {folder}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.contact_sheet:
        contact_sheet(landmarker, paths, os.path.join(os.path.dirname(args.out), "columbia_people.jpg"))
        return
    if not glasses_ids:
        print("note: no --glasses-ids given, so the report can't split glasses / no glasses for Columbia. "
              "Run with --contact-sheet first to see who wears glasses.")
    versions = VERSIONS[:1] if args.clean_only else VERSIONS
    rng = np.random.default_rng(0)
    n = {1: 0, 0: 0, "noface": 0, "skipped": 0}
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEAD)
        for k, p in enumerate(paths):
            m = NAME.search(os.path.basename(p))
            if not m:
                continue
            subj, v, h = m.group(1).zfill(4), int(m.group(3)), int(m.group(4))
            if v == 0 and h == 0:
                label = 1
            elif v != 0 or abs(h) >= 10 or args.keep_5deg:
                label = 0
            else:
                n["skipped"] += 1
                continue
            img = cv2.imread(p)
            if img is None:
                continue
            g = "yes" if subj in glasses_ids else ("no" if glasses_ids else "unknown")
            for vi, (width, quality) in enumerate(versions):
                small = webcam_like(img, width, quality, rng)
                got = from_result(detect(landmarker, small), small.shape[1], small.shape[0])
                if got is None:
                    n["noface"] += 1
                    continue
                bs, yaw, pitch, row = got
                # all versions of one person share a group, so testing is always on unseen people
                w.writerow(["columbia", f"columbia-{subj}", g, f"columbia-{subj}", vi, label, 0,
                            int(rule_looking(bs, yaw, pitch, cfg))] + [f"{x:.5f}" for x in row])
                n[label] += 1
            if k % 200 == 0:
                print(f"{k}/{len(paths)}")
    print(f"wrote {n[1]} looking + {n[0]} away rows to {args.out} "
          f"({n['noface']} without a face found, {n['skipped']} 5-degree shots left out)")
    print("Note: Columbia has many more 'away' than 'looking' photos; train_gaze.py balances that.")


if __name__ == "__main__":
    main()
