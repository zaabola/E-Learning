"""Record labelled eye-contact examples from your webcam, for tools/train_gaze.py.

  python tools/record_gaze.py --person iyed --glasses yes
  python tools/record_gaze.py --person friend1 --glasses no

Keys in the window:
  L or Y start recording "LOOKING AT THE CAMERA"   (look into the lens; move your head a little, talk)
  A or N start recording "LOOKING AWAY"            (follow the hints on screen: notes, ceiling, sides ...)
  Space  pause (nothing is recorded)
  Q/Esc  save and quit

Only numbers are saved (MediaPipe scores and landmark positions), never images, in
data/gaze/<person>-<time>.csv. About 2-3 minutes of each label per person and per setting
(glasses on/off, day/evening light) is a good start. Record in short bursts of 10-20 s.
"""
import argparse
import csv
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from coach.config import Config  # noqa: E402
from coach.gaze import CSV_HEAD, from_result, make_landmarker, rule_looking  # noqa: E402

AWAY_HINTS = ["your notes (down at the desk)", "the ceiling", "far left", "far right",
              "a corner of your screen", "your keyboard", "out the window / across the room",
              "just past the camera (a bit left/up)", "just below the camera"]
LOOK_HINTS = ["into the lens", "into the lens, head turned a little", "into the lens, while talking",
              "into the lens, chin a bit up/down"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="a name or nickname for whoever is on camera")
    ap.add_argument("--glasses", required=True, choices=["yes", "no"])
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: from config.py)")
    ap.add_argument("--fps", type=float, default=10.0, help="frames saved per second")
    args = ap.parse_args()

    os.chdir(ROOT)
    cfg = Config()
    import mediapipe as mp
    landmarker = make_landmarker(cfg.face_landmarker_path, video=True)
    cap = cv2.VideoCapture(cfg.camera_index if args.camera is None else args.camera)
    if not cap.isOpened():
        sys.exit("cannot open the camera")

    os.makedirs("data/gaze", exist_ok=True)
    session = f"{args.person}-{time.strftime('%Y%m%d-%H%M%S')}"
    path = f"data/gaze/{session}.csv"
    f = open(path, "w", newline="", encoding="utf-8")
    out = csv.writer(f)
    out.writerow(CSV_HEAD)

    label, segment, counts = None, 0, {1: 0, 0: 0}
    rule_right = {1: 0, 0: 0}
    seg_start = time.time()
    start = time.time()
    last = 0.0
    win = "record eye contact - L look / A away / space pause / q quit"
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        now = time.time()
        h, w = frame.shape[:2]
        rule = None
        if now - last >= 1.0 / args.fps:
            last = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                              int((now - start) * 1000))
            got = from_result(res, w, h)
            if got is not None:
                bs, yaw, pitch, row = got
                rule = rule_looking(bs, yaw, pitch, cfg)
                if label is not None:
                    out.writerow(["webcam", args.person, args.glasses, session, segment, label,
                                  round(now - start, 3), int(rule)] + [f"{v:.5f}" for v in row])
                    counts[label] += 1
                    rule_right[label] += int(rule == label)

        view = cv2.flip(frame, 1)
        if label is None:
            title, colour, hint = "PAUSED  (L = looking, A = away)", (200, 200, 200), ""
        elif label == 1:
            title, colour = "RECORDING: LOOKING AT THE CAMERA", (80, 220, 80)
            hint = "look " + LOOK_HINTS[int((now - seg_start) / 5) % len(LOOK_HINTS)]
        else:
            title, colour = "RECORDING: LOOKING AWAY", (60, 200, 255)
            hint = "look at " + AWAY_HINTS[int((now - seg_start) / 4) % len(AWAY_HINTS)]
        cv2.rectangle(view, (0, 0), (w, 92), (0, 0, 0), -1)
        cv2.putText(view, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        cv2.putText(view, hint, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        def pct(k):
            return f"{100 * rule_right[k] / counts[k]:.0f}%" if counts[k] else "-"
        cv2.putText(view, f"saved  looking {counts[1]}  away {counts[0]}   old rule right: "
                          f"looking {pct(1)}  away {pct(0)}", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (180, 180, 180), 1)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        new = {ord("l"): 1, ord("y"): 1, ord("a"): 0, ord("n"): 0, ord(" "): None}.get(key | 0x20 if 65 <= key <= 90 else key, "same")
        if new != "same" and new != label:
            label = new
            segment += 1
            seg_start = now
    cap.release()
    cv2.destroyAllWindows()
    f.close()
    print(f"saved {counts[1]} looking + {counts[0]} away frames to {path}")
    if counts[1] + counts[0] == 0:
        os.remove(path)


if __name__ == "__main__":
    main()
