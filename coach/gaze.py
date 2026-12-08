"""Eye contact: "looking at the camera" or "looking away", from MediaPipe Face Landmarker output.

Two ways to decide, same inputs:
  rule_looking()  the original hand-set rule (eye blendshapes + head angles vs thresholds in config.py)
  GazeModel       a tiny classifier trained on your own labelled clips (tools/record_gaze.py, tools/train_gaze.py).
                  Used by the app when models/gaze_clf.joblib exists; otherwise the rule is used.

Glasses confuse the eye blendshapes (glare, frame edges), so the classifier also gets the iris position
inside each eye, measured from MediaPipe's iris landmarks, and learns what "looking at you" looks like
for your face, your glasses and your camera.
"""
import math
import os

import numpy as np

# MediaPipe 478-point mesh: eye corners, lids and iris centres (subject's right eye = image left)
EYES = {
    #        inner, outer, upper, lower, iris centre
    "r": (133, 33, 159, 145, 468),
    "l": (362, 263, 386, 374, 473),
}

EYE_BLENDSHAPES = [
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
]

FEATURE_NAMES = (
    EYE_BLENDSHAPES
    + ["yaw", "pitch", "abs_yaw", "abs_pitch"]
    + [f"{e}_{k}" for e in EYES for k in ("iris_h", "iris_v", "open")]
    + ["iris_h_mean", "iris_v_mean", "iris_h_diff"]
)


def head_angles(matrix) -> tuple[float, float]:
    """Yaw (left/right) and pitch (up/down) in degrees from MediaPipe's 4x4 face transform."""
    r = np.asarray(matrix)[:3, :3]
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))
    return yaw, pitch


def gaze_from_blendshapes(bs: dict) -> dict:
    """Average left/right eye gaze blendshapes into 4 directions (0..1)."""
    def avg(a, b):
        return (bs.get(a, 0.0) + bs.get(b, 0.0)) / 2
    return {
        "down": avg("eyeLookDownLeft", "eyeLookDownRight"),
        "up": avg("eyeLookUpLeft", "eyeLookUpRight"),
        # looking to one side = one eye "out", the other "in"
        "side": max(avg("eyeLookOutLeft", "eyeLookInRight"), avg("eyeLookInLeft", "eyeLookOutRight")),
    }


def rule_looking(bs: dict, yaw: float, pitch: float, cfg) -> float:
    """The original rule: 1.0 = looking at the camera, 0.0 = away."""
    head_away = abs(yaw) > cfg.look_away_yaw_deg or abs(pitch) > cfg.look_away_pitch_deg
    eyes_away = max(gaze_from_blendshapes(bs).values()) > cfg.look_away_blendshape
    return 0.0 if (head_away or eyes_away) else 1.0


def _iris(points, aspect: float, inner, outer, upper, lower, centre):
    """Iris position inside one eye, in eye widths.
    h: 0 at the inner corner, 1 at the outer corner. v: offset across the eye line (+ = down).
    open: lid gap / eye width. aspect = image width / height, so x and y are in the same unit."""
    def p(i):
        return np.array([points[i][0] * aspect, points[i][1]])
    a, b = p(inner), p(outer)
    axis = b - a
    n2 = float(axis @ axis) or 1e-6
    rel = p(centre) - a
    h = float(rel @ axis) / n2
    normal = np.array([-axis[1], axis[0]])
    if normal[1] < 0:  # same direction (down) for both eyes
        normal = -normal
    v = float(rel @ normal) / n2
    opening = float(np.linalg.norm(p(lower) - p(upper))) / math.sqrt(n2)
    return h, v, opening


def features(bs: dict, yaw: float, pitch: float, points, aspect: float) -> np.ndarray:
    """One row of numbers for the classifier. points: 478 (x, y) normalised landmarks."""
    row = [bs.get(k, 0.0) for k in EYE_BLENDSHAPES]
    row += [yaw, pitch, abs(yaw), abs(pitch)]
    eyes = []
    for idx in EYES.values():
        if len(points) > max(idx):
            eyes.append(_iris(points, aspect, *idx))
        else:  # landmarker without iris points: neutral values
            eyes.append((0.5, 0.0, 0.3))
    for e in eyes:
        row += list(e)
    (hr, vr, _), (hl, vl, _) = eyes
    row += [(hr + hl) / 2, (vr + vl) / 2, hr - hl]
    return np.asarray(row, dtype=np.float32)


def from_result(res, width: int, height: int):
    """(blendshapes, yaw, pitch, feature row) from a FaceLandmarker result, or None if no face."""
    if not res.face_landmarks:
        return None
    bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
    yaw, pitch = head_angles(res.facial_transformation_matrixes[0])
    pts = [(p.x, p.y) for p in res.face_landmarks[0]]
    return bs, yaw, pitch, features(bs, yaw, pitch, pts, width / height)


def make_landmarker(model_path: str, video: bool):
    """MediaPipe Face Landmarker with blendshapes + head transform (what the app uses)."""
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opts)


CSV_HEAD = ["source", "person", "glasses", "session", "segment", "label", "t", "rule"] + FEATURE_NAMES


class GazeModel:
    """Trained classifier saved by tools/train_gaze.py (scikit-learn, CPU).
    It also gets the old rule's verdict as one input, so it only has to learn where the rule goes wrong."""

    def __init__(self, path: str):
        import joblib  # comes with scikit-learn
        saved = joblib.load(path)
        if list(saved["features"]) != FEATURE_NAMES or not saved.get("uses_rule"):
            raise RuntimeError(f"{path} was trained on different features; run tools/train_gaze.py again")
        self.info = saved.get("info", {})
        rb, mb = self.info.get("rule_balanced_acc"), self.info.get("model_balanced_acc")
        if rb is not None and mb is not None and mb <= rb:
            raise RuntimeError(f"{path} did not beat the old rule in testing ({mb:.0%} vs {rb:.0%})")
        self.clf = saved["model"]
        self.threshold = float(saved.get("threshold", 0.5))

    @classmethod
    def from_estimator(cls, clf, threshold: float = 0.5):
        g = cls.__new__(cls)
        g.clf, g.threshold, g.info = clf, threshold, {}
        return g

    def prob_looking(self, row: np.ndarray, rule: float) -> float:
        """Works with any scikit-learn style classifier: predict_proba if it has one, else decision_function."""
        x = np.append(row, np.float32(rule)).reshape(1, -1)
        if hasattr(self.clf, "predict_proba"):
            return float(self.clf.predict_proba(x)[0, 1])
        return float(1 / (1 + np.exp(-float(np.ravel(self.clf.decision_function(x))[0]))))

    def looking(self, row: np.ndarray, rule: float) -> float:
        return 1.0 if self.prob_looking(row, rule) >= self.threshold else 0.0


# --- image model (CNN) -------------------------------------------------------------------------------
# The CNN looks at a small picture of both eyes, rotated so the eyes are level. The same function cuts
# that picture for training (tools/make_crops.py) and live in the app, so they always match.
STRIP_H, STRIP_W = 72, 224


def eye_strip(img: np.ndarray, points, h: int = STRIP_H, w: int = STRIP_W) -> np.ndarray:
    """Both eyes, level, h x w pixels. img: full frame (any channel order, kept as is).
    points: 478 normalised (x, y) landmarks from MediaPipe."""
    import cv2
    ih, iw = img.shape[:2]

    def px(i):
        return np.array([points[i][0] * iw, points[i][1] * ih])
    r_in, r_out = px(EYES["r"][0]), px(EYES["r"][1])
    l_in, l_out = px(EYES["l"][0]), px(EYES["l"][1])
    r_c, l_c = (r_in + r_out) / 2, (l_in + l_out) / 2
    centre = (r_c + l_c) / 2
    d = l_c - r_c
    angle = math.degrees(math.atan2(d[1], d[0]))           # head roll
    span = float(np.linalg.norm(l_out - r_out)) or 1.0      # outer corner to outer corner
    scale = w / (span * 1.5)                                 # 25 % margin on each side
    m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, scale)
    m[0, 2] += w / 2 - centre[0]
    m[1, 2] += h / 2 - centre[1]
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


class GazeCNN:
    """Fine-tuned image model exported to ONNX by tools/train_gaze_cnn.py; runs on the CPU with onnxruntime."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, path: str):
        import json
        import onnxruntime as ort
        info_path = os.path.splitext(path)[0] + ".json"
        self.info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {}
        rb, mb = self.info.get("rule_balanced_acc"), self.info.get("cnn_balanced_acc")
        if rb is None or mb is None:
            raise RuntimeError(f"{info_path} is missing: copy it next to the .onnx file")
        if mb <= rb:
            raise RuntimeError(f"{path} did not beat the old rule in testing ({mb:.0%} vs {rb:.0%})")
        self.h, self.w = self.info.get("input_hw", [STRIP_H, STRIP_W])
        self.threshold = float(self.info.get("threshold", 0.5))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1   # one frame at a time: more threads only add overhead
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def prob_looking(self, rgb_strip: np.ndarray) -> float:
        x = (rgb_strip.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        logits = self.sess.run(None, {self.inp: x})[0][0]
        e = np.exp(logits - logits.max())
        return float(e[1] / e.sum())

    def looking(self, rgb: np.ndarray, points) -> float:
        strip = eye_strip(rgb, points, self.h, self.w)
        return 1.0 if self.prob_looking(strip) >= self.threshold else 0.0
