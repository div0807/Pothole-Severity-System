"""
Heuristic visual-risk estimate for one pothole, NOT a certified road-safety assessment.

Road-level photos (default view)
  An ordinal model (models/severity_rf.json, plain JSON, no pickle) predicts green / yellow / red from four features
  of the pothole: log mask-area fraction, vertical position in the frame, darkness and texture against a ring of
  road around it. It is two random forests, P(at least yellow) and P(red), each non-increasing in vertical position (closer = smaller) and non-decreasing in
  area, so a larger pothole (all else equal) never gets a lower risk. Trained on 133 road photos labelled by two
  people (severity_eval/); repeated 5-fold cross-validation: macro-F1 0.72 +/- 0.09, accuracy 0.74, predicted mix 41/39/20 % (labels 41/37/23 %)
  (area thresholds alone: 0.50; the Milestone-1 rule 8 % / 25 %: 0.28). Detection confidence is not used.
  Retrain with:  python tools/severity_features.py  then  python tools/severity_model.py
  If the model file is missing or the features cannot be computed, the area thresholds below are used.

Close-up photos (camera close to the road, pointing down, < about 1.5 m, e.g. PothRGBD)
  Area thresholds tuned on the PothRGBD training split against ASTM D6433 severity measured from sensor depth:
  macro-F1 0.60 on the PothRGBD test split.

When a depth map is available, rgbd.py measures depth and diameter and the ASTM severity is used instead.
The area fraction depends on camera distance, so a rule tuned for one view does not transfer to another, and the
thresholds depend on the segmentation model's masks: refit them (tools/severity_model.py) after retraining.
"""
import json
from pathlib import Path

import numpy as np

MIN_CONFIDENCE = 0.25
# Default detection threshold, chosen on the clean validation split (best pothole F1 for every model: 0.45-0.50).
DEFAULT_DETECTION_CONF = 0.45
# Manhole / Unmarked Bump have very few training examples; below this confidence they were always false alarms.
RARE_CLASS_MIN_CONF = 0.70

VIEW_THRESHOLDS = {            # (yellow from, red from) as fractions of the image
    "road": (0.0070, 0.0436),     # area-only fallback, fitted on the fine-tuned model's masks (CV macro-F1 0.50)
    "closeup": (0.1103, 0.2157),
}
YELLOW_AT, RED_AT = VIEW_THRESHOLDS["road"]
MODEL_PATH = Path(__file__).resolve().parent / "models" / "severity_rf.json"
_MODEL = None

MESSAGES = {
    "red": ("High estimated risk", "Large or prominent pothole. Slow down and assess the road safely."),
    "yellow": ("Moderate estimated risk", "Noticeable pothole. Approach cautiously."),
    "green": ("Lower estimated risk", "Minor-looking pothole in this image; this does not guarantee safety."),
}


def level_color(area_ratio, view="road"):
    """'green' | 'yellow' | 'red' from the area fraction alone."""
    y, r = VIEW_THRESHOLDS.get(view, VIEW_THRESHOLDS["road"])
    return "red" if area_ratio >= r else "yellow" if area_ratio >= y else "green"


def classify_severity(box_area_ratio, confidence, view="road"):
    """Area-only rule (used for video, close-ups and as a fallback)."""
    if confidence < MIN_CONFIDENCE:
        return {"level": "Uncertain detection", "color": "gray", "message": "Detection confidence is low; review the image."}
    color = level_color(box_area_ratio, view)
    level, message = MESSAGES[color]
    return {"level": level, "color": color, "message": message}


# ----------------------------------------------------------------------------- feature-based model (road view)
def pothole_features(gray, mask, bbox, confidence, area_ratio):
    """Features of one pothole. gray: HxW float image; mask: HxW bool; bbox: x1, y1, x2, y2 in pixels.
    Returns a dict, or None if the mask or the surrounding ring is too small."""
    import cv2
    h, w = gray.shape
    m8 = mask.astype(np.uint8)
    ring = cv2.dilate(m8, np.ones((31, 31), np.uint8)).astype(bool) & ~mask
    if mask.sum() < 10 or ring.sum() < 10 or area_ratio <= 0:
        return None
    x1, y1, x2, y2 = bbox
    return {"log_area": float(np.log(area_ratio)), "yc": (y1 + y2) / 2.0 / h,
            "dark": float((gray[ring].mean() - gray[mask].mean()) / 255.0),
            "tex": float(gray[mask].std() / (gray[ring].std() + 1e-6)), "conf": float(confidence)}


def _load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = json.loads(MODEL_PATH.read_text()) if MODEL_PATH.exists() else False
    return _MODEL


def predict_proba(features):
    """Class probabilities from the random forest, or None if no model is available."""
    model = _load_model()
    if not model or features is None:
        return None
    x = [features[k] for k in model["features"]]

    def forest_p1(trees):                 # mean probability of the positive class over the trees
        s = 0.0
        for t in trees:
            node = 0
            while t["left"][node] != -1:
                node = t["left"][node] if x[t["feature"][node]] <= t["threshold"][node] else t["right"][node]
            s += t["p1"][node]
        return s / len(trees)

    p_y, p_r = forest_p1(model["ge_yellow"]), forest_p1(model["red"])
    return {"green": 1.0 - p_y, "yellow": max(0.0, p_y - p_r), "red": p_r, "_ge_yellow": p_y}


def _decide(probs):
    """Ordinal decision with the thresholds stored in the model file (red needs P(red) >= 0.65 by default)."""
    d = (_load_model() or {}).get("decision", {"ge_yellow": 0.5, "red": 0.5})
    if probs["red"] >= d["red"]:
        return "red"
    return "yellow" if probs["_ge_yellow"] >= d["ge_yellow"] else "green"


def classify_with_features(features, confidence, area_ratio, view="road"):
    """Road view: random-forest severity from the features; other views or missing model: area rule."""
    if confidence < MIN_CONFIDENCE:
        return classify_severity(area_ratio, confidence, view)
    probs = predict_proba(features) if view == "road" else None
    if probs is None:
        return classify_severity(area_ratio, confidence, view)
    color = _decide(probs)
    level, message = MESSAGES[color]
    return {"level": level, "color": color, "message": message,
            "probs": {k: round(v, 3) for k, v in probs.items() if not k.startswith("_")}}
