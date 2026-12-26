"""Inference service used by the API. Heavy libraries are imported lazily so the API (and its tests) start without them."""
import argparse
import io
import os
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from severity import DEFAULT_DETECTION_CONF, RARE_CLASS_MIN_CONF, classify_severity
except Exception:
    DEFAULT_DETECTION_CONF, RARE_CLASS_MIN_CONF, classify_severity = 0.45, 0.70, None

WEIGHTS = os.environ.get("POTHOLE_WEIGHTS", "runs/seg/ft-pothrgbd-s0/weights/best.pt")   # fine-tuned on v14 + PothRGBD
_model = None


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        if not Path(WEIGHTS).exists():
            raise FileNotFoundError(f"Model weights not found: {WEIGHTS} (set POTHOLE_WEIGHTS)")
        _model = YOLO(WEIGHTS)
    return _model


def model_loaded() -> bool:
    return _model is not None


def analyze_image(data: bytes, conf: float = DEFAULT_DETECTION_CONF, imgsz: int = 640, view: str = "road") -> Dict:
    """Run the model on one image (bytes). Returns {'width','height','detections':[...]}."""
    import numpy as np
    from PIL import Image
    from video_track import poly_area, project_area_rule, severity_from_measurements

    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    model = get_model()
    r = model.predict(np.array(img), conf=conf, imgsz=imgsz, verbose=False)[0]
    names = model.names
    pothole_ids = {i for i, n in names.items() if "pothole" in str(n).lower()} or set(names.keys())
    area_rule = project_area_rule()
    dets: List[Dict] = []
    for i, b in enumerate(r.boxes):
        c = int(b.cls[0]); confidence = float(b.conf[0])
        if c not in pothole_ids and confidence < RARE_CLASS_MIN_CONF:
            continue                       # rare classes are unreliable at low confidence
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().tolist()]
        poly = r.masks.xy[i] if r.masks is not None and len(r.masks.xy[i]) >= 3 else None
        area = (poly_area(poly) if poly is not None else max(0.0, (x2 - x1) * (y2 - y1))) / (w * h)
        rule = (lambda ratio, cf: classify_severity(ratio, cf, view)["color"]) if classify_severity else area_rule
        sev = severity_from_measurements(area, None, confidence, area_rule=rule) if c in pothole_ids else "n/a"
        dets.append({"class_name": str(names[c]), "confidence": confidence, "bbox": [x1, y1, x2, y2],
                     "area_ratio": float(area), "severity": sev, "rho": None})
    return {"width": w, "height": h, "detections": dets}


def process_video(path: str, run_id: int, db_path: str, depth: bool = False, conf: float = 0.25,
                  min_hits: int = 3, out_dir: str = "results/video") -> Dict:
    """Run tracking + persistence on a video and store the confirmed potholes under `run_id`."""
    import video_track
    args = argparse.Namespace(
        weights=WEIGHTS, source=path, out=out_dir, conf=conf, imgsz=640, device=None, tracker="botsort.yaml",
        min_hits=min_hits, min_persistence=0.4, top_k=5, depth=depth, depth_every=5, horizon=None,
        rho_yellow=None, rho_red=None, area_stat="max", roi=None, max_area=0.45, strong_conf=1.1, gps_csv=None, db=db_path, run_name=None, max_frames=0, run_id=run_id)
    return video_track.process(args)
