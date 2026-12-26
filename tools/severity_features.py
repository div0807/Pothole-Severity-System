"""
Per-pothole features on the labelled road photos (severity_eval/{green,yellow,red}) with the model the app uses.

  python tools/severity_features.py [--weights best.pt]

For every image it keeps the largest detected pothole (the label describes the worst pothole in the image) and
records: confidence, mask area fraction, vertical position (a proxy for distance), box size, darkness and texture
contrast against a ring of road around it, and how many potholes the image has. Writes
results/severity_v2/features.csv, used by tools/severity_model.py.
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pothole_features(rgb, dets):
    """dets: app_logic detections (pothole classes only). One feature dict per pothole, computed with the SAME
    function the app uses (severity.pothole_features), plus the raw area fraction and box size."""
    import cv2
    from severity import pothole_features as feat
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    out = []
    for x in dets:
        msk = np.zeros((h, w), np.uint8)
        if x["polygon"] is not None:
            cv2.fillPoly(msk, [np.asarray(x["polygon"], np.int32).reshape(-1, 1, 2)], 1)
        else:
            x1, y1, x2, y2 = [int(v) for v in x["bbox"]]
            msk[max(0, y1):y2, max(0, x1):x2] = 1
        f = feat(gray, msk.astype(bool), x["bbox"], x["confidence"], x["area_ratio"])
        if f is None:
            continue
        x1, y1, x2, y2 = x["bbox"]
        out.append(dict(conf=f["conf"], area=x["area_ratio"], yc=f["yc"], ybot=y2 / h, bw=(x2 - x1) / w, bh=(y2 - y1) / h,
                        dark=f["dark"], tex=f["tex"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--conf", type=float, default=0.10, help="low, so that almost every labelled image has a pothole")
    a = ap.parse_args()
    from PIL import Image
    from ultralytics import YOLO
    import app_logic as L
    weights = a.weights or L.find_default_weights(str(ROOT))
    model = YOLO(weights)
    rows = []
    for lab in ("green", "yellow", "red"):
        for f in sorted(glob.glob(str(ROOT / "severity_eval" / lab / "*.jpg"))):
            im = Image.open(f).convert("RGB"); rgb = np.array(im); h, w = rgb.shape[:2]
            r = model.predict(rgb, conf=a.conf, imgsz=640, verbose=False)[0]
            dets = [d for d in L.detections_from_result(r, model.names, w, h) if d["severity"] != "n/a"]
            feats = pothole_features(rgb, dets)
            row = dict(image=os.path.basename(f), label=lab, n_any=len(feats),
                       n_potholes=sum(1 for q in feats if q["conf"] >= 0.45),
                       total_area=sum(q["area"] for q in feats if q["conf"] >= 0.45))
            if feats:
                row.update(max(feats, key=lambda q: q["area"]))
            rows.append(row)
    keys = ["image", "label", "n_any", "n_potholes", "total_area", "conf", "area", "yc", "ybot", "bw", "bh", "dark", "tex"]
    out = ROOT / "results/severity_v2"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "features.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("weights", weights, "| images", len(rows), "| with a pothole", sum(1 for r in rows if "area" in r))
    for lab in ("green", "yellow", "red"):
        rr = [r for r in rows if r["label"] == lab and "area" in r]
        med = lambda k: round(float(np.median([r[k] for r in rr])), 4)
        print(f"{lab:6s} n={len(rr):3d}  area {med('area')}  y-centre {med('yc')}  darkness {med('dark')}  "
              f"texture {med('tex')}  potholes {med('n_potholes')}  conf {med('conf')}")


if __name__ == "__main__":
    main()
