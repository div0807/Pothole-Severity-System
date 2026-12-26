"""
Depth-cue severity check (builds on severity_check.py, uses the same labelled folders).

For every image you labelled in severity_eval/{green,yellow,red}:
  1. YOLO finds the largest pothole box (same as the app).
  2. Depth Anything V2 Small predicts a RELATIVE depth map for the image.
  3. A plane is fitted to the road around the pothole box (the box itself is
     excluded) and subtracted: "how much deeper than the surrounding road is
     the pothole?"  -> depth_contrast (unit-less, scaled by the image's depth range)
  4. Three severity scores are tuned and compared on the SAME images:
        area   = box area / image area            (your current baseline)
        depth  = depth_contrast
        volume = area * depth_contrast            (area x depth, like the methodology doc)

Usage (from the project folder, venv active):
  pip install transformers
  python depth_check.py                 # extract features on GPU, then evaluate
  python depth_check.py --vis 12        # also save 12 side-by-side depth pictures
  python depth_check.py --from-cache    # re-run only the evaluation (no GPU needed)

Depth is relative, not metric: this gives a depth *proxy*, not centimetres.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

from severity_check import (EVAL_DIR, LEVELS, DEFAULT_WEIGHTS, CONF,
                            images_in, macro_f1, accuracy, level_from_ratio,
                            print_confusion)

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
CACHE = EVAL_DIR / "depth_features.csv"
VIS_DIR = EVAL_DIR / "depth_vis"


# ----------------------------------------------------------------------------
# Geometry: depth contrast between the pothole box and the road around it
# ----------------------------------------------------------------------------
def depth_contrast(depth, box):
    """
    depth: HxW float array where LARGER = CLOSER to the camera (disparity-like).
    box:   (x1, y1, x2, y2) in pixels.
    Returns median-ish (75th percentile) of [road plane - observed depth] inside the
    box, divided by the image's depth range. Positive = pothole is deeper than road.
    Returns None if there is not enough road around the box to fit a plane.
    """
    h, w = depth.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None

    # Ring of road around the box (box grown by 50% on each side), box excluded.
    mx, my = int(0.5 * (x2 - x1)), int(0.5 * (y2 - y1))
    mask = np.zeros((h, w), bool)
    mask[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)] = True
    mask[y1:y2, x1:x2] = False
    if mask.sum() < 500:  # box fills most of the image: use all pixels outside it
        mask = np.ones((h, w), bool)
        mask[y1:y2, x1:x2] = False
    if mask.sum() < 500:
        return None

    ys, xs = np.nonzero(mask)
    if len(xs) > 3000:
        pick = np.random.default_rng(0).choice(len(xs), 3000, replace=False)
        ys, xs = ys[pick], xs[pick]
    A = np.c_[xs / w, ys / h, np.ones(len(xs))]
    z = depth[ys, xs].astype(np.float64)

    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    res = z - A @ coef
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-9
    keep = np.abs(res) < 2.5 * mad  # drop outliers (cars, shadows, other potholes)
    if keep.sum() >= 100:
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)

    iy, ix = np.mgrid[y1:y2, x1:x2]
    plane = coef[0] * ix / w + coef[1] * iy / h + coef[2]
    resid = plane - depth[y1:y2, x1:x2]  # > 0 means farther than the road plane
    scale = np.percentile(depth, 95) - np.percentile(depth, 5) + 1e-9
    return float(np.percentile(resid, 75) / scale)


# ----------------------------------------------------------------------------
# Feature extraction (needs torch, transformers, ultralytics, OpenCV)
# ----------------------------------------------------------------------------
def load_depth_model(device):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
    return processor, model


def predict_depth(processor, model, device, pil_image):
    import torch
    inputs = processor(images=pil_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs).predicted_depth  # (1, H', W')
    w, h = pil_image.size
    out = torch.nn.functional.interpolate(out.unsqueeze(1), size=(h, w),
                                          mode="bicubic", align_corners=False)
    return out[0, 0].float().cpu().numpy()


def detect_sign(depths):
    """Depth Anything outputs disparity (bigger = closer). Verify: road at the bottom of
    the picture should be closer than the top. Returns +1 or -1 to multiply depth by."""
    diffs = []
    for d in depths:
        h = d.shape[0]
        diffs.append(d[2 * h // 3:].mean() - d[:h // 3].mean())
    return 1.0 if np.median(diffs) > 0 else -1.0


def save_vis(image_path, depth, box, label, area, dc, out_path):
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        return
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
    d8 = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dmap = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
    cv2.rectangle(dmap, (x1, y1), (x2, y2), (255, 255, 255), 2)
    text = f"label={label} area={area:.3f} depth={'n/a' if dc is None else f'{dc:.3f}'}"
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(str(out_path), np.hstack([img, dmap]))


def extract(args):
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        sys.exit(f"Weights not found: {args.weights}")
    labelled = [(p, lvl) for lvl in LEVELS for p in images_in(EVAL_DIR / lvl)]
    if len(labelled) < 20:
        sys.exit(f"Only {len(labelled)} labelled images in {EVAL_DIR}. Run severity_check.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}. Loading models (first run downloads the depth model, ~100 MB)...")
    yolo = YOLO(args.weights)
    processor, dmodel = load_depth_model(device)

    # Detect first, so we only run depth on images that have a pothole.
    items = []  # (path, label, box, area_ratio, conf)
    for p, lvl in labelled:
        r = yolo.predict(str(p), conf=CONF, imgsz=640, verbose=False)[0]
        h, w = r.orig_shape
        best = None
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().tolist()
            ratio = max(0, (x2 - x1) * (y2 - y1)) / (w * h)
            if best is None or ratio > best[2]:
                best = ((x1, y1, x2, y2), float(b.conf[0].cpu()), ratio)
        items.append((p, lvl, best))

    # Decide the depth sign convention from a few images.
    sample = [Image.open(p).convert("RGB") for p, _, b in items if b][:10]
    sign = detect_sign([predict_depth(processor, dmodel, device, im) for im in sample])
    print(f"Depth convention check: sign = {sign:+.0f} "
          f"({'bigger = closer, as expected' if sign > 0 else 'inverted, flipping'})")

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    rows, nvis = [], 0
    for p, lvl, best in items:
        if best is None:
            rows.append([p.name, lvl, "", "", ""])
            continue
        box, conf, ratio = best
        depth = sign * predict_depth(processor, dmodel, device, Image.open(p).convert("RGB"))
        dc = depth_contrast(depth, box)
        rows.append([p.name, lvl, f"{ratio:.6f}", f"{conf:.4f}", "" if dc is None else f"{dc:.6f}"])
        if nvis < args.vis:
            save_vis(p, depth, box, lvl, ratio, dc, VIS_DIR / f"{lvl}_{p.stem}.png")
            nvis += 1

    with open(CACHE, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "label", "area_ratio", "conf", "depth_contrast"])
        wr.writerows(rows)
    print(f"Saved features for {len(rows)} images to {CACHE}")
    if nvis:
        print(f"Saved {nvis} depth pictures to {VIS_DIR} (left: photo, right: depth map)")


# ----------------------------------------------------------------------------
# Evaluation (numpy only; works from the cached CSV)
# ----------------------------------------------------------------------------
def tune(labels, vals):
    """Best (macro_f1, yellow_cut, red_cut) over quantile-based candidate cut points."""
    cands = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19)))
    best = (-1.0, None, None)
    for i, ty in enumerate(cands):
        for tr in cands[i + 1:]:
            f1 = macro_f1(labels, [level_from_ratio(v, ty, tr) for v in vals])
            if f1 > best[0]:
                best = (f1, float(ty), float(tr))
    return best


def holdout(labels, vals, reps=30, seed=0):
    """Mean/std macro-F1 on unseen halves: tune on a random half, test on the other half."""
    rng = random.Random(seed)
    idx = list(range(len(labels)))
    scores = []
    for _ in range(reps):
        rng.shuffle(idx)
        a, b = idx[:len(idx) // 2], idx[len(idx) // 2:]
        _, ty, tr = tune([labels[i] for i in a], [vals[i] for i in a])
        scores.append(macro_f1([labels[i] for i in b],
                               [level_from_ratio(vals[i], ty, tr) for i in b]))
    return float(np.mean(scores)), float(np.std(scores))


def evaluate():
    if not CACHE.exists():
        sys.exit(f"{CACHE} not found. Run without --from-cache first.")
    labels, area, depth, missing_depth, no_det = [], [], [], 0, 0
    for r in csv.DictReader(open(CACHE)):
        if r["area_ratio"] == "":
            no_det += 1
            continue
        labels.append(r["label"])
        area.append(float(r["area_ratio"]))
        if r["depth_contrast"] == "":
            depth.append(0.0)  # no road around the box: treat as no evidence of depression
            missing_depth += 1
        else:
            depth.append(float(r["depth_contrast"]))
    n = len(labels)
    print(f"\nImages used: {n}  (no detection: {no_det}, no depth estimate: {missing_depth})")

    print("\nPer-class medians (a useful feature should rise from green to red):")
    print(f"{'class':>8}{'n':>5}{'area':>10}{'depth':>10}{'depth>0':>10}")
    for c in LEVELS:
        a = [x for l, x in zip(labels, area) if l == c]
        d = [x for l, x in zip(labels, depth) if l == c]
        if a:
            print(f"{c:>8}{len(a):>5}{np.median(a):>10.3f}{np.median(d):>10.3f}"
                  f"{np.mean(np.array(d) > 0):>10.0%}")

    variants = {
        "area (baseline)": area,
        "depth only": depth,
        "volume = area x depth": [a * max(d, 0.0) for a, d in zip(area, depth)],
    }
    print(f"\n{'score':<24}{'in-sample F1':>14}{'hold-out F1 (mean ± sd)':>28}")
    results = {}
    for name, vals in variants.items():
        f1_all, ty, tr = tune(labels, vals)
        m, s = holdout(labels, vals)
        results[name] = (m, ty, tr, vals)
        print(f"{name:<24}{f1_all:>14.3f}{m:>20.3f} ± {s:.3f}")

    best_name = max(results, key=lambda k: results[k][0])
    m, ty, tr, vals = results[best_name]
    pred = [level_from_ratio(v, ty, tr) for v in vals]
    print(f"\nBest on hold-out: {best_name}  (cut points tuned on all {n} images: "
          f"yellow >= {ty:.4f}, red >= {tr:.4f})")
    print(f"In-sample accuracy {accuracy(labels, pred):.3f}")
    print_confusion(labels, pred)
    base = results["area (baseline)"][0]
    print(f"\nHold-out gain over the area baseline: {m - base:+.3f} macro-F1.")
    print("Treat gains smaller than the ± spread above as noise (only ~33 test images per split).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--vis", type=int, default=0, help="save N side-by-side depth pictures")
    a = ap.parse_args()
    if not a.from_cache:
        extract(a)
    evaluate()
