"""
Feature study for pothole severity (builds on severity_check.py and depth_check.py).

Question: which cheap, image-based cues add information beyond box area?
Every feature is computed for the largest detected pothole in each image you labelled in
severity_eval/{green,yellow,red}, then compared on the SAME random splits.

Features (higher = more severe unless noted)
  area          box area / image area                        (current baseline)
  area_dc       area / (box-bottom y / image height)^2       crude distance-corrected size
  depth_ell     depth dip inside an ellipse in the box, vs a road plane fitted on the road
                to the left/right of the box (mean of deepest 15%, / image depth range)
  lum_abs       |brightness inside - brightness of road beside|   (pits shade themselves)
  texture_ratio edge strength inside / edge strength of road beside (broken surface)
  dark_frac     share of interior pixels darker than the road's darkest quarter

Combined scores are the plain average of robust-standardised features (no fitted weights),
so they have only two tuned numbers (the yellow and red cut points) and can be reused later.

Usage (project folder, venv active, GPU used for the depth model):
  python features_check.py --vis 12     # extract features + depth pictures from ALL classes
  python features_check.py --from-cache # re-run only the comparison

Ideas used: road plane from same-row road beside the box, deepest-part statistic and an
interior ellipse (as in public pothole projects), but no code was copied.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

from severity_check import (EVAL_DIR, LEVELS, DEFAULT_WEIGHTS, CONF, images_in,
                            macro_f1, accuracy, level_from_ratio, print_confusion)
from depth_check import load_depth_model, predict_depth, detect_sign, tune

CACHE = EVAL_DIR / "features.csv"
VIS_DIR = EVAL_DIR / "feature_vis"
OUT_JSON = EVAL_DIR / "best_combo.json"
FEATURES = ["area", "area_dc", "depth_ell", "lum_abs", "texture_ratio", "dark_frac"]
VARIANTS = {
    "area (baseline)": ["area"],
    "area_dc": ["area_dc"],
    "depth_ell": ["depth_ell"],
    "lum_abs": ["lum_abs"],
    "texture_ratio": ["texture_ratio"],
    "dark_frac": ["dark_frac"],
    "area + depth_ell": ["area", "depth_ell"],
    "area + lum_abs": ["area", "lum_abs"],
    "area + texture_ratio": ["area", "texture_ratio"],
    "area + dark_frac": ["area", "dark_frac"],
    "area + depth + texture + dark": ["area", "depth_ell", "texture_ratio", "dark_frac"],
}


# ----------------------------------------------------------------------------
# Per-image feature computation
# ----------------------------------------------------------------------------
def _masks(h, w, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    yy, xx = np.ogrid[:h, :w]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = (x2 - x1) / 2, (y2 - y1) / 2
    ellipse = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0  # interior of the pothole

    mx, my = int(0.5 * (x2 - x1)), int(0.5 * (y2 - y1))
    r0, r1 = max(0, y1 - my), min(h, y2 + my)
    strips = np.zeros((h, w), bool)  # road to the left and right of the box
    strips[r0:r1, max(0, x1 - mx):x1] = True
    strips[r0:r1, x2:min(w, x2 + mx)] = True
    if strips.sum() < 300:  # box near the border or filling the frame: use all road outside it
        strips[:] = True
        strips[y1:y2, x1:x2] = False
    if strips.sum() < 300 or ellipse.sum() < 30:
        return None
    return (x1, y1, x2, y2), ellipse, strips


def _fit_plane(depth, mask):
    """Plane z = a*col + b*row + c on road pixels, with one round of outlier trimming.
    Returns (coef, roughness) where roughness is the robust spread of the residuals."""
    h, w = depth.shape
    ys, xs = np.nonzero(mask)
    if len(xs) > 3000:
        pick = np.random.default_rng(0).choice(len(xs), 3000, replace=False)
        ys, xs = ys[pick], xs[pick]
    A = np.c_[xs / w, ys / h, np.ones(len(xs))]
    z = depth[ys, xs].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    res = z - A @ coef
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-9
    keep = np.abs(res) < 2.5 * mad
    if keep.sum() >= 100:
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z[keep] - A[keep] @ coef
        mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-9
    return coef, mad


def image_features(img_bgr, depth, box, area_ratio):
    """Returns a dict of features, or None when there is not enough context around the box."""
    import cv2
    h, w = img_bgr.shape[:2]
    m = _masks(h, w, box)
    if m is None:
        return None
    (x1, y1, x2, y2), ell, strips = m
    out = {"area": area_ratio, "area_dc": area_ratio / max(y2 / h, 0.2) ** 2}

    # Brightness / texture cues
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    out["lum_abs"] = abs(float(gray[ell].mean() - gray[strips].mean())) / 255.0
    out["texture_ratio"] = float((grad[ell].mean() + 1e-6) / (grad[strips].mean() + 1e-6))
    out["dark_frac"] = float((gray[ell] < np.percentile(gray[strips], 25)).mean())

    # Depth cue (depth: bigger = closer)
    if depth is not None:
        coef, _ = _fit_plane(depth, strips)
        iy, ix = np.nonzero(ell)
        plane = coef[0] * ix / w + coef[1] * iy / h + coef[2]
        resid = plane - depth[iy, ix]  # > 0: deeper than the road plane
        k = max(10, int(0.15 * len(resid)))
        deepest = float(np.sort(resid)[-k:].mean())
        scale = float(np.percentile(depth, 95) - np.percentile(depth, 5)) + 1e-9
        out["depth_ell"] = deepest / scale
    return out


# ----------------------------------------------------------------------------
# Extraction (GPU)
# ----------------------------------------------------------------------------
def save_vis(img, depth, box, label, feats, out_path):
    import cv2
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    mx, my = int(0.5 * (x2 - x1)), int(0.5 * (y2 - y1))
    d8 = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    panels = [img.copy(), cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)]
    for p in panels:
        cv2.rectangle(p, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.ellipse(p, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2),
                    0, 0, 360, (0, 255, 255), 2)
        cv2.rectangle(p, (max(0, x1 - mx), max(0, y1 - my)), (x1, min(h, y2 + my)), (255, 255, 0), 1)
        cv2.rectangle(p, (x2, max(0, y1 - my)), (min(w, x2 + mx), min(h, y2 + my)), (255, 255, 0), 1)
    lines = [f"label={label}  area={feats['area']:.3f}  depth={feats.get('depth_ell', float('nan')):.3f}",
             f"lum={feats['lum_abs']:.2f}  tex={feats['texture_ratio']:.2f}  dark={feats['dark_frac']:.2f}"]
    cv2.rectangle(panels[0], (0, 0), (w, 44), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(panels[0], t, (8, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.hstack(panels))


def extract(args):
    import cv2
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        sys.exit(f"Weights not found: {args.weights}")
    labelled = [(p, lvl) for lvl in LEVELS for p in images_in(EVAL_DIR / lvl)]
    if len(labelled) < 20:
        sys.exit(f"Only {len(labelled)} labelled images in {EVAL_DIR}. Run severity_check.py first.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}. Loading models...")
    yolo = YOLO(args.weights)
    processor, dmodel = load_depth_model(device)

    items = []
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

    sample = [Image.open(p).convert("RGB") for p, _, b in items if b][:10]
    sign = detect_sign([predict_depth(processor, dmodel, device, im) for im in sample])
    print(f"Depth convention: sign {sign:+.0f}")

    # Pick depth pictures evenly across the three classes.
    vis_names = set()
    if args.vis:
        rng = random.Random(0)
        per = max(1, args.vis // 3)
        for lvl in LEVELS:
            pool = [p.name for p, l, b in items if l == lvl and b]
            vis_names.update(rng.sample(pool, min(per, len(pool))))
        VIS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    cols = ["image", "label", "conf"] + FEATURES
    for p, lvl, best in items:
        if best is None:
            rows.append([p.name, lvl, ""] + [""] * len(FEATURES))
            continue
        box, conf, ratio = best
        pil = Image.open(p).convert("RGB")
        depth = sign * predict_depth(processor, dmodel, device, pil)
        img = cv2.imread(str(p))
        f = image_features(img, depth, box, ratio)
        if f is None:
            rows.append([p.name, lvl, f"{conf:.4f}", f"{ratio:.6f}"] + [""] * (len(FEATURES) - 1))
            continue
        rows.append([p.name, lvl, f"{conf:.4f}"] + [("" if f.get(k) is None else f"{f[k]:.6f}") for k in FEATURES])
        if p.name in vis_names:
            save_vis(img, depth, box, lvl, f, VIS_DIR / f"{lvl}_{p.stem}.png")

    with open(CACHE, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        wr.writerows(rows)
    print(f"Saved features for {len(rows)} images to {CACHE}")
    if vis_names:
        print(f"Saved {len(vis_names)} pictures to {VIS_DIR} (white box, yellow ellipse = interior, cyan = road used)")


# ----------------------------------------------------------------------------
# Comparison (numpy only; works from the cached CSV)
# ----------------------------------------------------------------------------
def rankdata(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def stats(X, idx, feats):
    med = {f: float(np.median(X[f][idx])) for f in feats}
    iqr = {f: float(np.subtract(*np.percentile(X[f][idx], [75, 25]))) or 1e-9 for f in feats}
    return med, iqr


def score(X, idx, feats, med, iqr):
    return np.mean([(X[f][idx] - med[f]) / iqr[f] for f in feats], axis=0)


def stratified_splits(labels, reps, seed=0):
    rng = random.Random(seed)
    by = {c: [i for i, l in enumerate(labels) if l == c] for c in LEVELS}
    splits = []
    for _ in range(reps):
        A, B = [], []
        for c in LEVELS:
            idx = by[c][:]
            rng.shuffle(idx)
            A += idx[:len(idx) // 2]
            B += idx[len(idx) // 2:]
        splits.append((A, B))
    return splits


def evaluate(reps=40):
    if not CACHE.exists():
        sys.exit(f"{CACHE} not found. Run without --from-cache first.")
    rows, no_det = [], 0
    for r in csv.DictReader(open(CACHE)):
        if r["area"] == "":
            no_det += 1
            continue
        rows.append(r)
    labels = [r["label"] for r in rows]
    n = len(rows)
    X, missing = {}, 0
    for f in FEATURES:
        vals = [float(r[f]) if r[f] != "" else np.nan for r in rows]
        arr = np.array(vals)
        if f == "depth_ell":
            missing = int(np.isnan(arr).sum())
        arr[np.isnan(arr)] = np.nanmedian(arr) if not np.all(np.isnan(arr)) else 0.0  # neutral fill
        X[f] = arr
    print(f"\nImages used: {n} (no detection: {no_det}, no depth/context: {missing})")

    y = np.array([LEVELS.index(l) for l in labels])
    print("\nSingle-feature signal (Spearman rho with your label; |rho| near 0 = no signal):")
    print(f"{'feature':<16}{'green med':>11}{'yellow med':>12}{'red med':>10}{'rho':>8}")
    for f in FEATURES:
        meds = [np.median(X[f][y == k]) for k in range(3)]
        print(f"{f:<16}{meds[0]:>11.3f}{meds[1]:>12.3f}{meds[2]:>10.3f}{spearman(X[f], y):>8.2f}")

    splits = stratified_splits(labels, reps)
    idx_all = np.arange(n)
    results = {}
    base_f1s = None
    print(f"\n{'score':<32}{'hold-out F1 (mean ± sd)':>26}{'beats area':>13}{'in-sample':>11}")
    for name, feats in VARIANTS.items():
        f1s = []
        for A, B in splits:
            med, iqr = stats(X, A, feats)
            sA, sB = score(X, A, feats, med, iqr), score(X, B, feats, med, iqr)
            _, ty, tr = tune([labels[i] for i in A], sA)
            f1s.append(macro_f1([labels[i] for i in B], [level_from_ratio(v, ty, tr) for v in sB]))
        f1s = np.array(f1s)
        if base_f1s is None:
            base_f1s = f1s
        med, iqr = stats(X, idx_all, feats)
        s_all = score(X, idx_all, feats, med, iqr)
        f1_all, ty, tr = tune(labels, s_all)
        results[name] = dict(mean=float(f1s.mean()), sd=float(f1s.std()), feats=feats,
                             med=med, iqr=iqr, ty=ty, tr=tr, s=s_all)
        wins = "-" if name.startswith("area (base") else f"{np.mean(f1s > base_f1s):.0%}"
        print(f"{name:<32}{f1s.mean():>17.3f} ± {f1s.std():.3f}{wins:>13}{f1_all:>11.3f}")

    best = max(results, key=lambda k: results[k]["mean"])
    r = results[best]
    pred = [level_from_ratio(v, r["ty"], r["tr"]) for v in r["s"]]
    print(f"\nBest hold-out score: {best}   (in-sample accuracy {accuracy(labels, pred):.3f})")
    print_confusion(labels, pred)
    gain = r["mean"] - results["area (baseline)"]["mean"]
    print(f"\nGain over the area baseline: {gain:+.3f} macro-F1.")
    print(f"You compared {len(VARIANTS)} scores on {n} images, so the best one is optimistic by chance;")
    print("treat gains below about 0.05, or a 'beats area' share below about 75%, as noise.")

    OUT_JSON.write_text(json.dumps({
        "score": best, "features": r["feats"], "median": r["med"], "iqr": r["iqr"],
        "yellow_cut": r["ty"], "red_cut": r["tr"],
        "holdout_macro_f1_mean": r["mean"], "holdout_macro_f1_sd": r["sd"], "n_images": n,
        "note": "score = mean over features of (value - median) / iqr; green < yellow_cut <= yellow < red_cut <= red. "
                "Tuned on this labelled set only; revalidate before relying on it."}, indent=2))
    print(f"Saved the best score definition to {OUT_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--vis", type=int, default=0, help="save about N pictures, spread over the 3 classes")
    a = ap.parse_args()
    if not a.from_cache:
        extract(a)
    evaluate()
