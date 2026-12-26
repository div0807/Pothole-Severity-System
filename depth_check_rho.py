"""
Does a depth cue help severity grading? (extends your depth_check.py; run it from the same project folder)

Uses the same hand-labelled folders as severity_check.py / depth_check.py (severity_eval/{green,yellow,red}) and
compares, on identical random splits:

    area_box      box area / image area                      (your baseline)
    area_mask     mask area / image area                     (needs a segmentation model)
    old_contrast  your original depth contrast (depth_check.py: normalised by the image depth range)
    rho_t0        relative residual rho = (plane - d)/(plane - t) with t = 0
    rho_shift     the same with the depth shift t estimated from the horizon  (needs --horizon)
    rho_zoom      rho computed on a zoomed crop around the pothole (more depth resolution)
    area x rho    mask area times rho

and reports mean +- sd of the hold-out macro-F1 over many random half-splits, the paired gain over the box-area
baseline, the win-rate against it, and Spearman rank correlation with the ordinal label (green < yellow < red).

  python depth_check_rho.py --weights runs/seg/pothole-seg/weights/best.pt --horizon 0.45 --vis 12
  python depth_check_rho.py --from-cache                      # re-run only the evaluation

IMPORTANT: do not label images that are also in the model's TRAINING set (run
  python tools/check_duplicates.py --root <dataset> --check-dir severity_eval ).
Splits of the same ~66 images are not independent, so treat gains under about one standard deviation as noise.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from severity_check import EVAL_DIR, LEVELS, DEFAULT_WEIGHTS, CONF, images_in, macro_f1, level_from_ratio  # your file  # noqa: E402

CACHE = EVAL_DIR / "rho_features.csv"
FEATURES = ["area_box", "area_mask", "old_contrast", "rho_t0", "rho_shift", "rho_zoom"]


# ----------------------------------------------------------------------------- statistics (unit-tested)
def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):                      # average ranks for ties
        idx = np.where(x == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def tune_cuts(labels, vals):
    """Best (macro_f1, yellow_cut, red_cut) over quantile-based cut points."""
    cands = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19)))
    best = (-1.0, None, None)
    for i, ty in enumerate(cands):
        for tr in cands[i + 1:]:
            f1 = macro_f1(labels, [level_from_ratio(v, ty, tr) for v in vals])
            if f1 > best[0]:
                best = (f1, float(ty), float(tr))
    return best


def make_splits(n, reps, seed=0):
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(reps):
        idx = rng.permutation(n)
        splits.append((idx[: n // 2], idx[n // 2:]))
    return splits


def holdout_scores(labels, vals, splits):
    labels = np.asarray(labels); vals = np.asarray(vals, dtype=float)
    out = []
    for a, b in splits:
        _, ty, tr = tune_cuts(list(labels[a]), vals[a])
        out.append(macro_f1(list(labels[b]), [level_from_ratio(v, ty, tr) for v in vals[b]]))
    return np.array(out)


def compare_variants(labels, variants, reps=200, seed=0, baseline="area_box"):
    splits = make_splits(len(labels), reps, seed)
    scores = {k: holdout_scores(labels, v, splits) for k, v in variants.items()}
    ordinal = np.array([LEVELS.index(l) for l in labels])
    table = []
    for k, v in variants.items():
        s = scores[k]
        diff = s - scores[baseline]
        table.append({"variant": k, "f1_mean": float(s.mean()), "f1_sd": float(s.std()),
                      "gain_vs_baseline": float(diff.mean()), "win_rate": float((diff > 0).mean()),
                      "spearman": spearman(v, ordinal)})
    return table


# ----------------------------------------------------------------------------- feature extraction
def largest_pothole(r, names):
    """Pick the largest pothole detection of a Results object -> (box, mask_polygon or None, conf)."""
    best = None
    for i, b in enumerate(r.boxes):
        if "pothole" not in str(names[int(b.cls[0])]).lower() and len(names) > 1:
            continue
        x1, y1, x2, y2 = b.xyxy[0].cpu().tolist()
        poly = r.masks.xy[i] if r.masks is not None and len(r.masks.xy[i]) >= 3 else None
        area = abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1))) / 2 if poly is not None else (x2 - x1) * (y2 - y1)
        if best is None or area > best[0]:
            best = (area, (x1, y1, x2, y2), poly, float(b.conf[0]))
    return None if best is None else best[1:]


def extract(args):
    import cv2
    import torch
    from ultralytics import YOLO
    import geometry
    from video_track import DepthRunner, polygon_to_mask
    import depth_check as old  # your original depth_contrast()

    labelled = [(p, lvl) for lvl in LEVELS for p in images_in(EVAL_DIR / lvl)]
    if len(labelled) < 20:
        sys.exit(f"Only {len(labelled)} labelled images in {EVAL_DIR}. Run severity_check.py prepare and label them first.")
    device = 0 if torch.cuda.is_available() else "cpu"
    yolo = YOLO(args.weights)
    depth = DepthRunner("cuda" if device == 0 else "cpu")
    rows, nvis = [], 0
    for p, lvl in labelled:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        r = yolo.predict(str(p), conf=CONF, imgsz=640, device=device, verbose=False)[0]
        det = largest_pothole(r, yolo.names)
        if det is None:
            rows.append([p.name, lvl] + [""] * len(FEATURES)); continue
        (x1, y1, x2, y2), poly, conf = det
        mask = polygon_to_mask(poly, h, w) if poly is not None else None
        box_mask = np.zeros((h, w), bool); box_mask[int(y1):int(y2), int(x1):int(x2)] = True
        use_mask = mask if mask is not None else box_mask
        d = depth(img)
        feat = {"area_box": (x2 - x1) * (y2 - y1) / (w * h),
                "area_mask": use_mask.sum() / (w * h),
                "old_contrast": old.depth_contrast(d, (x1, y1, x2, y2))}
        st0 = geometry.frame_rho_stats(d, [use_mask], horizon_frac=None)[0]
        feat["rho_t0"] = None if st0 is None else st0["rho_p75"]
        sth = geometry.frame_rho_stats(d, [use_mask], horizon_frac=args.horizon)[0] if args.horizon else None
        feat["rho_shift"] = None if sth is None else sth["rho_p75"]
        # zoom: crop 3x the box (clipped), recompute depth on the crop so the pothole gets more depth resolution
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - bw)), int(max(0, y1 - bh)); cx2, cy2 = int(min(w, x2 + bw)), int(min(h, y2 + bh))
        crop = img[cy1:cy2, cx1:cx2]
        feat["rho_zoom"] = None
        if crop.shape[0] > 40 and crop.shape[1] > 40:
            dz = depth(crop)
            mz = use_mask[cy1:cy2, cx1:cx2]
            stz = geometry.frame_rho_stats(dz, [mz], horizon_frac=None, road_top_frac=0.0)[0]
            feat["rho_zoom"] = None if stz is None else stz["rho_p75"]
        rows.append([p.name, lvl] + ["" if feat[k] is None else f"{feat[k]:.6f}" for k in FEATURES])
        if nvis < args.vis:
            dm = cv2.applyColorMap(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_TURBO)
            vis = img.copy(); vis[use_mask] = (0.5 * vis[use_mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.putText(vis, f"{lvl} rho_t0={feat['rho_t0']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            (EVAL_DIR / "rho_vis").mkdir(exist_ok=True)
            cv2.imwrite(str(EVAL_DIR / "rho_vis" / f"{lvl}_{p.stem}.png"), np.hstack([vis, dm]))
            nvis += 1
    with open(CACHE, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["image", "label"] + FEATURES); wr.writerows(rows)
    print(f"Saved features for {len(rows)} images to {CACHE}")


def evaluate(reps):
    if not CACHE.exists():
        sys.exit(f"{CACHE} not found. Run without --from-cache first.")
    labels, cols = [], {k: [] for k in FEATURES}
    skipped = 0
    for r in csv.DictReader(open(CACHE)):
        if r["area_box"] == "":
            skipped += 1; continue
        labels.append(r["label"])
        for k in FEATURES:
            cols[k].append(float(r[k]) if r[k] != "" else 0.0)      # no depth evidence -> 0
    variants = {k: cols[k] for k in FEATURES if any(v != 0.0 for v in cols[k])}
    variants["area x rho_t0"] = [a * max(b, 0.0) for a, b in zip(cols["area_mask"], cols["rho_t0"])]
    n = len(labels)
    counts = {c: labels.count(c) for c in LEVELS}
    print(f"\nImages used: {n} (no detection: {skipped}); label counts: {counts}")
    table = compare_variants(labels, variants, reps=reps)
    print(f"\nHold-out macro-F1 over {reps} random half-splits (same splits for every variant)")
    print(f"{'variant':<16}{'F1 mean':>9}{'sd':>8}{'gain vs area_box':>18}{'win rate':>10}{'Spearman':>10}")
    for t in sorted(table, key=lambda t: -t["f1_mean"]):
        print(f"{t['variant']:<16}{t['f1_mean']:>9.3f}{t['f1_sd']:>8.3f}{t['gain_vs_baseline']:>+18.3f}{t['win_rate']:>10.0%}{t['spearman']:>10.2f}")
    print("\nReading it: a gain smaller than about one sd, or a win rate near 50%, is noise. Only", n, "images, one labeller.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--horizon", type=float, default=None, help="horizon row / image height, e.g. 0.45; enables rho_shift")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--vis", type=int, default=0)
    a = ap.parse_args()
    if not a.from_cache:
        extract(a)
    evaluate(a.reps)
