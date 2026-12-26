"""
Validate the depth stage on PothRGBD (RGB + Intel RealSense depth in mm + pothole polygons).

  python tools/pothrgbd_validate.py                       # all images
  python tools/pothrgbd_validate.py --limit 100 --vis 8   # quick run with a few pictures

For every labelled pothole (ground-truth polygon) it computes
  ground truth  : a road plane fitted by RANSAC in 3-D to sensor points in a ring around the pothole; the true
                  perpendicular depth below that plane (p90 and max, mm), the camera height h above the plane, the
                  metric area and equivalent diameter, and an ASTM D6433 severity (L / M / H from depth and diameter)
  oracle check  : the paper's residual rho computed on the SENSOR inverse depth (1/Z, shift 0) with the same ring
                  plane, converted with delta = h*rho/(1-rho); this tests Eq. (4) on real data
  monocular     : the same rho on Depth Anything V2 Small relative depth (shift t = 0 assumed), converted with the true
                  h; plus the mask-area fraction as the size-only baseline
and writes results/pothrgbd/pothrgbd_rows.csv and results/pothrgbd/summary.json (Spearman, MAE, severity macro-F1).

Camera intrinsics are not shipped with the data: fx = fy = --focal (default 615 px, typical for a D415 at 640x480),
cx, cy = image centre. Depth and colour are assumed aligned (they are 640x480 and pixel-registered in this release).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import geometry  # noqa: E402

DATA = ROOT / "datasets/pothrgbd/PUBLIC POTHOLE DATASET"
OUT = ROOT / "results/pothrgbd"
SKIPPED = []


# ----------------------------------------------------------------------------- helpers
def polygons(label_file, w, h):
    out = []
    for line in Path(label_file).read_text().splitlines():
        p = line.split()
        if len(p) >= 7:
            xy = np.array(list(map(float, p[1:])), dtype=float).reshape(-1, 2) * [w, h]
            out.append(xy)
    return out


def poly_mask(poly, h, w):
    import cv2
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def dilate(mask, k):
    import cv2
    k = int(k) | 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def backproject(z_mm, f, cx, cy):
    h, w = z_mm.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = z_mm.astype(float)
    return np.stack([(u - cx) * z / f, (v - cy) * z / f, z], axis=-1)       # mm, camera coordinates


def ransac_plane_3d(P, n_iter=300, thr=4.0, seed=0):
    """P: Nx3 (mm). Returns unit normal n (pointing away from the camera, i.e. n.z > 0) and offset d with n.X = d."""
    rng = np.random.default_rng(seed)
    if len(P) > 20000:
        P = P[rng.choice(len(P), 20000, replace=False)]
    best, best_cnt = None, -1
    for _ in range(n_iter):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs(P @ n - n @ a) < thr
        if inl.sum() > best_cnt:
            best, best_cnt = inl, int(inl.sum())
    Q = P[best]
    cen = Q.mean(0)
    n = np.linalg.svd(Q - cen, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    return n, float(n @ cen), best_cnt / len(P)


ASTM = {  # D6433 asphalt pothole severity: rows depth band, columns diameter band (100-200, 200-450, 450-750 mm)
    "13-25": ["L", "L", "M"], "25-50": ["L", "M", "H"], ">50": ["M", "M", "H"]}


def astm_severity(depth_mm, diam_mm):
    if depth_mm < 13:
        return "L"
    row = "13-25" if depth_mm <= 25 else "25-50" if depth_mm <= 50 else ">50"
    col = 0 if diam_mm < 200 else 1 if diam_mm < 450 else 2
    return ASTM[row][col]


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return None
    r = spearmanr(a[ok], b[ok]).correlation
    return None if r is None or not np.isfinite(r) else float(r)


# ----------------------------------------------------------------------------- per image
def process_image(img_path, depth_runner, a, vis_dir=None):
    import cv2
    from PIL import Image
    stem = img_path.name.split("_color")[0]
    z = np.load(DATA / "depths" / f"{stem}_depth.npy", allow_pickle=False).astype(float)
    rgb = np.array(Image.open(img_path).convert("RGB"))
    h, w = z.shape
    if rgb.shape[:2] != (h, w):                 # a few images were re-cropped by the exporter: depth no longer aligned
        SKIPPED.append(img_path.name)
        return []
    polys = polygons(img_path.parent.parent / "labels" / (img_path.stem + ".txt"), w, h)
    if not polys:
        return []
    valid = (z > 100) & (z < 5000)
    f, cx, cy = a.focal, w / 2.0, h / 2.0
    P = backproject(z, f, cx, cy)
    masks = [poly_mask(p, h, w) for p in polys]
    all_pot = np.zeros((h, w), bool)
    for m in masks:
        all_pot |= m
    inv_sensor = np.where(valid, 1.0 / np.maximum(z, 1.0), np.nan)
    mono = depth_runner(rgb[:, :, ::-1]) if depth_runner is not None else None     # BGR in, larger = closer
    rows = []
    for k, m in enumerate(masks):
        npx = int(m.sum())
        if npx < 50:
            continue
        rad = max(15, int(0.35 * np.sqrt(npx)))
        ring = dilate(m, 2 * rad) & ~dilate(all_pot, 9) & valid
        inside = m & valid
        if ring.sum() < 300 or inside.sum() < 30:
            continue
        n, d, inl = ransac_plane_3d(P[ring], seed=k)
        hcam = abs(d)                                           # camera-to-plane distance (mm)
        below = P[inside] @ n - d                               # > 0 = farther than the road = below it
        gt_p90, gt_max = float(np.percentile(below, 90)), float(np.percentile(below, 99))
        # metric area: footprint of each mask pixel on the plane, dA = h^2 / (f^2 (n.q)^3)
        ys, xs = np.nonzero(m)
        q = np.stack([(xs - cx) / f, (ys - cy) / f, np.ones_like(xs, float)], 1)
        nq = np.abs(q @ n)
        area_mm2 = float(np.sum(hcam ** 2 / (f ** 2 * nq ** 3)))
        diam = 2.0 * np.sqrt(area_mm2 / np.pi)
        row = dict(image=img_path.name, pothole=k, n_px=npx, area_frac=npx / float(h * w), cam_h_mm=round(hcam, 1),
                   plane_inliers=round(inl, 3), gt_depth_p90_mm=round(gt_p90, 2), gt_depth_max_mm=round(gt_max, 2),
                   gt_area_cm2=round(area_mm2 / 100, 2), gt_diam_mm=round(diam, 1), astm=astm_severity(gt_max, diam))
        # oracle: Eq. (3)-(4) on the sensor's own inverse depth, plane fitted in (u, v) on the same ring
        fit = geometry.fit_plane_ransac(inv_sensor, roi=ring, thresh_frac=0.05)
        if fit is not None:
            pl = geometry.plane_image(fit[0], h, w)
            rho = geometry.rho_map(inv_sensor, pl, t=0.0)
            dl = geometry.delta_from_rho(rho[inside], hcam)
            row.update(oracle_rho_p90=float(np.nanpercentile(rho[inside], 90)), oracle_delta_p90_mm=float(np.nanpercentile(dl, 90)))
        # monocular: same construction on Depth Anything relative inverse depth, shift t = 0, true h
        if mono is not None:
            fit = geometry.fit_plane_ransac(mono, roi=ring, thresh_frac=0.05)
            if fit is not None:
                pl = geometry.plane_image(fit[0], h, w)
                rho = geometry.rho_map(mono, pl, t=0.0)
                r_in = rho[m]
                r_in = r_in[np.isfinite(r_in)]
                if r_in.size:
                    row.update(mono_rho_p75=float(np.percentile(np.clip(r_in, 0, None), 75)),
                               mono_rho_p90=float(np.percentile(np.clip(r_in, 0, None), 90)),
                               mono_delta_p90_mm=float(np.percentile(geometry.delta_from_rho(r_in, hcam), 90)))
        rows.append(row)
    if vis_dir is not None and rows and mono is not None:
        dm = cv2.normalize(mono, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        zs = np.where(valid, z, np.nan); lo, hi = np.nanpercentile(zs, [2, 98])
        zn = np.nan_to_num((np.clip(zs, lo, hi) - lo) / max(hi - lo, 1) * 255).astype(np.uint8)
        over = rgb.copy()
        for m in masks:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(over, cs, -1, (255, 0, 0), 2)
        tile = np.hstack([over, cv2.cvtColor(cv2.applyColorMap(255 - zn, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB),
                          cv2.cvtColor(cv2.applyColorMap(dm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)])
        r0 = rows[0]
        txt = f"sensor depth {r0['gt_depth_max_mm']:.0f} mm | Eq.4 on sensor {r0.get('oracle_delta_p90_mm', float('nan')):.0f} mm | mono {r0.get('mono_delta_p90_mm', float('nan')):.0f} mm"
        cv2.putText(tile, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(tile, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        Image.fromarray(tile).save(vis_dir / f"{Path(img_path).stem[:40]}.jpg", quality=88)
    return rows


# ----------------------------------------------------------------------------- summary
def macro_f1(y, p, labels=("L", "M", "H")):
    fs = []
    for c in labels:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        if tp + fp + fn == 0:
            continue
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(fs)) if fs else 0.0


def holdout_ordinal(y, x, reps=200, seed=0):
    """Tune two cut points on a random half, score macro-F1 on the other half (same idea as depth_check_rho.py)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); x = np.asarray(x, float)
    ok = np.isfinite(x); y, x = y[ok], x[ok]
    if len(x) < 20:
        return None
    scores = []
    for _ in range(reps):
        idx = rng.permutation(len(x)); tr, te = idx[: len(x) // 2], idx[len(x) // 2:]
        cands = np.unique(np.quantile(x[tr], np.linspace(0.05, 0.95, 19)))
        best = (-1, 0, 0)
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                pred = np.where(x[tr] >= b, "H", np.where(x[tr] >= a, "M", "L"))
                f = macro_f1(y[tr], pred)
                if f > best[0]:
                    best = (f, a, b)
        pred = np.where(x[te] >= best[2], "H", np.where(x[te] >= best[1], "M", "L"))
        scores.append(macro_f1(y[te], pred))
    return float(np.mean(scores)), float(np.std(scores))


def summarise(rows):
    g = np.array([r["gt_depth_max_mm"] for r in rows], float)
    gp = np.array([r["gt_depth_p90_mm"] for r in rows], float)
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    s = {"potholes": len(rows), "images": len({r["image"] for r in rows}),
         "gt_depth_max_mm": {q: float(np.percentile(g, q)) for q in (10, 50, 90)},
         "camera_height_mm_median": float(np.median(col("cam_h_mm"))),
         "astm_counts": {c: sum(1 for r in rows if r["astm"] == c) for c in ("L", "M", "H")}}
    od, md = col("oracle_delta_p90_mm"), col("mono_delta_p90_mm")
    ok = np.isfinite(od)
    s["oracle_eq4"] = {"n": int(ok.sum()), "spearman_vs_gt_p90": spearman(od, gp),
                       "mae_mm": float(np.nanmean(np.abs(od[ok] - gp[ok]))), "median_abs_err_mm": float(np.nanmedian(np.abs(od[ok] - gp[ok])))}
    ok = np.isfinite(md)
    s["monocular"] = {"n": int(ok.sum()), "spearman_rho_p90_vs_gt": spearman(col("mono_rho_p90"), gp),
                      "spearman_rho_p75_vs_gt": spearman(col("mono_rho_p75"), gp),
                      "mae_delta_mm": float(np.nanmean(np.abs(md[ok] - gp[ok]))) if ok.any() else None,
                      "median_abs_err_delta_mm": float(np.nanmedian(np.abs(md[ok] - gp[ok]))) if ok.any() else None}
    s["area_frac_baseline"] = {"spearman_vs_gt_depth": spearman(col("area_frac"), gp)}
    y = [r["astm"] for r in rows]
    s["severity_holdout_macro_f1"] = {k: holdout_ordinal(y, col(c)) for k, c in
                                      (("mask_area_fraction", "area_frac"), ("monocular_rho_p90", "mono_rho_p90"),
                                       ("monocular_delta_p90", "mono_delta_p90_mm"), ("oracle_delta_p90", "oracle_delta_p90_mm"))}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--focal", type=float, default=615.0)
    ap.add_argument("--no-mono", action="store_true", help="skip Depth Anything (ground truth and oracle only)")
    ap.add_argument("--vis", type=int, default=0, help="save N side-by-side pictures")
    ap.add_argument("--from-cache", action="store_true", help="re-summarise results/pothrgbd/pothrgbd_rows.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_csv = OUT / "pothrgbd_rows.csv"
    if a.from_cache:
        rows = [{k: (v if k in ("image", "astm") else (float(v) if v not in ("", None) else np.nan)) for k, v in r.items()}
                for r in csv.DictReader(open(rows_csv))]
    else:
        runner = None
        if not a.no_mono:
            import torch
            from video_track import DepthRunner
            runner = DepthRunner("cuda" if torch.cuda.is_available() else "cpu")
        imgs = sorted((DATA / "images").glob("*.jpg"))
        if a.limit:
            imgs = imgs[:: max(1, len(imgs) // a.limit)][: a.limit]
        vis_dir = None
        if a.vis:
            vis_dir = OUT / "vis"; vis_dir.mkdir(exist_ok=True)
        vis_every = max(1, len(imgs) // a.vis) if a.vis else 0
        rows = []
        for i, p in enumerate(imgs):
            rows += process_image(p, runner, a, vis_dir if (a.vis and i % vis_every == 0) else None)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(imgs)} images, {len(rows)} potholes")
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(rows_csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    s = summarise(rows)
    s["focal_px"] = a.focal
    s["skipped_images_size_mismatch"] = SKIPPED if not a.from_cache else "see full run"
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
