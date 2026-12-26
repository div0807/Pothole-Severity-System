"""
Measure a pothole from an aligned depth map (e.g. Intel RealSense, PothRGBD .npy files in millimetres).

Same method as tools/pothrgbd_validate.py, where it recovered the sensor depth with a median error of 0.6 mm on
1,069 potholes: a road plane is fitted by RANSAC in 3-D to the depth points in a ring around the pothole mask; the
pothole depth is the distance of the mask points below that plane, and the area comes from the per-pixel footprint
dA = h^2 / (f^2 (n.q)^3). Severity follows the ASTM D6433 pothole table (depth band x diameter band).
"""
import numpy as np

ASTM = {"13-25": ["L", "L", "M"], "25-50": ["L", "M", "H"], ">50": ["M", "M", "H"]}   # columns: 100-200, 200-450, 450-750 mm
ASTM_COLOR = {"L": "green", "M": "yellow", "H": "red"}


def astm_severity(depth_mm, diam_mm):
    if depth_mm < 13:
        return "L"
    row = "13-25" if depth_mm <= 25 else "25-50" if depth_mm <= 50 else ">50"
    col = 0 if diam_mm < 200 else 1 if diam_mm < 450 else 2
    return ASTM[row][col]


def _dilate(mask, k):
    import cv2
    k = int(k) | 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def _plane(P, n_iter=300, thr=4.0, seed=0):
    rng = np.random.default_rng(seed)
    if len(P) > 20000:
        P = P[rng.choice(len(P), 20000, replace=False)]
    best, cnt = None, -1
    for _ in range(n_iter):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs(P @ n - n @ a) < thr
        if inl.sum() > cnt:
            best, cnt = inl, int(inl.sum())
    Q = P[best]; cen = Q.mean(0)
    n = np.linalg.svd(Q - cen, full_matrices=False)[2][-1]
    if n[2] < 0:
        n = -n
    return n, float(n @ cen)


def measure_potholes(depth_mm, masks, focal_px=615.0):
    """depth_mm: HxW depth in mm (0 = invalid), aligned with the image. masks: list of HxW bool.
    Returns one dict (or None if it cannot be measured) per mask: depth_mm, diameter_mm, area_cm2, camera_height_mm, astm."""
    z = np.asarray(depth_mm, dtype=float)
    h, w = z.shape
    valid = (z > 100) & (z < 5000)
    cx, cy = w / 2.0, h / 2.0
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    P = np.stack([(u - cx) * z / focal_px, (v - cy) * z / focal_px, z], axis=-1)
    allm = np.zeros((h, w), bool)
    for m in masks:
        allm |= m
    out = []
    for k, m in enumerate(masks):
        npx = int(m.sum())
        rad = max(15, int(0.35 * np.sqrt(max(npx, 1))))
        ring = _dilate(m, 2 * rad) & ~_dilate(allm, 9) & valid
        inside = m & valid
        if npx < 50 or ring.sum() < 300 or inside.sum() < 30:
            out.append(None)
            continue
        n, d = _plane(P[ring], seed=k)
        hcam = abs(d)
        below = P[inside] @ n - d
        depth = float(np.percentile(below, 99))
        ys, xs = np.nonzero(m)
        q = np.stack([(xs - cx) / focal_px, (ys - cy) / focal_px, np.ones_like(xs, float)], 1)
        area = float(np.sum(hcam ** 2 / (focal_px ** 2 * np.abs(q @ n) ** 3)))
        diam = 2.0 * np.sqrt(area / np.pi)
        out.append({"depth_mm": round(depth, 1), "diameter_mm": round(diam), "area_cm2": round(area / 100, 1),
                    "camera_height_mm": round(hcam), "astm": astm_severity(depth, diam)})
    return out
