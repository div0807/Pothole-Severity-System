"""
Road-plane geometry for RELATIVE INVERSE DEPTH maps (Depth Anything V2 style: larger value = closer).

Theory (see the paper, Section III):
  * For a pinhole camera and a flat road, inverse depth 1/Z is an affine function of the pixel
    (u, v):  1/Z = a*u + b*v + c.  A depth network returns d = s/Z + t (unknown scale s, shift t);
    d is therefore still an affine function of (u, v) on the road, so a plane fit is valid.
  * Relative residual inside a pothole:   rho = (d_plane - d) / (d_plane - t)  = 1 - Z_road / Z_pothole
  * Perpendicular depth of the pothole below the road:  delta = h * rho / (1 - rho)
    (h = perpendicular camera-to-road distance, i.e. the camera height for a level road).
  * t (the shift) is unknown. For a flat road the true inverse depth is 0 at the horizon, so
    t = d_plane evaluated on the horizon row.

Only numpy is needed. All pixel coordinates (u, v) are normalised to [0, 1] inside the plane fit.
"""
import numpy as np


# --------------------------------------------------------------------------- plane fitting
def _design(us, vs):
    return np.c_[us, vs, np.ones_like(us)]


def fit_plane_ransac(depth, exclude=None, roi=None, n_iter=200, thresh_frac=0.03,
                     max_pts=20000, seed=0):
    """
    Fit d(u, v) = a*u + b*v + c to the pixels that are inside `roi` and outside `exclude`.

    depth    : HxW float array (relative inverse depth, larger = closer)
    exclude  : HxW bool, True where pixels must NOT be used (pothole masks, vehicles ...)
    roi      : HxW bool, True where road pixels may be used (default: whole image)
    Returns (coef[3], inlier_ratio) or None if there are too few usable pixels.
    The inlier threshold is thresh_frac * (95th - 5th percentile of the sampled depths).
    """
    h, w = depth.shape
    valid = np.isfinite(depth)
    if roi is not None:
        valid &= roi
    if exclude is not None:
        valid &= ~exclude
    ys, xs = np.nonzero(valid)
    if len(ys) < 300:
        return None
    rng = np.random.default_rng(seed)
    if len(ys) > max_pts:
        pick = rng.choice(len(ys), max_pts, replace=False)
        ys, xs = ys[pick], xs[pick]
    us, vs = xs / float(w), ys / float(h)
    z = depth[ys, xs].astype(np.float64)
    A = _design(us, vs)
    thr = thresh_frac * (np.percentile(z, 95) - np.percentile(z, 5)) + 1e-9

    best_inl, best_count = None, -1
    for _ in range(n_iter):
        idx = rng.choice(len(z), 3, replace=False)
        try:
            coef = np.linalg.solve(A[idx], z[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ coef - z) < thr
        c = int(inl.sum())
        if c > best_count:
            best_inl, best_count = inl, c
    if best_inl is None or best_count < 100:
        return None
    coef, *_ = np.linalg.lstsq(A[best_inl], z[best_inl], rcond=None)
    return coef, float(best_inl.mean())


def plane_image(coef, h, w):
    """Evaluate the fitted plane on the full HxW grid."""
    uu, vv = np.meshgrid(np.arange(w) / float(w), np.arange(h) / float(h))
    return coef[0] * uu + coef[1] * vv + coef[2]


# --------------------------------------------------------------------------- residuals
def horizon_row(cy, f_px, pitch_deg=0.0):
    """Image row of the horizon for a camera pitched DOWN by pitch_deg (principal point row cy)."""
    return cy - f_px * np.tan(np.radians(pitch_deg))


def shift_from_horizon(coef, h, v_horizon_row):
    """Estimate the depth-shift t as the fitted plane evaluated on the horizon row (u = middle)."""
    return float(coef[0] * 0.5 + coef[1] * (v_horizon_row / float(h)) + coef[2])


def rho_map(depth, plane, t=0.0, eps=1e-6):
    """rho = (plane - depth) / (plane - t); NaN where the denominator is not positive."""
    den = plane - t
    out = np.full(depth.shape, np.nan, dtype=np.float64)
    ok = den > eps
    out[ok] = (plane[ok] - depth[ok]) / den[ok]
    return out


def delta_from_rho(rho, h_cam, rho_max=0.95):
    """Perpendicular pothole depth below the road: delta = h * rho / (1 - rho)."""
    r = np.clip(np.asarray(rho, dtype=np.float64), 0.0, rho_max)
    return h_cam * r / (1.0 - r)


def rho_stats(rho, mask):
    """Robust statistics of rho inside a bool mask (negative values are treated as 0 depression)."""
    vals = rho[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size < 10:
        return None
    pos = np.clip(vals, 0.0, None)
    return {
        "rho_mean": float(pos.mean()),
        "rho_p50": float(np.percentile(pos, 50)),
        "rho_p75": float(np.percentile(pos, 75)),
        "rho_p90": float(np.percentile(pos, 90)),
        "rho_max": float(pos.max()),
        "frac_positive": float((vals > 0).mean()),
        "n_pixels": int(vals.size),
    }


def frame_rho_stats(depth, masks, horizon_frac=None, road_top_frac=0.35, dilate=15, roi_frac=None):
    """
    Convenience wrapper used by the video / image pipelines.

    depth        : HxW relative inverse depth (larger = closer)
    masks        : list of HxW bool arrays (pothole masks)
    roi_frac     : (x0, y0, x1, y1) as fractions of the image: the ONLY region used to fit the road plane
                   (use it to leave out a wheel, a bonnet or the sky); overrides road_top_frac.
    horizon_frac : horizon row / image height. If given, the depth shift t is estimated from it;
                   otherwise t = 0 is assumed (rho is then a lower bound when the true t > 0).
    Returns a list (one dict or None per mask) with rho statistics plus 'plane_inliers' and 't'.
    """
    import cv2
    h, w = depth.shape
    union = np.zeros((h, w), np.uint8)
    for m in masks:
        union |= m.astype(np.uint8)
    k = max(3, int(dilate)) | 1
    excl = cv2.dilate(union, np.ones((k, k), np.uint8)).astype(bool)
    roi = np.zeros((h, w), bool)
    if roi_frac is not None:
        x0, y0, x1, y1 = roi_frac
        roi[int(h * y0):int(h * y1), int(w * x0):int(w * x1)] = True
    else:
        roi[int(h * road_top_frac):, :] = True
    fit = fit_plane_ransac(depth, exclude=excl, roi=roi)
    if fit is None:
        return [None] * len(masks)
    coef, inl = fit
    plane = plane_image(coef, h, w)
    t = shift_from_horizon(coef, h, horizon_frac * h) if horizon_frac is not None else 0.0
    rho = rho_map(depth, plane, t=t)
    out = []
    for m in masks:
        st = rho_stats(rho, m)
        if st is not None:
            st["plane_inliers"] = inl
            st["t"] = t
        out.append(st)
    return out


# --------------------------------------------------------------------------- metric area
def _normal_from_pitch(pitch_deg):
    th = np.radians(pitch_deg)
    return np.array([0.0, np.cos(th), np.sin(th)])  # unit vector from camera towards the road


def pixel_footprint(u, v, h_cam, f_px, cx, cy, pitch_deg=0.0):
    """
    Ground-plane area (m^2) covered by one pixel at (u, v):  dA = h^2 / (f^2 * (n . q)^3),
    with q = ((u-cx)/f, (v-cy)/f, 1) and n the road normal in camera coordinates.
    Returns NaN for pixels at or above the horizon.
    """
    n = _normal_from_pitch(pitch_deg)
    q = np.stack([(np.asarray(u) - cx) / f_px, (np.asarray(v) - cy) / f_px, np.ones_like(np.asarray(u), dtype=float)], axis=-1)
    nq = q @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        dA = (h_cam ** 2) / (f_px ** 2 * nq ** 3)
    return np.where(nq > 1e-6, dA, np.nan)


def ground_area(mask, h_cam, f_px, cx, cy, pitch_deg=0.0):
    """Metric area (m^2) of a pixel mask lying on the road plane, and its equivalent diameter (m)."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0.0, 0.0
    a = np.nansum(pixel_footprint(xs + 0.5, ys + 0.5, h_cam, f_px, cx, cy, pitch_deg))
    return float(a), float(2.0 * np.sqrt(a / np.pi))
