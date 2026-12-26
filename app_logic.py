"""Logic used by the Streamlit app (kept out of app.py so it can be tested without a browser)."""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from severity import RARE_CLASS_MIN_CONF
except Exception:
    RARE_CLASS_MIN_CONF = 0.70

SEV_LABEL = {"green": "Lower estimated risk", "yellow": "Moderate estimated risk", "red": "High estimated risk",
             "gray": "Uncertain detection", "n/a": "Not a pothole"}
SEV_RGB = {"green": (0, 200, 0), "yellow": (255, 200, 0), "red": (230, 0, 0), "gray": (150, 150, 150), "n/a": (60, 120, 255)}
SEV_EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴", "gray": "⚪", "n/a": "🔷"}


def find_default_weights(root="."):
    """Newest best.pt under runs/ (any depth), as a string, or ''."""
    cands = list(Path(root, "runs").rglob("best.pt")) if Path(root, "runs").exists() else []
    return str(max(cands, key=lambda p: p.stat().st_mtime)) if cands else ""


def severity_info(area_ratio, confidence, view="road"):
    """Use the project's own severity.classify_severity if it exists, otherwise the same default thresholds."""
    try:
        from severity import classify_severity
        r = classify_severity(area_ratio, confidence, view)
        return {"color": r["color"], "level": r["level"], "message": r["message"]}
    except Exception:
        if confidence < 0.25:
            return {"color": "gray", "level": SEV_LABEL["gray"], "message": "Detection confidence is low; review the image."}
        color = "red" if area_ratio >= 0.0734 else "yellow" if area_ratio >= 0.0077 else "green"
        return {"color": color, "level": SEV_LABEL[color], "message": ""}


def poly_area(poly):
    p = np.asarray(poly, dtype=float)
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))))


def detections_from_result(r, names, w, h, view="road"):
    """Ultralytics Results -> list of plain dicts (class, confidence, bbox, area_ratio, severity, polygon)."""
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    xyxy = r.boxes.xyxy.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    polys = r.masks.xy if getattr(r, "masks", None) is not None else None
    pothole_ids = {i for i, n in names.items() if "pothole" in str(n).lower()} or set(names.keys())
    gray = _gray_of(r) if view == "road" else None
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
        poly = polys[i] if polys is not None and len(polys[i]) >= 3 else None
        area = (poly_area(poly) if poly is not None else max(0.0, (x2 - x1) * (y2 - y1))) / float(w * h)
        c = int(cls[i])
        if c not in pothole_ids and float(conf[i]) < RARE_CLASS_MIN_CONF:
            continue                       # rare classes are unreliable at low confidence
        if c in pothole_ids:
            info = _feature_severity(gray, poly, (x1, y1, x2, y2), float(conf[i]), area, view) if gray is not None else None
            info = info or severity_info(area, float(conf[i]), view)
            sev = info["color"]; message = info["message"]
        else:
            sev, message, info = "n/a", "Detected object is not a pothole.", {}
        out.append({"class_name": str(names[c]), "confidence": float(conf[i]), "bbox": [x1, y1, x2, y2],
                    "area_ratio": float(area), "severity": sev, "message": message, "polygon": poly, "rho": None,
                    "measured": None, "probs": info.get("probs")})
    return out


def _gray_of(r):
    """Grey-level copy of the image the model saw (Ultralytics keeps it as BGR in r.orig_img)."""
    try:
        import cv2
        return cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY).astype(float)
    except Exception:
        return None


def _feature_severity(gray, poly, bbox, confidence, area, view):
    """Random-forest severity from the pothole's features (severity.classify_with_features); None on any problem."""
    try:
        import cv2
        from severity import classify_with_features, pothole_features
        h, w = gray.shape
        m = np.zeros((h, w), np.uint8)
        if poly is not None:
            cv2.fillPoly(m, [np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)], 1)
        else:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            m[max(0, y1):y2, max(0, x1):x2] = 1
        feats = pothole_features(gray, m.astype(bool), bbox, confidence, area)
        r = classify_with_features(feats, confidence, area, view)
        return {"color": r["color"], "level": r["level"], "message": r["message"], "probs": r.get("probs")}
    except Exception:
        return None


def draw_detections(rgb, dets, alpha=0.4):
    """Coloured mask (or box) + label for every detection. rgb: HxWx3 uint8. Returns a new RGB array."""
    import cv2
    img = rgb.copy()
    for k, d in enumerate(dets, 1):
        col = SEV_RGB.get(d["severity"], (150, 150, 150))
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        if d["polygon"] is not None:
            pts = np.asarray(d["polygon"], dtype=np.int32).reshape(-1, 1, 2)
            overlay = img.copy(); cv2.fillPoly(overlay, [pts], col)
            img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
            cv2.polylines(img, [pts], True, col, 2)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        label = f"{k} {d['class_name']} {d['confidence']:.2f}"
        cv2.putText(img, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def apply_depth_measurements(dets, depth_mm, focal_px=615.0):
    """If an aligned depth map (mm) is supplied, measure every pothole with a mask (rgbd.py) and replace its
    size-based colour by the ASTM severity from the measured depth and diameter. Returns the number measured."""
    import cv2
    import rgbd
    h, w = depth_mm.shape
    idx = [i for i, d in enumerate(dets) if d["severity"] not in ("n/a", "gray") and d["polygon"] is not None]
    masks = []
    for i in idx:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.asarray(dets[i]["polygon"], dtype=np.int32).reshape(-1, 1, 2)], 1)
        masks.append(m.astype(bool))
    done = 0
    for i, meas in zip(idx, rgbd.measure_potholes(depth_mm, masks, focal_px) if idx else []):
        if meas is None:
            continue
        dets[i]["measured"] = meas
        color = rgbd.ASTM_COLOR[meas["astm"]]
        dets[i]["severity"] = color
        dets[i]["message"] = (f"Measured from depth: {meas['depth_mm']:.0f} mm deep, {meas['diameter_mm']} mm across "
                              f"(ASTM {meas['astm']}).")
        done += 1
    return done


def detection_rows(dets):
    rows = []
    for k, d in enumerate(dets, 1):
        rows.append({"#": k, "class": d["class_name"], "confidence": round(d["confidence"], 3),
                     "area (% of image)": round(100 * d["area_ratio"], 2),
                     "risk": f"{SEV_EMOJI.get(d['severity'], '')} {SEV_LABEL.get(d['severity'], d['severity'])}",
                     "relative depth residual (experimental)": None if d.get("rho") is None else round(d["rho"], 4)})
        meas = d.get("measured")
        if meas:
            rows[-1].update({"measured depth (mm)": meas["depth_mm"], "diameter (mm)": meas["diameter_mm"],
                             "ASTM severity": meas["astm"]})
    if not any(d.get("measured") for d in dets):
        return rows
    for r in rows:                       # same columns in every row so the table lines up
        r.setdefault("measured depth (mm)", None); r.setdefault("diameter (mm)", None); r.setdefault("ASTM severity", None)
    return rows


def summarize(dets, w, h):
    """Counts and the share of the image covered by potholes (union of masks, so overlaps are not counted twice)."""
    import cv2
    pothole = [d for d in dets if d["severity"] != "n/a"]
    by_sev = {}
    for d in pothole:
        by_sev[d["severity"]] = by_sev.get(d["severity"], 0) + 1
    by_class = {}
    for d in dets:
        by_class[d["class_name"]] = by_class.get(d["class_name"], 0) + 1
    cover = np.zeros((h, w), np.uint8)
    for d in pothole:
        if d["polygon"] is not None:
            pts = np.asarray(d["polygon"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(cover, [pts], 1)
        else:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            cover[max(0, y1):y2, max(0, x1):x2] = 1
    return {"potholes": len(pothole), "by_severity": by_sev, "by_class": by_class, "coverage_pct": round(100.0 * cover.mean(), 2)}


def add_depth_residual(dets, depth_map, horizon_frac=None):
    """Experimental: fill d['rho'] (75th percentile of the relative depth residual) for pothole detections that have masks."""
    import geometry
    h, w = depth_map.shape
    idx = [i for i, d in enumerate(dets) if d["severity"] != "n/a" and d["polygon"] is not None]
    if not idx:
        return dets
    import cv2
    masks = []
    for i in idx:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.asarray(dets[i]["polygon"], dtype=np.int32).reshape(-1, 1, 2)], 1)
        masks.append(m.astype(bool))
    for i, st in zip(idx, geometry.frame_rho_stats(depth_map, masks, horizon_frac=horizon_frac)):
        dets[i]["rho"] = None if st is None else st["rho_p75"]
    return dets


def depth_colormap(depth_map):
    import cv2
    d8 = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(d8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def make_browser_playable(src, dst=None):
    """OpenCV writes MPEG-4 Part 2 (mp4v) which most browsers cannot play. Re-encode to H.264 with the ffmpeg binary
    bundled in `imageio-ffmpeg`. Returns the path to play (the original if re-encoding is not possible)."""
    src = Path(src)
    dst = Path(dst) if dst else src.with_name(src.stem + "_h264.mp4")
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        r = subprocess.run([exe, "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)],
                           capture_output=True, timeout=600)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return str(dst)
    except Exception:
        pass
    return str(src)
