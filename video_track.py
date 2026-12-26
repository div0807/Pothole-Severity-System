"""
Pothole tracking on video: detect/segment -> track -> persistence filter -> one record per pothole.

  python video_track.py --weights runs/seg/pothole-seg/weights/best.pt --source clip.mp4
  python video_track.py --weights best.pt --source clip.mp4 --depth --horizon 0.45 --db data/potholes.db
  python video_track.py --weights best.pt --source clip.mp4 --gps-csv clip_gps.csv

What it does
  1. Ultralytics tracking (ByteTrack by default) gives each pothole an id that is kept across frames.
  2. Optional depth (--depth): every --depth-every frames, Depth Anything V2 Small + a RANSAC road plane give
     the relative residual rho inside every pothole mask (distance-independent, see geometry.py).
  3. tracks.TrackAggregator keeps only tracks seen in >= --min-hits frames and >= --min-persistence of the
     frames between first and last sighting (the persistence filter) and reports MEDIAN measurements over
     the most confident sightings, so the same pothole is counted once with a stable severity.
  4. Outputs (in --out): <name>_tracked.mp4, <name>_tracks.csv, <name>_summary.json, and optionally rows in
     the SQLite database used by the API.

Severity from a track: if rho thresholds are given and rho exists -> rho rules; otherwise the area rule in
severity.py (box/mask area grows as the camera approaches, so prefer rho once you have tuned thresholds
with depth_check_rho.py). All thresholds are heuristics until validated.

GPS (optional): --gps-csv with columns t,lat,lon (t = seconds from the start of the video).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import Observation, TrackAggregator, summarize  # noqa: E402
try:
    from severity import RARE_CLASS_MIN_CONF  # noqa: E402
except Exception:
    RARE_CLASS_MIN_CONF = 0.70

SEV_COLORS = {"green": (0, 200, 0), "yellow": (0, 215, 255), "red": (0, 0, 255), "gray": (160, 160, 160),
              "n/a": (200, 120, 0), "unconfirmed": (160, 160, 160), "unknown": (160, 160, 160)}


# ----------------------------------------------------------------------------- helpers (unit-tested)
def poly_area(poly):
    x, y = np.asarray(poly)[:, 0], np.asarray(poly)[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def polygon_to_mask(poly, h, w):
    import cv2
    m = np.zeros((h, w), np.uint8)
    pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def parse_roi(text):
    """'x0,y0,x1,y1' as fractions of the image -> tuple, or None."""
    if not text:
        return None
    v = [float(x) for x in text.split(",")]
    if len(v) != 4 or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
        raise SystemExit("--roi must be x0,y0,x1,y1 as fractions, e.g. 0,0.2,0.58,1")
    return tuple(v)


def load_gps(path):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows]); lat = np.array([float(r["lat"]) for r in rows]); lon = np.array([float(r["lon"]) for r in rows])
    o = np.argsort(t)
    return t[o], lat[o], lon[o]


def gps_at(gps, t):
    if gps is None:
        return None, None
    ts, lat, lon = gps
    return float(np.interp(t, ts, lat)), float(np.interp(t, ts, lon))


def severity_from_measurements(area_ratio, rho, conf, rho_yellow=None, rho_red=None, area_rule=None):
    """Return 'green' | 'yellow' | 'red' | 'gray'. rho rules are used only if thresholds were given and rho exists."""
    if conf is not None and conf < 0.25:
        return "gray"
    if rho is not None and rho_yellow is not None and rho_red is not None:
        return "red" if rho >= rho_red else "yellow" if rho >= rho_yellow else "green"
    if area_rule is not None:
        return area_rule(area_ratio, conf)
    return "red" if area_ratio >= 0.0734 else "yellow" if area_ratio >= 0.0077 else "green"


def project_area_rule():
    """Use the project's own severity.classify_severity if it can be imported."""
    try:
        from severity import classify_severity
    except Exception:
        return None
    return lambda ratio, conf: classify_severity(ratio, conf)["color"]


# ----------------------------------------------------------------------------- depth
class DepthRunner:
    def __init__(self, device, model_id="depth-anything/Depth-Anything-V2-Small-hf"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch, self.device = torch, device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        self.sign_samples = []
        self.diffs = []

    def __call__(self, bgr):
        import cv2
        from PIL import Image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model(**inputs).predicted_depth
        h, w = bgr.shape[:2]
        out = self.torch.nn.functional.interpolate(out.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
        d = out[0, 0].float().cpu().numpy()
        # Depth Anything returns larger = closer. On a normal road scene the bottom third should be closer than the top
        # third. One frame can be misleading (kerbs, walls, steep camera angles), so judge the median of the first 8 frames.
        return d

    def check_sign(self, d, roi=None):
        """Sanity check of the depth polarity (larger = closer): inside the road region the bottom third should be
        closer than the top third. Looks at the first 5 depth frames and prints one verdict."""
        if len(self.sign_samples) >= 5:
            return
        h, w = d.shape
        x0, y0, x1, y1 = roi if roi else (0.0, 0.0, 1.0, 1.0)
        sub = d[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
        hh = sub.shape[0]
        if hh < 6:
            return
        self.sign_samples.append(float(sub[2 * hh // 3:].mean() - sub[:hh // 3].mean()))
        if len(self.sign_samples) == 5:
            m = float(np.median(self.sign_samples))
            if m <= 0:
                print(f"WARNING: depth polarity check failed (bottom-minus-top depth in the road region = {m:+.3f}, expected > 0). "
                      "rho values may be wrong for this camera view.")
            else:
                print(f"Depth polarity check OK (bottom of the road region is closer: {m:+.3f}).")


# ----------------------------------------------------------------------------- main loop
def process(args):
    import cv2
    import torch
    from ultralytics import YOLO
    import geometry

    device = args.device if args.device else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.weights)
    names = model.names
    pothole_ids = {i for i, n in names.items() if "pothole" in str(n).lower()} or set(names.keys())
    depth = DepthRunner("cuda" if (device != "cpu" and torch.cuda.is_available()) else "cpu") if args.depth else None
    gps = load_gps(args.gps_csv) if args.gps_csv else None
    area_rule = project_area_rule()

    cap = cv2.VideoCapture(str(args.source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem
    writer = None
    agg = TrackAggregator(min_hits=args.min_hits, min_persistence=args.min_persistence, top_k=args.top_k,
                          strong_conf=getattr(args, "strong_conf", 0.8))
    roi = parse_roi(getattr(args, "roi", None))
    max_area = getattr(args, "max_area", 0.45)
    cls_of_track = {}
    n_frames, t0 = 0, time.perf_counter()

    stream = model.track(source=str(args.source), stream=True, tracker=args.tracker, conf=args.conf, imgsz=args.imgsz,
                         device=device, verbose=False)
    for fi, r in enumerate(stream):
        frame = r.orig_img.copy()
        h, w = frame.shape[:2]
        n_frames += 1
        if writer is None and getattr(args, "write_video", True):
            writer = cv2.VideoWriter(str(out_dir / f"{stem}_tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        boxes = r.boxes
        if boxes is not None and len(boxes):
            polys = r.masks.xy if r.masks is not None else None
            ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            areas, masks = [], []
            for i in range(len(boxes)):
                has_poly = polys is not None and len(polys[i]) >= 3
                bx1, by1, bx2, by2 = [float(v) for v in boxes.xyxy[i].cpu().tolist()]
                areas.append((poly_area(polys[i]) if has_poly else max(0.0, (bx2 - bx1) * (by2 - by1))) / (w * h))
                masks.append(polygon_to_mask(polys[i], h, w) if has_poly else None)
            keep = [i for i in range(len(boxes)) if areas[i] <= max_area    # drop absurdly large detections (wheel, shadow)
                    and (int(boxes.cls[i]) in pothole_ids or float(boxes.conf[i]) >= RARE_CLASS_MIN_CONF)]  # rare classes: confident only
            rho_by_det = {}
            if depth is not None and fi % args.depth_every == 0:
                idx = [i for i in keep if masks[i] is not None and int(boxes.cls[i]) in pothole_ids]
                if idx:
                    dmap = depth(frame)
                    depth.check_sign(dmap, roi)
                    stats = geometry.frame_rho_stats(dmap, [masks[i] for i in idx], horizon_frac=args.horizon, roi_frac=roi)
                    for i, st in zip(idx, stats):
                        if st is not None:
                            rho_by_det[i] = st["rho_p75"]
            lat, lon = gps_at(gps, fi / fps)
            for i in keep:
                c = int(boxes.cls[i]); conf = float(boxes.conf[i])
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].cpu().tolist()]
                area = areas[i]
                tid = ids[i]
                rho = rho_by_det.get(i)
                if tid is not None:
                    cls_of_track[tid] = c
                    agg.update(tid, Observation(fi, fi / fps, conf, c, area, rho, lat, lon))
                sev = severity_from_measurements(area, rho, conf, args.rho_yellow, args.rho_red, area_rule) if c in pothole_ids else "n/a"
                col = SEV_COLORS.get(sev, (160, 160, 160))
                if polys is not None and len(polys[i]) >= 3:
                    pts = np.asarray(polys[i], dtype=np.int32).reshape(-1, 1, 2)
                    overlay = frame.copy(); cv2.fillPoly(overlay, [pts], col)
                    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
                    cv2.polylines(frame, [pts], True, col, 2)
                else:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                label = f"#{tid if tid is not None else '?'} {names[c]} {conf:.2f}" + (f" rho {rho:.3f}" if rho is not None else "")
                cv2.putText(frame, label, (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(frame, label, (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if writer is not None:
            writer.write(frame)
        if args.max_frames and n_frames >= args.max_frames:
            break
    if writer is not None:
        writer.release()
    wall = time.perf_counter() - t0

    def sev_fn(t):
        if t.cls not in pothole_ids:
            return "n/a"
        area = t.area_ratio_max if getattr(args, "area_stat", "median") == "max" else t.area_ratio_median
        return severity_from_measurements(area, t.rho_median, t.mean_conf, args.rho_yellow, args.rho_red, area_rule)

    tracks = agg.finalize(sev_fn)
    rows = []
    for t in tracks:
        d = t.as_dict(); d["class_name"] = names[t.cls]; rows.append(d)
    csv_path = out_dir / f"{stem}_tracks.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summary = summarize([t for t in tracks if t.cls in pothole_ids])
    summary.update({"video": str(args.source), "frames": n_frames, "video_fps": fps,
                    "processing_fps": round(n_frames / wall, 2) if wall else None, "weights": str(args.weights),
                    "depth": bool(args.depth), "min_hits": args.min_hits, "min_persistence": args.min_persistence,
                    "conf": args.conf, "roi": getattr(args, "roi", None), "horizon": args.horizon, "area_stat": getattr(args, "area_stat", "median")})
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))

    if args.db:
        from api import db
        conn = db.init_db(args.db)
        rid = getattr(args, "run_id", None) or db.create_run(conn, args.run_name or stem, "video", source=str(args.source), model=str(args.weights))
        db.add_potholes(conn, rid, [dict(track_id=t.track_id, class_name=names[t.cls], severity=t.severity, confidence=t.mean_conf,
                                         area_ratio=(t.area_ratio_max if getattr(args, "area_stat", "median") == "max" else t.area_ratio_median), rho=t.rho_median, first_frame=t.first_frame,
                                         last_frame=t.last_frame, n_frames=t.n_frames, persistence=t.persistence,
                                         lat=t.lat, lon=t.lon) for t in tracks if t.confirmed and t.cls in pothole_ids])
        db.finish_run(conn, rid, n_frames=n_frames, fps=summary["processing_fps"])
        print(f"Saved run {rid} to {args.db}")

    print(json.dumps(summary, indent=2))
    print(f"Outputs in {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video file")
    ap.add_argument("--out", default="results/video")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--min-persistence", type=float, default=0.4)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--depth", action="store_true", help="compute the depth residual rho (slower)")
    ap.add_argument("--depth-every", type=int, default=5, help="run depth every N frames")
    ap.add_argument("--horizon", type=float, default=None, help="horizon row / image height (0.45 = 45%% from the top); enables the shift correction")
    ap.add_argument("--area-stat", default="median", choices=["median", "max"],
                    help="area used for the area-based severity: median of the best sightings, or the maximum (closest approach)")
    ap.add_argument("--roi", default=None, help="road region for the plane fit as x0,y0,x1,y1 fractions, e.g. 0,0.2,0.58,1 (leaves out a wheel or bonnet)")
    ap.add_argument("--max-area", type=float, default=0.45, help="ignore detections larger than this fraction of the frame")
    ap.add_argument("--strong-conf", type=float, default=0.8, help="a track with >= 2 sightings is confirmed if one sighting reaches this confidence")
    ap.add_argument("--rho-yellow", type=float, default=None)
    ap.add_argument("--rho-red", type=float, default=None)
    ap.add_argument("--gps-csv", default=None)
    ap.add_argument("--db", default=None, help="SQLite file used by the API (adds one row per confirmed pothole)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    process(ap.parse_args())


if __name__ == "__main__":
    main()
