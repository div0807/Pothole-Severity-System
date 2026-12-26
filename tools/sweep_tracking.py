"""
Try several tracking settings on a clip with a ground-truth file and print a comparison table.

  python tools/sweep_tracking.py --weights runs/segment/runs/seg/seg-n-s0/weights/best.pt ^
         --source "path/to/your_video.mp4" --gt cityRoad_gt.csv

It runs video_track.py's pipeline once per combination of detection confidence, minimum hits and tracker
(no depth, no annotated video, nothing written to the database) and scores the CONFIRMED tracks against the
ground truth with tools/score_tracks.py. Takes a few minutes on a GPU. The table is saved to results/sweep_<clip>.csv.

Caution: with one clip and 5 potholes you are mostly diagnosing, not proving. Pick a setting that makes sense,
then confirm it on other clips before you quote it.
"""
import argparse
import contextlib
import csv
import io
import itertools
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import score_tracks as sc  # noqa: E402


def make_args(a, conf, min_hits, tracker, out):
    import argparse as ap
    return ap.Namespace(
        weights=a.weights, source=a.source, out=str(out), conf=conf, imgsz=640, device=None, tracker=tracker,
        min_hits=min_hits, min_persistence=a.min_persistence, top_k=5, depth=False, depth_every=5, horizon=None,
        area_stat="max", roi=None, max_area=a.max_area, strong_conf=a.strong_conf, rho_yellow=None, rho_red=None,
        gps_csv=None, db=None, run_name=None, max_frames=0, write_video=False, run_id=None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--confs", default="0.05,0.10,0.15,0.25")
    ap.add_argument("--min-hits", default="2,3")
    ap.add_argument("--trackers", default="bytetrack.yaml,botsort.yaml")
    ap.add_argument("--min-persistence", type=float, default=0.4)
    ap.add_argument("--strong-conf", type=float, default=0.8)
    ap.add_argument("--max-area", type=float, default=0.45)
    ap.add_argument("--margin", type=int, default=10)
    a = ap.parse_args()

    import video_track
    gt = sc.read_gt(a.gt)
    confs = [float(x) for x in a.confs.split(",")]
    hits = [int(x) for x in a.min_hits.split(",")]
    trackers = a.trackers.split(",")
    combos = list(itertools.product(confs, trackers, hits))
    rows = []
    for k, (conf, tracker, mh) in enumerate(combos, 1):
        tmp = Path(tempfile.mkdtemp())
        print(f"[{k}/{len(combos)}] conf={conf} tracker={tracker} min_hits={mh} ...", flush=True)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                video_track.process(make_args(a, conf, mh, tracker, tmp))
            csv_path = next(tmp.glob("*_tracks.csv"), None)
            tracks = sc.read_tracks(str(csv_path), confirmed_only=True) if csv_path else []
            r = sc.score(gt, tracks, a.margin)
            rows.append({"conf": conf, "tracker": tracker.replace(".yaml", ""), "min_hits": mh, "confirmed_tracks": r["tracks"],
                         "recall": round(r["recall"], 2), "precision": round(r["precision"], 2),
                         "fragmentation": round(r["fragmentation"], 2), "count_error": r["count_error"],
                         "missed": " ".join(r["missed"]) or "-"})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    rows.sort(key=lambda r: (-r["recall"], -r["precision"], r["fragmentation"]))
    cols = ["conf", "tracker", "min_hits", "confirmed_tracks", "recall", "precision", "fragmentation", "count_error", "missed"]
    print("\n" + "  ".join(f"{c:>16}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>16}" for c in cols))
    out = Path("results"); out.mkdir(exist_ok=True)
    path = out / f"sweep_{Path(a.source).stem}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nSaved {path}   (ground truth: {len(gt)} potholes)")


if __name__ == "__main__":
    main()
