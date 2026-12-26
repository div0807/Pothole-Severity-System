"""
Score the pothole COUNT of a video run against a hand-made ground-truth list.

1. Watch the clip and write down, for every real pothole, the first and last frame in which it is visible:
       id,start_frame,end_frame
       1,105,135
       2,140,165
2. Run (after video_track.py has produced <clip>_tracks.csv):
       python tools/score_tracks.py --tracks results/video/clip_tracks.csv --gt clip_gt.csv

A confirmed track is matched to a ground-truth pothole when their frame ranges overlap (the ground-truth range is
widened by --margin frames on each side, because the tracker may start earlier or end later than you would).
Reported: recall (ground-truth potholes found), precision (confirmed tracks that match a real pothole),
fragmentation (average confirmed tracks per found pothole; 1.0 is ideal), and the count error.
Use --all-tracks to score every track, including the ones the persistence filter dropped.
"""
import argparse
import csv


def read_gt(path):
    return [(r["id"], int(r["start_frame"]), int(r["end_frame"])) for r in csv.DictReader(open(path))]


def read_tracks(path, confirmed_only=True):
    rows = []
    for r in csv.DictReader(open(path)):
        if confirmed_only and str(r.get("confirmed", "True")).lower() != "true":
            continue
        rows.append((r["track_id"], int(r["first_frame"]), int(r["last_frame"])))
    return rows


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def score(gt, tracks, margin=10):
    matches = {g[0]: [] for g in gt}
    track_ok = {t[0]: [] for t in tracks}
    for tid, t0, t1 in tracks:
        for gid, g0, g1 in gt:
            if overlap(t0, t1, g0 - margin, g1 + margin) > 0:
                matches[gid].append(tid); track_ok[tid].append(gid)
    found = [g for g, m in matches.items() if m]
    good_tracks = [t for t, m in track_ok.items() if m]
    n_gt, n_tr = len(gt), len(tracks)
    return {
        "ground_truth": n_gt, "tracks": n_tr, "found": len(found),
        "recall": len(found) / n_gt if n_gt else 0.0,
        "precision": len(good_tracks) / n_tr if n_tr else 0.0,
        "fragmentation": (sum(len(matches[g]) for g in found) / len(found)) if found else 0.0,
        "count_error": n_tr - n_gt,
        "missed": [g for g, m in matches.items() if not m],
        "false_tracks": [t for t, m in track_ok.items() if not m],
        "multi_track_potholes": {g: m for g, m in matches.items() if len(m) > 1},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--all-tracks", action="store_true")
    a = ap.parse_args()
    r = score(read_gt(a.gt), read_tracks(a.tracks, confirmed_only=not a.all_tracks), a.margin)
    print(f"Ground-truth potholes: {r['ground_truth']}   tracks scored: {r['tracks']}")
    print(f"Recall {r['recall']:.0%} ({r['found']}/{r['ground_truth']} found)   Precision {r['precision']:.0%}   "
          f"Fragmentation {r['fragmentation']:.2f}   Count error {r['count_error']:+d}")
    print("Missed potholes (ids):", r["missed"] or "none")
    print("Tracks that match no real pothole (ids):", r["false_tracks"] or "none")
    if r["multi_track_potholes"]:
        print("Potholes split over several tracks:", r["multi_track_potholes"])
