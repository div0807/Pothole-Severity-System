import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import score_tracks as sc


def test_scoring():
    gt = [("1", 100, 130), ("2", 200, 220), ("3", 400, 420)]
    tracks = [("a", 102, 119), ("b", 121, 128),      # pothole 1 split into two tracks
              ("c", 300, 310)]                       # matches nothing; pothole 2 and 3 are missed
    r = sc.score(gt, tracks, margin=5)
    assert r["found"] == 1 and abs(r["recall"] - 1 / 3) < 1e-9
    assert abs(r["precision"] - 2 / 3) < 1e-9 and r["fragmentation"] == 2.0
    assert r["missed"] == ["2", "3"] and r["false_tracks"] == ["c"] and r["count_error"] == 0


if __name__ == "__main__":
    test_scoring(); print("ok")
