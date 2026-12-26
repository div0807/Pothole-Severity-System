"""Tests for rgbd.py (depth-based measurement) and the camera-view thresholds in severity.py."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rgbd  # noqa: E402
import severity  # noqa: E402


def _scene(pit_mm=40.0, f=615.0, h_cam=800.0, tilt=0.15):
    """Depth (mm) of a tilted flat road seen by a pinhole camera, with a flat-bottomed pit of known depth."""
    H, W = 480, 640
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    q = np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones((H, W))], -1)
    n = np.array([0.0, np.sin(tilt), np.cos(tilt)])          # road normal (camera coordinates)
    z_road = h_cam / (q @ n)                                  # depth where each ray meets the road plane n.X = h
    mask = np.zeros((H, W), bool); mask[200:280, 280:380] = True
    z_pit = (h_cam + pit_mm) / (q @ n)                         # plane pit_mm farther along the normal
    z = np.where(mask, z_pit, z_road)
    return z, mask


def test_measured_depth_matches_known_pit():
    z, mask = _scene(pit_mm=40.0)
    m = rgbd.measure_potholes(z, [mask])[0]
    assert m is not None
    assert abs(m["depth_mm"] - 40.0) < 1.5, m
    assert abs(m["camera_height_mm"] - 800.0) < 5, m
    assert m["astm"] in ("L", "M")                            # 25-50 mm deep


def test_astm_table():
    assert rgbd.astm_severity(10, 600) == "L"                 # shallower than 13 mm
    assert rgbd.astm_severity(20, 150) == "L" and rgbd.astm_severity(20, 500) == "M"
    assert rgbd.astm_severity(40, 300) == "M" and rgbd.astm_severity(40, 600) == "H"
    assert rgbd.astm_severity(60, 150) == "M" and rgbd.astm_severity(60, 600) == "H"


def test_view_thresholds():
    assert severity.level_color(0.02, "road") == "yellow" and severity.level_color(0.02, "closeup") == "green"
    assert severity.level_color(0.15, "road") == "red" and severity.level_color(0.15, "closeup") == "yellow"
    assert severity.level_color(0.30, "closeup") == "red"
    assert severity.classify_severity(0.30, 0.1, "closeup")["color"] == "gray"


def test_severity_model_is_monotone_in_area():
    """With the other features fixed, a larger pothole must never get a lower level (shipped model)."""
    if not severity.MODEL_PATH.exists():
        print("skipped (no model file)"); return
    rank = {"green": 0, "yellow": 1, "red": 2}
    rng = np.random.default_rng(0)
    for _ in range(30):
        base = {"yc": rng.uniform(0.1, 0.9), "dark": rng.uniform(-0.05, 0.25), "tex": rng.uniform(0.5, 2.5)}
        levels = [rank[severity.classify_with_features(dict(base, log_area=float(np.log(a))), 0.9, a)["color"]]
                  for a in np.geomspace(0.001, 0.6, 30)]
        assert all(b >= a for a, b in zip(levels, levels[1:])), (base, levels)
    # the forest is used in the road view only; close-ups keep their own thresholds
    f = dict(log_area=float(np.log(0.05)), yc=0.5, dark=0.1, tex=1.0)
    assert "probs" in severity.classify_with_features(f, 0.9, 0.05, "road")
    assert "probs" not in severity.classify_with_features(f, 0.9, 0.05, "closeup")


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
