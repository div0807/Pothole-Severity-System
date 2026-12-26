import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import video_track as vt


def test_poly_area_and_mask():
    sq = [(10, 10), (30, 10), (30, 20), (10, 20)]
    assert vt.poly_area(sq) == 200.0
    m = vt.polygon_to_mask(sq, 50, 50)
    assert 180 <= m.sum() <= 231 and m[15, 20] and not m[40, 40]


def test_gps_interpolation():
    p = os.path.join(tempfile.mkdtemp(), "g.csv")
    open(p, "w").write("t,lat,lon\n0,28.0,77.0\n10,28.1,77.2\n")
    g = vt.load_gps(p)
    lat, lon = vt.gps_at(g, 5.0)
    assert abs(lat - 28.05) < 1e-9 and abs(lon - 77.1) < 1e-9
    assert vt.gps_at(None, 1.0) == (None, None)


def test_severity_rules():
    f = vt.severity_from_measurements
    assert f(0.005, None, 0.9) == "green" and f(0.03, None, 0.9) == "yellow" and f(0.1, None, 0.9) == "red"
    assert f(0.3, None, 0.1) == "gray"                                  # low confidence
    assert f(0.01, 0.07, 0.9, 0.03, 0.06) == "red" and f(0.3, 0.01, 0.9, 0.03, 0.06) == "green"   # rho rules win
    assert f(0.3, 0.07, 0.9, None, None) == "red"                       # no thresholds -> area rule


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
