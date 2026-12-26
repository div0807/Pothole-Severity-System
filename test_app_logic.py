import os, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import app_logic as L


class T:                      # tensor-like
    def __init__(self, a): self.a = np.array(a)
    def cpu(self): return self
    def numpy(self): return self.a
    def __len__(self): return len(self.a)


class FakeBoxes:
    def __init__(self, xyxy, conf, cls): self.xyxy, self.conf, self.cls = T(xyxy), T(conf), T(cls)
    def __len__(self): return len(self.xyxy.a)


class FakeMasks:
    def __init__(self, xy): self.xy = xy


class FakeResult:
    def __init__(self, boxes, masks=None): self.boxes, self.masks = boxes, masks


NAMES = {0: "Manhole", 1: "Pothole", 2: "Unmarked Bump"}


def make_result():
    big = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], float)      # 90000 px of 640x480 = 29 % -> red
    small = np.array([[10, 10], [60, 10], [60, 50], [10, 50]], float)             # 2000 px -> green
    man = np.array([[300, 300], [340, 300], [340, 340], [300, 340]], float)
    boxes = FakeBoxes([[100, 100, 500, 400], [10, 10, 60, 50], [300, 300, 340, 340]], [0.9, 0.6, 0.8], [1, 1, 0])
    return FakeResult(boxes, FakeMasks([big, small, man]))


def test_detections_severity_and_summary():
    dets = L.detections_from_result(make_result(), NAMES, 640, 480)
    assert [d["severity"] for d in dets] == ["red", "green", "n/a"]               # the manhole is not rated
    assert abs(dets[0]["area_ratio"] - 120000 / (640 * 480)) < 1e-6 or dets[0]["area_ratio"] > 0.25
    s = L.summarize(dets, 640, 480)
    assert s["potholes"] == 2 and s["by_severity"] == {"red": 1, "green": 1} and s["by_class"]["Manhole"] == 1
    assert 30 < s["coverage_pct"] < 45
    rows = L.detection_rows(dets)
    assert rows[0]["class"] == "Pothole" and "High" in rows[0]["risk"]


def test_empty_and_drawing():
    empty = FakeResult(FakeBoxes(np.zeros((0, 4)), [], []), None)
    assert L.detections_from_result(empty, NAMES, 64, 64) == []
    dets = L.detections_from_result(make_result(), NAMES, 640, 480)
    img = np.zeros((480, 640, 3), np.uint8)
    out = L.draw_detections(img, dets)
    assert out.shape == img.shape and out.sum() > 0 and img.sum() == 0             # input is not modified


def test_depth_residual_fills_rho():
    dets = L.detections_from_result(make_result(), NAMES, 640, 480)
    vv, uu = np.mgrid[0:480, 0:640].astype(float)
    depth = 0.002 * vv + 0.0005 * uu + 1.0                                          # a plane
    L.add_depth_residual(dets, depth)
    assert dets[0]["rho"] is not None and abs(dets[0]["rho"]) < 1e-6                # no dip in a pure plane
    assert dets[2]["rho"] is None                                                   # manhole untouched
    assert L.depth_colormap(depth).shape == (480, 640, 3)


def test_find_default_weights():
    root = tempfile.mkdtemp()
    a = os.path.join(root, "runs", "x", "weights"); b = os.path.join(root, "runs", "y", "weights")
    os.makedirs(a); os.makedirs(b)
    open(os.path.join(a, "best.pt"), "w").write("a"); time.sleep(0.05); open(os.path.join(b, "best.pt"), "w").write("b")
    assert L.find_default_weights(root).endswith(os.path.join("y", "weights", "best.pt"))
    assert L.find_default_weights(tempfile.mkdtemp()) == ""


def test_browser_playable_reencode():
    import cv2
    d = tempfile.mkdtemp(); src = os.path.join(d, "a.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(10): w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.release()
    out = L.make_browser_playable(src)
    assert os.path.exists(out)
    if out != src:                                                                  # ffmpeg available: must be H.264
        cap = cv2.VideoCapture(out); assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 9


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
