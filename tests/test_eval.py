import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pathlib import Path
from PIL import Image
import evaluate as ev


def test_iou_and_matching():
    assert abs(ev.iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50 / 150)) < 1e-9
    gt = [(1, 0, 0, 10, 10), (1, 50, 50, 70, 70), (0, 100, 100, 120, 120)]
    pred = [(1, 0.9, 1, 1, 10, 10),          # TP
            (1, 0.8, 200, 200, 220, 220),    # FP
            (0, 0.7, 100, 100, 120, 119),    # TP (other class)
            (1, 0.6, 0, 0, 10, 10)]          # duplicate of the first GT -> FP
    tp, fp, fn, per = ev.match_image(gt, pred, 0.5)
    assert (tp, fp, fn) == (2, 2, 1), (tp, fp, fn)
    assert per[1] == [1, 2, 1] and per[0] == [1, 0, 0]
    p, r, f1 = ev.precision_recall(tp, fp, fn)
    assert abs(p - 0.5) < 1e-9 and abs(r - 2 / 3) < 1e-9


def test_read_labels_boxes_and_polygons_and_paths():
    root = Path(tempfile.mkdtemp())
    (root / "test" / "images").mkdir(parents=True); (root / "test" / "labels").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(root / "test" / "images" / "a.jpg")
    (root / "test" / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4\n")
    img = root / "test" / "images" / "a.jpg"
    assert ev.label_path(img) == root / "test" / "labels" / "a.txt"
    gt = ev.read_gt_boxes(ev.label_path(img), 200, 100)
    assert gt[0] == (1, 80.0, 30.0, 120.0, 70.0)
    assert gt[1][0] == 2 and abs(gt[1][1] - 20) < 1e-9 and abs(gt[1][4] - 40) < 1e-9


def test_resolve_split_roboflow_relative_paths_and_txt_lists():
    root = Path(tempfile.mkdtemp())
    for s in ("train", "valid", "test"):
        (root / s / "images").mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(root / s / "images" / f"{s}1.jpg")
    # Roboflow style: yaml in the dataset root, paths written as ../x/images
    (root / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnc: 1\nnames: ['p']\n")
    assert [p.name for p in ev.resolve_split_images(root / "data.yaml", "test")] == ["test1.jpg"]
    # text list (as written by check_duplicates --write-clean)
    lst = root / "test_clean.txt"; lst.write_text(str((root / "test" / "images" / "test1.jpg").resolve()) + "\n")
    (root / "clean.yaml").write_text(f"path: {root.as_posix()}\ntrain: train/images\nval: valid/images\ntest: {lst.as_posix()}\nnc: 1\nnames: ['p']\n")
    assert [p.name for p in ev.resolve_split_images(root / "clean.yaml", "test")] == ["test1.jpg"]
    assert [p.name for p in ev.resolve_split_images(root / "clean.yaml", "val")] == ["valid1.jpg"]


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
