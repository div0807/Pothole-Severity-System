"""
Severity threshold check.

Step 1:  python severity_check.py prepare --n 80
         Copies a random sample of test images into severity_eval/unsorted/.
Step 2:  Drag every image from unsorted/ into severity_eval/green, yellow or red
         (images with no visible pothole, or ones you cannot judge, go into skip/).
Step 3:  python severity_check.py score
         Runs the model, compares its colour with yours, prints a confusion
         matrix, accuracy, macro-F1, and suggests better area-ratio thresholds.

Labelling rubric (judge the WORST pothole in the image, as a driver would):
  green  = minor or shallow, no need to react
  yellow = noticeable, slow down / steer around if easy
  red    = large or deep, could damage the vehicle, must avoid
Label from how the pothole looks, not from how big the box is, so the check
is not circular.
"""
import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

EVAL_DIR = Path("severity_eval")
LEVELS = ["green", "yellow", "red"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_TEST_DIR = "pothole_dataset_new/test/images"
DEFAULT_WEIGHTS = "runs/detect/runs/pothole/detection-3/weights/best.pt"
CONF = 0.25  # same default as the app


def images_in(folder):
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in IMG_EXT)


def level_from_ratio(ratio, t_yellow, t_red):
    if ratio >= t_red:
        return "red"
    if ratio >= t_yellow:
        return "yellow"
    return "green"


def macro_f1(true, pred):
    """Macro F1 over green/yellow/red. A 'none' prediction counts as a miss."""
    scores = []
    for c in LEVELS:
        tp = sum(1 for t, p in zip(true, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(true, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(true, pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def accuracy(true, pred):
    return sum(t == p for t, p in zip(true, pred)) / len(true) if true else 0.0


def grid_search(rows):
    """rows: list of (true_label, max_ratio). Returns (best_macro_f1, t_yellow, t_red)."""
    best = (-1.0, None, None)
    for ty in [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08]:
        for tr in [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]:
            if tr <= ty:
                continue
            true = [t for t, _ in rows]
            pred = [level_from_ratio(r, ty, tr) for _, r in rows]
            f1 = macro_f1(true, pred)
            if f1 > best[0]:
                best = (f1, ty, tr)
    return best


def print_confusion(true, pred):
    cols = LEVELS + ["none"]
    print("\nConfusion matrix (rows = your label, columns = app output)")
    print(f"{'':>8}" + "".join(f"{c:>8}" for c in cols))
    for r in LEVELS:
        print(f"{r:>8}" + "".join(f"{sum(1 for t, p in zip(true, pred) if t == r and p == c):>8}" for c in cols))


def prepare(args):
    test_dir = Path(args.test_dir)
    if not test_dir.exists():
        sys.exit(f"Test image folder not found: {test_dir}  (use --test-dir)")
    if EVAL_DIR.exists():
        sys.exit(f"{EVAL_DIR}/ already exists. Delete it first if you want a fresh sample.")
    imgs = images_in(test_dir)
    random.seed(42)
    sample = random.sample(imgs, min(args.n, len(imgs)))
    for sub in ["unsorted"] + LEVELS + ["skip"]:
        (EVAL_DIR / sub).mkdir(parents=True)
    for p in sample:
        shutil.copy2(p, EVAL_DIR / "unsorted" / p.name)
    print(f"Copied {len(sample)} images to {EVAL_DIR / 'unsorted'}")
    print("Now drag each one into green/, yellow/, red/ or skip/ (see the rubric at the top of this file).")


def score(args):
    from ultralytics import YOLO
    import severity  # the project's own classify_severity

    if not Path(args.weights).exists():
        sys.exit(f"Weights not found: {args.weights}")
    labelled = [(p, lvl) for lvl in LEVELS for p in images_in(EVAL_DIR / lvl)]
    if len(labelled) < 20:
        sys.exit(f"Only {len(labelled)} labelled images found. Label at least 50 before scoring.")
    left = len(images_in(EVAL_DIR / "unsorted"))
    if left:
        print(f"Note: {left} images are still in unsorted/ and are ignored.")

    model = YOLO(args.weights)
    results = []  # (path, true, max_ratio or None, pred_current)
    for p, lvl in labelled:
        r = model.predict(str(p), conf=CONF, imgsz=640, verbose=False)[0]
        h, w = r.orig_shape
        best_ratio, best_conf = None, None
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            ratio = max(0, (x2 - x1) * (y2 - y1)) / (w * h)
            if best_ratio is None or ratio > best_ratio:
                best_ratio, best_conf = ratio, float(box.conf[0].cpu())
        if best_ratio is None:
            pred = "none"
        else:
            pred = severity.classify_severity(best_ratio, best_conf)["color"]
        results.append((p.name, lvl, best_ratio, pred))

    with open(EVAL_DIR / "results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "your_label", "max_box_area_ratio", "app_output"])
        wr.writerows(results)

    true = [r[1] for r in results]
    pred = [r[3] for r in results]
    print(f"\nLabelled images scored: {len(results)}")
    print("Your label counts:", {c: true.count(c) for c in LEVELS})
    print_confusion(true, pred)
    print(f"\nCURRENT thresholds (yellow >= 0.025, red >= 0.08):")
    print(f"  accuracy = {accuracy(true, pred):.3f}   macro-F1 = {macro_f1(true, pred):.3f}")
    print(f"  images with no detection: {pred.count('none')} (threshold changes cannot fix these)")

    # Threshold tuning only makes sense on images where something was detected.
    det = [(t, r) for _, t, r, _ in results if r is not None]
    if len(det) < 20:
        print("\nToo few detected images to tune thresholds.")
        return
    f1_all, ty, tr = grid_search(det)
    print(f"\nBest thresholds on all {len(det)} detected images: yellow >= {ty}, red >= {tr}  (macro-F1 {f1_all:.3f})")

    # Honest check: tune on one half, evaluate on the other half.
    random.seed(0)
    shuffled = det[:]
    random.shuffle(shuffled)
    half = len(shuffled) // 2
    a, b = shuffled[:half], shuffled[half:]
    _, ty_a, tr_a = grid_search(a)
    tb = [t for t, _ in b]
    f1_tuned = macro_f1(tb, [level_from_ratio(r, ty_a, tr_a) for _, r in b])
    f1_cur = macro_f1(tb, [level_from_ratio(r, 0.025, 0.08) for _, r in b])
    print(f"Hold-out check: tuned on {len(a)} images ({ty_a}, {tr_a}), tested on {len(b)} others:")
    print(f"  tuned macro-F1 = {f1_tuned:.3f}   current-threshold macro-F1 = {f1_cur:.3f}")
    print("Only change severity.py if the tuned value beats the current one on the hold-out half.")
    print(f"Per-image details saved to {EVAL_DIR / 'results.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--n", type=int, default=80)
    p1.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    p2 = sub.add_parser("score")
    p2.add_argument("--weights", default=DEFAULT_WEIGHTS)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else score(a)
