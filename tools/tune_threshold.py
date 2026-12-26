"""
Choose the detection confidence threshold on the VALIDATION split and report it on the TEST split.

  python tools/tune_threshold.py --weights runs/segment/runs/seg/seg-n-s0/weights/best.pt

Predictions are made once at a low confidence and filtered offline, so every threshold is scored on identical
predictions. For each threshold it reports Pothole precision / recall / F1 (box IoU >= 0.5, same matching as
evaluate.py) and the number of Manhole / Unmarked Bump detections that match nothing. The chosen threshold is the
one with the best Pothole F1 on validation; the test numbers at that threshold are the honest estimate.
Writes results/threshold_<run>.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import label_path, match_image, precision_recall, read_gt_boxes, resolve_split_images  # noqa: E402

DATA = "datasets/pothole_seg_v14/dup_report/data_clean.yaml"


def predict_all(model, images, device):
    from PIL import Image
    out = []
    for img in images:
        with Image.open(img) as im:
            w, h = im.size
        gt = read_gt_boxes(label_path(img), w, h)
        r = model.predict(str(img), conf=0.05, imgsz=640, device=device, verbose=False)[0]
        pred = [(int(b.cls[0]), float(b.conf[0]), *b.xyxy[0].cpu().tolist()) for b in r.boxes]
        out.append((gt, pred))
    return out


def score(cache, thr, class_thr=None):
    """Per-class [tp, fp, fn] over all images at threshold thr (class_thr overrides it per class)."""
    tot = {}
    for gt, pred in cache:
        keep = [p for p in pred if p[1] >= (class_thr or {}).get(p[0], thr)]
        _, _, _, per = match_image(gt, keep)
        for c, v in per.items():
            acc = tot.setdefault(c, [0, 0, 0])
            for k in range(3):
                acc[k] += v[k]
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    device = a.device or (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(a.weights)
    names = model.names
    pot = next(i for i, n in names.items() if "pothole" in n.lower())
    others = [i for i in names if i != pot]
    caches = {s: predict_all(model, resolve_split_images(a.data, s), device) for s in ("val", "test")}

    thrs = [round(0.10 + 0.05 * k, 2) for k in range(15)]          # 0.10 ... 0.80
    rows = []
    for t in thrs:
        row = {"conf": t}
        for s, cache in caches.items():
            tot = score(cache, t)
            tp, fp, fn = tot.get(pot, [0, 0, 0])
            p, r, f1 = precision_recall(tp, fp, fn)
            row.update({f"{s}_P": round(p, 3), f"{s}_R": round(r, 3), f"{s}_F1": round(f1, 3),
                        f"{s}_other_FP": sum(tot.get(c, [0, 0, 0])[1] for c in others)})
        rows.append(row)
    best = max(rows, key=lambda r: r["val_F1"])
    run = Path(a.weights).parent.parent.name
    out = Path("results") / f"threshold_{run}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'conf':>5} | val P   R     F1    other-FP | test P   R     F1    other-FP")
    for r in rows:
        mark = "  <- best on val" if r is best else ""
        print(f"{r['conf']:>5} | {r['val_P']:.3f} {r['val_R']:.3f} {r['val_F1']:.3f} {r['val_other_FP']:>4}     | "
              f"{r['test_P']:.3f} {r['test_R']:.3f} {r['test_F1']:.3f} {r['test_other_FP']:>4}{mark}")
    # stricter threshold only for the rare classes (Manhole, Unmarked Bump)
    for ot in (0.5, 0.7):
        ct = {c: ot for c in others}
        tot = score(caches["test"], best["conf"], ct)
        print(f"test at conf {best['conf']} with {ot} for rare classes: other-class false positives "
              f"{sum(tot.get(c, [0, 0, 0])[1] for c in others)}, missed rare objects {sum(tot.get(c, [0, 0, 0])[2] for c in others)}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
