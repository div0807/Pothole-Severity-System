"""
Evaluation for the pothole detector / segmenter (replaces the old evaluate.py).

What changed and why
  * mAP is computed with the framework's DEFAULT confidence (0.001). The old script passed conf=0.25,
    which cuts the precision-recall curve and under-reports mAP (that is why the README showed
    mAP50 0.741 while the standard protocol gives about 0.80 on the same weights).
  * Precision / recall at the confidence the APP actually uses (default 0.25) are computed separately
    from the raw predictions, so you can quote an operating point honestly.
  * Per-class table, and inference speed (pre-process / inference / post-process, ms per image).
  * Works with a plain data.yaml OR the leak-free data_clean.yaml written by tools/check_duplicates.py.

Usage
  python evaluate.py --weights runs/seg/pothole-seg/weights/best.pt --data pothole_seg_v14/data.yaml
  python evaluate.py --weights best.pt --data data_clean.yaml --split test --device cpu --task segment
  python evaluate.py --weights runs/detect/runs/pothole/detection-3/weights/best.pt --data data.yaml --task detect
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- dataset helpers
def resolve_split_images(data_yaml, split):
    """Return the list of image paths of a split. Handles folders, .txt lists and Roboflow's '../x/images'."""
    import yaml
    ypath = Path(data_yaml).resolve()
    cfg = yaml.safe_load(ypath.read_text())
    entry = cfg.get(split)
    if entry is None:
        raise KeyError(f"'{split}' not found in {data_yaml}")
    entries = entry if isinstance(entry, list) else [entry]
    base = Path(cfg["path"]) if cfg.get("path") else ypath.parent
    if not base.is_absolute():
        base = (ypath.parent / base).resolve()
    out = []
    for e in entries:
        e = Path(e)
        cands = [e] if e.is_absolute() else [base / e, ypath.parent / e, (base / e).resolve(), (ypath.parent / e).resolve()]
        es = str(e).replace("\\", "/")
        if not e.is_absolute() and es.startswith("../"):      # Roboflow quirk, same fallback as Ultralytics
            stripped = Path(es[3:])
            cands += [base / stripped, ypath.parent / stripped]
        found = next((c for c in cands if c.exists()), None)
        if found is None:
            raise FileNotFoundError(f"cannot find '{e}' (tried: {[str(c) for c in cands]})")
        if found.is_file() and found.suffix == ".txt":
            out += [Path(line.strip()) for line in found.read_text().splitlines() if line.strip()]
        else:
            out += sorted(p for p in found.rglob("*") if p.suffix.lower() in IMG_EXT)
    return out


def label_path(img_path):
    p = Path(img_path)
    parts = list(p.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        return Path(*parts).with_suffix(".txt")
    return p.with_suffix(".txt")


def read_gt_boxes(lbl_path, w, h):
    """YOLO label file (boxes OR polygons) -> list of (cls, x1, y1, x2, y2) in pixels."""
    out = []
    if not Path(lbl_path).exists():
        return out
    for line in Path(lbl_path).read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        v = list(map(float, p[1:]))
        if len(v) == 4:                       # cx cy w h
            cx, cy, bw, bh = v
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        else:                                 # polygon x1 y1 x2 y2 ...
            xs, ys = v[0::2], v[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        out.append((c, x1 * w, y1 * h, x2 * w, y2 * h))
    return out


# ----------------------------------------------------------------------------- matching / P-R
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_image(gt, pred, iou_thr=0.5):
    """
    gt   : list of (cls, x1, y1, x2, y2)
    pred : list of (cls, conf, x1, y1, x2, y2)
    Greedy matching by descending confidence, same class, IoU >= iou_thr, one GT per prediction.
    Returns (tp, fp, fn) and per-class counts {cls: [tp, fp, fn]}.
    """
    used = set()
    per = {}
    tp = fp = 0
    for c, conf, *box in sorted(pred, key=lambda p: -p[1]):
        best, best_j = 0.0, None
        for j, g in enumerate(gt):
            if j in used or g[0] != c:
                continue
            v = iou(box, g[1:])
            if v > best:
                best, best_j = v, j
        rec = per.setdefault(c, [0, 0, 0])
        if best_j is not None and best >= iou_thr:
            used.add(best_j); tp += 1; rec[0] += 1
        else:
            fp += 1; rec[1] += 1
    fn = len(gt) - len(used)
    for j, g in enumerate(gt):
        if j not in used:
            per.setdefault(g[0], [0, 0, 0])[2] += 1
    return tp, fp, fn, per


def precision_recall(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def operating_point(model, images, conf, imgsz, device, iou_thr=0.5, names=None):
    """Precision / recall / F1 at a fixed confidence, from raw predictions (box IoU)."""
    from PIL import Image
    TP = FP = FN = 0
    per_total = {}
    for img in images:
        with Image.open(img) as im:
            w, h = im.size
        gt = read_gt_boxes(label_path(img), w, h)
        r = model.predict(str(img), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        pred = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().tolist()
            pred.append((int(b.cls[0]), float(b.conf[0]), x1, y1, x2, y2))
        tp, fp, fn, per = match_image(gt, pred, iou_thr)
        TP += tp; FP += fp; FN += fn
        for c, v in per.items():
            acc = per_total.setdefault(c, [0, 0, 0])
            for k in range(3):
                acc[k] += v[k]
    p, r, f1 = precision_recall(TP, FP, FN)
    res = {"conf": conf, "iou": iou_thr, "precision": p, "recall": r, "f1": f1, "tp": TP, "fp": FP, "fn": FN, "per_class": {}}
    for c, (tp, fp, fn) in sorted(per_total.items()):
        pc, rc, fc = precision_recall(tp, fp, fn)
        res["per_class"][(names or {}).get(c, str(c))] = {"precision": pc, "recall": rc, "f1": fc, "tp": tp, "fp": fp, "fn": fn}
    return res


# ----------------------------------------------------------------------------- speed
def measure_speed(model, images, imgsz, device, n=60, warmup=5):
    imgs = [str(p) for p in images[:max(n, 1)]]
    for p in imgs[:warmup]:
        model.predict(p, imgsz=imgsz, device=device, verbose=False)
    pre = inf = post = 0.0
    t0 = time.perf_counter()
    for p in imgs:
        r = model.predict(p, imgsz=imgsz, device=device, verbose=False)[0]
        pre += r.speed["preprocess"]; inf += r.speed["inference"]; post += r.speed["postprocess"]
    wall = (time.perf_counter() - t0) / len(imgs) * 1000
    k = len(imgs)
    total = (pre + inf + post) / k
    return {"images": k, "preprocess_ms": pre / k, "inference_ms": inf / k, "postprocess_ms": post / k,
            "total_ms": total, "wall_ms_per_image": wall, "fps": 1000.0 / total if total else None}


# ----------------------------------------------------------------------------- main
def per_class_table(metrics_part, names):
    rows = {}
    try:
        for i, ci in enumerate(metrics_part.ap_class_index):
            p, r, ap50, ap = metrics_part.class_result(i)
            rows[names[int(ci)]] = {"precision": float(p), "recall": float(r), "ap50": float(ap50), "ap50_95": float(ap)}
    except Exception as e:  # API differences between versions
        rows["_error"] = str(e)
    return rows


def evaluate_model(weights, data, split="test", task="segment", imgsz=640, device=None, op_conf=0.25,
                   speed=True, map_eval=True):
    """Run the whole evaluation and return one dict. Used by the command line below and by make_results.py."""
    import torch
    from ultralytics import YOLO
    device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights))
    names = model.names
    images = resolve_split_images(data, split)
    result = {"weights": str(weights), "data": str(data), "split": split, "device": str(device), "imgsz": imgsz,
              "n_images": len(images)}
    if map_eval:
        # 1) standard mAP protocol (default confidence, NOT 0.25)
        m = model.val(data=str(data), split=split, imgsz=imgsz, device=device, plots=True, verbose=False)
        result["box"] = {"precision_at_max_f1": float(m.box.mp), "recall_at_max_f1": float(m.box.mr),
                         "map50": float(m.box.map50), "map50_95": float(m.box.map), "per_class": per_class_table(m.box, names)}
        if task == "segment" and hasattr(m, "seg"):
            result["mask"] = {"precision_at_max_f1": float(m.seg.mp), "recall_at_max_f1": float(m.seg.mr),
                              "map50": float(m.seg.map50), "map50_95": float(m.seg.map), "per_class": per_class_table(m.seg, names)}
        # 2) operating point at the app's confidence
        result["operating_point"] = operating_point(model, images, op_conf, imgsz, device, names=names)
    # 3) speed
    if speed:
        result["speed"] = measure_speed(model, images, imgsz, device)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--task", default="segment", choices=["detect", "segment"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="'cpu', '0', ... (default: GPU if available)")
    ap.add_argument("--op-conf", type=float, default=0.25, help="confidence of the operating point (the app's threshold)")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    result = evaluate_model(a.weights, a.data, a.split, a.task, a.imgsz, a.device, a.op_conf, speed=not a.no_speed)
    device = result["device"]
    Path(a.out).mkdir(exist_ok=True)
    stem = Path(a.weights).parent.parent.name or "model"
    out = Path(a.out) / f"eval_{stem}_{a.split}_{device}.json"
    out.write_text(json.dumps(result, indent=2))

    print("\n=== Summary ===")
    for part in ("box", "mask"):
        if part in result:
            r = result[part]
            print(f"{part:>4}: mAP@50 {r['map50']:.3f}   mAP@50-95 {r['map50_95']:.3f}   "
                  f"P {r['precision_at_max_f1']:.3f}   R {r['recall_at_max_f1']:.3f}   (standard protocol)")
    op = result["operating_point"]
    print(f"At conf {op['conf']}: P {op['precision']:.3f}  R {op['recall']:.3f}  F1 {op['f1']:.3f}  (box IoU >= {op['iou']})")
    for cname, v in op["per_class"].items():
        print(f"   {cname:<15} P {v['precision']:.2f}  R {v['recall']:.2f}  (TP {v['tp']}, FP {v['fp']}, FN {v['fn']})")
    if "speed" in result:
        sp = result["speed"]
        print(f"Speed on {device}: {sp['preprocess_ms']:.1f} + {sp['inference_ms']:.1f} + {sp['postprocess_ms']:.1f} = {sp['total_ms']:.1f} ms/image ({sp['fps']:.1f} FPS)")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
