"""
Segmenter comparison (B1 YOLOv8n-seg vs B2 RF-DETR-Seg Nano) with ONE evaluator for both models.

  python tools/compare_segmenters.py [--cpu-images 30]

Both models were trained on the same v14 training images. Every model predicts on the same 314 clean test images
(datasets/pothole_seg_v14_coco/test, made by tools/to_coco.py); masks are RLE-encoded at the original resolution and
scored with pycocotools COCOeval (segm and bbox) for the Pothole category, so library-specific metric code cannot
favour one model. Speed: mean ms per image (single image, pre- and post-processing included) after a warm-up, on the GPU
and on the CPU. Writes results/segmenter_comparison.json and .csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COCO_DIR = ROOT / "datasets/pothole_seg_v14_coco/test"
YOLO = {f"YOLOv8n-seg seed {s}": ROOT / p for s, p in
        [(0, "runs/segment/runs/seg/seg-n-s0/weights/best.pt"), (1, "runs/seg/seg-n-s1/weights/best.pt"), (2, "runs/seg/seg-n-s2/weights/best.pt")]}
RFDETR = ROOT / "runs/rfdetr/rfdetr-seg-nano/checkpoint_best_total.pth"


def rle(mask):
    from pycocotools import mask as mu
    r = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


class YoloRunner:
    def __init__(self, w, device):
        from ultralytics import YOLO
        self.m, self.dev = YOLO(str(w)), device
        self.names = self.m.names

    def __call__(self, path):
        r = self.m.predict(str(path), imgsz=640, conf=0.001, max_det=100, device=self.dev, retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        m = r.masks.data.cpu().numpy() > 0.5
        b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy(); k = r.boxes.cls.cpu().numpy().astype(int)
        return [(self.names[int(k[i])], float(c[i]), b[i], m[i]) for i in range(len(c))]


class RfdetrRunner:
    def __init__(self, w, device):
        from rfdetr import RFDETRSegNano
        self.m = RFDETRSegNano(pretrain_weights=str(w), device=device)
        self.names = self.m.class_names

    def __call__(self, path):
        img = Image.open(path).convert("RGB")
        d = self.m.predict(img, threshold=0.001, include_source_image=False)
        out = []
        for i in range(len(d)):
            k = int(d.class_id[i])
            name = d.data["class_name"][i] if "class_name" in d.data else self.names[k]
            out.append((str(name), float(d.confidence[i]), d.xyxy[i], d.mask[i]))
        return out


def evaluate(runner, gt, images, cat_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    name_to_id = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    res = []
    for im in images:
        for name, conf, b, m in runner(COCO_DIR / im["file_name"]):
            if name not in name_to_id:
                continue
            x1, y1, x2, y2 = [float(v) for v in b]
            res.append({"image_id": im["id"], "category_id": name_to_id[name], "score": conf, "segmentation": rle(m),
                        "bbox": [x1, y1, x2 - x1, y2 - y1]})
    out = {}
    for typ in ("segm", "bbox"):
        dt = gt.loadRes(res) if res else COCO()
        e = COCOeval(gt, dt, typ); e.params.catIds = cat_ids; e.params.imgIds = [im["id"] for im in images]; e.evaluate(); e.accumulate(); e.summarize()
        out[typ] = {"ap50_95": round(float(e.stats[0]), 3), "ap50": round(float(e.stats[1]), 3)}
    return out


def speed(runner, paths, warm=5):
    for p in paths[:warm]:
        runner(p)
    t = time.perf_counter()
    for p in paths:
        runner(p)
    return round(1000 * (time.perf_counter() - t) / len(paths), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-images", type=int, default=30)
    ap.add_argument("--gpu-images", type=int, default=100)
    a = ap.parse_args()
    import contextlib, io
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(COCO_DIR / "_annotations.coco.json"))
    images = gt.dataset["images"]
    pothole = [c["id"] for c in gt.dataset["categories"] if c["name"] == "Pothole"]
    paths = [COCO_DIR / im["file_name"] for im in images]
    models = {**{k: (YoloRunner, v) for k, v in YOLO.items()}, "RF-DETR-Seg Nano": (RfdetrRunner, RFDETR)}
    rows = []
    for name, (cls, w) in models.items():
        r = cls(w, "cuda")
        with contextlib.redirect_stdout(io.StringIO()):
            met = evaluate(r, gt, images, pothole)
        row = {"model": name, "mask_ap50": met["segm"]["ap50"], "mask_ap50_95": met["segm"]["ap50_95"],
               "box_ap50": met["bbox"]["ap50"], "box_ap50_95": met["bbox"]["ap50_95"],
               "gpu_ms": speed(r, paths[:a.gpu_images]), "weights_mb": round(w.stat().st_size / 1e6, 1)}
        del r
        import torch; torch.cuda.empty_cache()
        row["cpu_ms"] = speed(cls(w, "cpu"), paths[:a.cpu_images], warm=2)
        rows.append(row)
        print(row, flush=True)
    (ROOT / "results/segmenter_comparison.json").write_text(json.dumps(rows, indent=2))
    import csv
    with open(ROOT / "results/segmenter_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
