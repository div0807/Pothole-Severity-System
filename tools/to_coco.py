"""
Convert the v14 YOLO polygon labels to COCO instance segmentation in the Roboflow folder layout that RF-DETR reads.

  python tools/to_coco.py

Same splits as every YOLO result: train = all v14 training images, valid = the clean validation list,
test = the clean test list (near-duplicates of training images removed). Output:
datasets/pothole_seg_v14_coco/{train,valid,test}/ with the images and _annotations.coco.json.
Category 0 is the Roboflow-style super-category; 1-3 are Manhole, Pothole, Unmarked Bump (YOLO class + 1).
"""
import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V14 = ROOT / "datasets/pothole_seg_v14"
OUT = ROOT / "datasets/pothole_seg_v14_coco"
NAMES = ["Manhole", "Pothole", "Unmarked Bump"]


def split_images():
    clean = lambda f: [Path(l.strip()) for l in (V14 / "dup_report" / f).read_text().splitlines() if l.strip()]
    return {"train": sorted((V14 / "train/images").glob("*.jpg")), "valid": clean("valid_clean.txt"), "test": clean("test_clean.txt")}


def label_file(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    cats = [{"id": 0, "name": "potholes", "supercategory": "none"}] + \
           [{"id": i + 1, "name": n, "supercategory": "potholes"} for i, n in enumerate(NAMES)]
    for split, imgs in split_images().items():
        d = OUT / split; d.mkdir(parents=True)
        images, anns, aid = [], [], 1
        for k, p in enumerate(imgs):
            w, h = Image.open(p).size
            shutil.copy2(p, d / p.name)
            images.append({"id": k, "file_name": p.name, "width": w, "height": h})
            lf = label_file(p)
            for line in (lf.read_text().splitlines() if lf.exists() else []):
                v = line.split()
                if len(v) < 7:
                    continue
                xy = [float(t) for t in v[1:]]
                pts = [round(xy[i] * (w if i % 2 == 0 else h), 2) for i in range(len(xy))]
                xs, ys = pts[0::2], pts[1::2]
                area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))
                anns.append({"id": aid, "image_id": k, "category_id": int(v[0]) + 1, "segmentation": [pts], "area": round(area, 2),
                             "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], "iscrowd": 0})
                aid += 1
        (d / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
        print(f"{split}: {len(images)} images, {len(anns)} instances")


if __name__ == "__main__":
    main()
