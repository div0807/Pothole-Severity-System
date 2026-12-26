"""
Prepare PothRGBD for the segmentation model.

  python tools/prepare_pothrgbd.py

* Groups images into capture bursts (a gap of more than --gap seconds between consecutive photos starts a new burst),
  so photos of the same pothole never end up in different splits.
* Splits bursts 70 / 10 / 20 into train / valid / test (fixed seed).
* Copies the images and rewrites the labels with class 0 -> 1, because our model's classes are
  0 Manhole, 1 Pothole, 2 Unmarked Bump.
* Writes  datasets/pothrgbd/yolo/{train,valid,test}/{images,labels},  datasets/pothrgbd/pothrgbd.yaml (PothRGBD only)
  and  datasets/pothrgbd/finetune_mix.yaml  (v14 train + PothRGBD train; v14 clean valid + PothRGBD valid).
"""
import argparse
import datetime
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets/pothrgbd/PUBLIC POTHOLE DATASET"
DST = ROOT / "datasets/pothrgbd/yolo"
V14 = ROOT / "datasets/pothole_seg_v14"
NAMES = "names:\n- Manhole\n- Pothole\n- Unmarked Bump\nnc: 3\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    imgs = sorted((SRC / "images").glob("*.jpg"))
    ts = [datetime.datetime.strptime(p.name[:15], "%Y%m%d_%H%M%S") for p in imgs]
    groups, cur = [], [imgs[0]]
    for prev, t, p in zip(ts, ts[1:], imgs[1:]):
        if (t - prev).total_seconds() > a.gap:
            groups.append(cur); cur = []
        cur.append(p)
    groups.append(cur)
    random.Random(a.seed).shuffle(groups)
    n = len(groups); cut1, cut2 = int(0.7 * n), int(0.8 * n)
    split_groups = {"train": groups[:cut1], "valid": groups[cut1:cut2], "test": groups[cut2:]}
    if DST.exists():
        shutil.rmtree(DST)
    for split, gs in split_groups.items():
        (DST / split / "images").mkdir(parents=True); (DST / split / "labels").mkdir(parents=True)
        k = 0
        for g in gs:
            for p in g:
                shutil.copy2(p, DST / split / "images" / p.name)
                lines = []
                for line in (SRC / "labels" / (p.stem + ".txt")).read_text().splitlines():
                    parts = line.split()
                    if len(parts) >= 7 and parts[0] == "0":
                        lines.append(" ".join(["1"] + parts[1:]))
                (DST / split / "labels" / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
                k += 1
        print(f"{split}: {len(gs)} bursts, {k} images")
    (ROOT / "datasets/pothrgbd/pothrgbd.yaml").write_text(
        f"path: {DST.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n{NAMES}")
    (ROOT / "datasets/pothrgbd/finetune_mix.yaml").write_text(
        "train:\n"
        f"- {(V14 / 'train/images').as_posix()}\n- {(DST / 'train/images').as_posix()}\n"
        "val:\n"
        f"- {(V14 / 'dup_report/valid_clean.txt').as_posix()}\n- {(DST / 'valid/images').as_posix()}\n"
        f"test: {(DST / 'test/images').as_posix()}\n{NAMES}")
    print("wrote datasets/pothrgbd/pothrgbd.yaml and datasets/pothrgbd/finetune_mix.yaml")


if __name__ == "__main__":
    main()
