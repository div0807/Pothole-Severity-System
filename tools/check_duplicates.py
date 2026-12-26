"""
Near-duplicate / leakage check for a YOLO-format dataset (train / valid / test).

Why: if the same photo (or an augmented copy of it) is in both train and test, the test score is
inflated. Roboflow exports often contain such copies. This script uses perceptual hashes (dHash),
which survive resizing, JPEG recompression, brightness changes and flips, so it finds copies that a
file-name or MD5 comparison would miss. It needs only numpy and Pillow.

Usage (from the project folder):
  python tools/check_duplicates.py --root pothole_dataset_new
  python tools/check_duplicates.py --root pothole_dataset_new --threshold 12 --sheet 24
  python tools/check_duplicates.py --root pothole_dataset_new --write-clean     # leak-free val/test lists
  python tools/check_duplicates.py --root pothole_seg_v14 --check-dir severity_eval   # are my labelled images in train?

Outputs go to <root>/dup_report/ :
  summary.txt            counts per split pair
  matches.csv            every flagged pair (split, image, matching train image, Hamming distance)
  sheet_*.jpg            side-by-side pictures of the closest pairs (with --sheet N)
  valid_clean.txt, test_clean.txt, data_clean.yaml   (with --write-clean)

Interpretation: distance is the number of differing bits out of 256 (16x16 dHash).
  <= 6   practically the same picture
  <= 12  same scene or an augmented copy (default threshold)
  > 25   different pictures
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test"]
HASH = 16  # 16x16 -> 256 bits


def dhash(img: Image.Image, size: int = HASH) -> np.ndarray:
    """Difference hash: compare horizontally adjacent pixels of a (size+1) x size grayscale thumbnail."""
    g = ImageOps.autocontrast(img.convert("L")).resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()  # bool vector of length size*size


def hash_file(path: Path):
    with Image.open(path) as im:
        h = dhash(im)
        hf = dhash(ImageOps.mirror(im))  # horizontal flip, a common augmentation
    return h, hf


def find_images(folder: Path):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMG_EXT)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n, bits) bool, b: (m, bits) bool -> (n, m) Hamming distances (chunked to save memory)."""
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.uint16)
    af = a.astype(np.int8)
    bf = b.astype(np.int8)
    bits = a.shape[1]
    for i in range(0, a.shape[0], 256):
        blk = af[i:i + 256]
        # distance = bits - (agreements); agreements = x.y + (1-x).(1-y)
        agree = blk @ bf.T.astype(np.int16) + (1 - blk) @ (1 - bf).T.astype(np.int16)
        out[i:i + 256] = bits - agree
    return out


def side_by_side(p1: Path, p2: Path, label: str, height: int = 240) -> Image.Image:
    ims = []
    for p in (p1, p2):
        im = Image.open(p).convert("RGB")
        w = int(im.width * height / im.height)
        ims.append(im.resize((w, height)))
    canvas = Image.new("RGB", (sum(i.width for i in ims) + 10, height + 18), "white")
    x = 0
    for im in ims:
        canvas.paste(im, (x, 18)); x += im.width + 10
    from PIL import ImageDraw
    ImageDraw.Draw(canvas).text((4, 3), label, fill=(0, 0, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder that contains train/ valid/ test/")
    ap.add_argument("--threshold", type=int, default=12, help="max Hamming distance (of 256 bits) counted as a duplicate")
    ap.add_argument("--sheet", type=int, default=0, help="save N side-by-side pictures of the closest cross-split pairs")
    ap.add_argument("--check-dir", help="extra folder of images (searched recursively), e.g. severity_eval/, to compare against train")
    ap.add_argument("--write-clean", action="store_true", help="write leak-free valid/test lists and a data_clean.yaml")
    a = ap.parse_args()

    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"Dataset folder not found: {root}\n"
                 "Extract the Roboflow zip there first, so that this folder contains train, valid, test and data.yaml.")
    missing = [s for s in ("train", "valid", "test") if not (root / s / "images").is_dir()]
    if "train" in missing:
        sys.exit(f"{root} does not contain train/images. Folders found: {[p.name for p in root.iterdir()][:15]}\n"
                 "If the zip extracted into a sub-folder, point --root at that sub-folder.")
    out = root / "dup_report"
    out.mkdir(parents=True, exist_ok=True)

    files, H, HF = {}, {}, {}
    for s in SPLITS:
        d = root / s / "images"
        if not d.exists():
            print(f"(skipping {s}: {d} not found)")
            continue
        files[s] = find_images(d)
        hs = [hash_file(p) for p in files[s]]
        H[s] = np.stack([h for h, _ in hs]) if hs else np.zeros((0, HASH * HASH), bool)
        HF[s] = np.stack([f for _, f in hs]) if hs else np.zeros((0, HASH * HASH), bool)
        print(f"hashed {s}: {len(files[s])} images")
    if "train" not in files:
        sys.exit("train split is required")

    lines, rows, flagged = [], [], {}
    lines.append(f"Near-duplicate check (dHash {HASH}x{HASH}, threshold <= {a.threshold} of {HASH*HASH} bits)\n")
    for s in ["valid", "test"]:
        if s not in files:
            continue
        # distance to the nearest train image, also trying the mirrored hash
        d = np.minimum(hamming_matrix(H[s], H["train"]), hamming_matrix(HF[s], H["train"]))
        best = d.argmin(axis=1)
        dist = d.min(axis=1)
        bad = np.where(dist <= a.threshold)[0]
        flagged[s] = set(bad.tolist())
        lines.append(f"{s}: {len(bad)} of {len(files[s])} images ({100*len(bad)/max(1,len(files[s])):.1f}%) "
                     f"have a near-duplicate in train")
        lines.append(f"    distance to nearest train image: median {np.median(dist):.0f}, "
                     f"<=6: {(dist<=6).sum()}, <=12: {(dist<=12).sum()}, <=20: {(dist<=20).sum()}")
        for i in range(len(files[s])):
            rows.append([s, files[s][i].name, files["train"][best[i]].name, int(dist[i]), int(dist[i] <= a.threshold)])
    if "valid" in files and "test" in files:
        d = np.minimum(hamming_matrix(H["test"], H["valid"]), hamming_matrix(HF["test"], H["valid"]))
        n = int((d.min(axis=1) <= a.threshold).sum())
        lines.append(f"test: {n} of {len(files['test'])} images have a near-duplicate in valid")
        # valid is used to pick the best checkpoint, so such test images are not independent either
        flagged["test"] = flagged.get("test", set()) | set(np.where(d.min(axis=1) <= a.threshold)[0].tolist())
    if a.check_dir:
        extra_files = sorted(p for p in Path(a.check_dir).rglob("*") if p.suffix.lower() in IMG_EXT)
        if extra_files:
            eh = [hash_file(p) for p in extra_files]
            E = np.stack([h for h, _ in eh]); EF = np.stack([f for _, f in eh])
            d = np.minimum(hamming_matrix(E, H["train"]), hamming_matrix(EF, H["train"]))
            n = int((d.min(axis=1) <= a.threshold).sum())
            lines.append(f"{a.check_dir}: {n} of {len(extra_files)} images have a near-duplicate in train "
                         f"(if high, do not use these images to test a model trained on this dataset)")
            with open(out / "check_dir_matches.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "nearest_train_image", "hamming_distance", "flagged"])
                for i, p in enumerate(extra_files):
                    j = int(d[i].argmin())
                    w.writerow([str(p), files["train"][j].name, int(d[i, j]), int(d[i, j] <= a.threshold)])
        else:
            lines.append(f"{a.check_dir}: no images found")
    # duplicates inside train (informational: augmented copies are expected there)
    dtt = hamming_matrix(H["train"], H["train"]).astype(np.int32)
    np.fill_diagonal(dtt, 999)
    lines.append(f"train: {(dtt.min(axis=1) <= a.threshold).sum()} of {len(files['train'])} images have a near-duplicate "
                 f"elsewhere in train (expected when augmented copies were exported)")

    with open(out / "matches.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "nearest_train_image", "hamming_distance", "flagged"])
        w.writerows(rows)

    if a.sheet:
        closest = sorted([r for r in rows if r[4] == 1], key=lambda r: r[3])[:a.sheet]
        tiles = []
        for s, img, tr, dist, _ in closest:
            tiles.append(side_by_side(root / s / "images" / img, root / "train" / "images" / tr, f"{s}/{img[:28]}  vs train  (d={dist})"))
        for k in range(0, len(tiles), 6):
            grp = tiles[k:k + 6]
            W = max(t.width for t in grp)
            sheet = Image.new("RGB", (W * 2, (grp[0].height) * ((len(grp) + 1) // 2)), "white")
            for j, t in enumerate(grp):
                sheet.paste(t, ((j % 2) * W, (j // 2) * t.height))
            sheet.save(out / f"sheet_{k // 6 + 1}.jpg", quality=85)
        lines.append(f"saved {len(tiles)} example pairs as sheet_*.jpg")

    if a.write_clean:
        for s in ["valid", "test"]:
            if s not in files:
                continue
            keep = [p for i, p in enumerate(files[s]) if i not in flagged.get(s, set())]
            (out / f"{s}_clean.txt").write_text("\n".join(str(p.resolve()) for p in keep) + "\n")
            lines.append(f"{s}_clean.txt: kept {len(keep)} of {len(files[s])} images"
                         + (" (removed copies of train and valid images)" if s == "test" else " (removed copies of train images)"))
        src = root / "data.yaml"
        base = src.read_text() if src.exists() else ""
        import yaml
        cfg = yaml.safe_load(base) if base else {}
        cfg["path"] = str(root.resolve()).replace("\\", "/")
        cfg["train"] = "train/images"
        cfg["val"] = str((out / "valid_clean.txt").resolve()).replace("\\", "/")
        cfg["test"] = str((out / "test_clean.txt").resolve()).replace("\\", "/")
        (out / "data_clean.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        lines.append("wrote data_clean.yaml (use it for validation/testing without leaked images)")

    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\nDetails in {out}")


if __name__ == "__main__":
    main()
