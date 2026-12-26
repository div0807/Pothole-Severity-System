"""
Prepare a fresh set of images for TWO people to label independently (green / yellow / red).

  python tools/prepare_severity_set.py --clean-list datasets/pothole_seg_v14/dup_report/test_clean.txt --n 150

Creates  severity_study/rater_A/  and  severity_study/rater_B/  with the SAME randomly chosen images in
unsorted/ plus empty green/ yellow/ red/ skip/ folders, and a one-page rubric (RUBRIC.txt).
Images come from the clean test list, so the model never saw them in training.

Each person drags every image from unsorted/ into one of green/ yellow/ red/ skip/ WITHOUT looking at the other
person's folder and without looking at model predictions. Then run tools/severity_agreement.py.
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

RUBRIC = """SEVERITY LABELLING RUBRIC  (judge the WORST pothole in the image, as a driver would)

green  = minor or shallow: you would not need to react
yellow = noticeable: slow down, or steer around it if easy
red    = large or deep: could damage the vehicle; must avoid
skip   = no pothole visible, you cannot judge it, or it is not a road photo

Rules
 * Label from how the pothole LOOKS (depth, edges, water, how much of the lane it takes). Do NOT think about
   box size or what the model says.
 * Do not discuss images with the other labeller until both have finished.
 * When unsure between two classes, choose the safer-looking (higher) one only if you would really slow down.
 * Do not spend more than ~15 seconds per image.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-list", required=True, help="test_clean.txt written by check_duplicates.py --write-clean")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="severity_study")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    lst = Path(a.clean_list)
    if not lst.exists():
        sys.exit(f"Not found: {lst}")
    imgs = [Path(l.strip()) for l in lst.read_text().splitlines() if l.strip()]
    imgs = [p for p in imgs if p.exists()]
    if len(imgs) < a.n:
        print(f"Only {len(imgs)} images available; using all of them.")
    random.Random(a.seed).shuffle(imgs)
    sample = sorted(imgs[: a.n], key=lambda p: p.name)

    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out}/ already exists. Rename or delete it first.")
    for rater in ("rater_A", "rater_B"):
        for sub in ("unsorted", "green", "yellow", "red", "skip"):
            (out / rater / sub).mkdir(parents=True)
        for p in sample:
            shutil.copy2(p, out / rater / "unsorted" / p.name)
    (out / "RUBRIC.txt").write_text(RUBRIC)
    print(f"Copied {len(sample)} images to {out}/rater_A/unsorted and {out}/rater_B/unsorted")
    print("Give rater_B (and RUBRIC.txt) to the second person; keep rater_A for yourself.")


if __name__ == "__main__":
    main()
