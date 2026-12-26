"""
Train RF-DETR-Seg (B2 in the Milestone-1 plan) on the same v14 splits as YOLOv8n-seg, for the segmenter comparison.

  python tools/to_coco.py                                  # once: COCO copy of the v14 splits
  python tools/train_rfdetr.py --epochs 1 --name smoke     # time one epoch first
  python tools/train_rfdetr.py --epochs 20 --name rfdetr-seg-nano

Model: RF-DETR-Seg Nano (the size that fits a 4 GB laptop GPU), COCO-pretrained, default resolution (312 px).
Batch 2 with gradient accumulation 8 (effective 16, the library's default target). The test split is evaluated at
the end (run_test) with per-class metrics, so the Pothole row can be compared with Table III.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--name", default="rfdetr-seg-nano")
    ap.add_argument("--size", default="nano", choices=["nano", "small"])
    a = ap.parse_args()
    from rfdetr import RFDETRSegNano, RFDETRSegSmall
    model = (RFDETRSegNano if a.size == "nano" else RFDETRSegSmall)()
    model.train(dataset_dir=str(ROOT / "datasets/pothole_seg_v14_coco"), epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=a.accum, output_dir=str(ROOT / "runs/rfdetr" / a.name), run_test=True,
                log_per_class_metrics=True, num_workers=2, seed=0, tensorboard=False, progress_bar=False)


if __name__ == "__main__":
    main()
