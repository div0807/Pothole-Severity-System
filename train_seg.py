"""
Train a YOLOv8 instance-segmentation model on the Roboflow 'Pothole Segmentation v14' dataset
(3 classes: Manhole, Pothole, Unmarked Bump; 2,690 / 300 / 354 images).

Run from the project folder with the venv active:
  python train_seg.py --data C:/datasets/pothole_seg_v14/data.yaml --epochs 5 --name smoke      # 5-epoch timing test
  python train_seg.py --data C:/datasets/pothole_seg_v14/data.yaml --epochs 80 --name seg-n-s0

Tips
  * Put the dataset OUTSIDE OneDrive (for example C:/datasets/...). Ultralytics warned that reading from the
    synced Desktop folder is slow, and with 2,690 training images this dominates the epoch time.
  * --cache disk makes the first epoch slower and the rest much faster; --cache ram needs ~4 GB of free RAM.
  * First run a 5-epoch smoke test to measure the time per epoch, then choose --epochs.
  * To avoid validating on leaked images, run tools/check_duplicates.py --write-clean first and pass
    --data <dataset>/dup_report/data_clean.yaml (train on the same images, validate/test on the clean lists).
  * For the paper-style comparison train 3 seeds:  --seed 0, --seed 1, --seed 2.
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n-seg.pt", help="yolov8n-seg.pt (fast) or yolov8s-seg.pt (more accurate)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="lower to 4 if you get a CUDA out-of-memory error")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2, help="keep small on Windows")
    ap.add_argument("--cache", default="none", choices=["none", "ram", "disk"])
    ap.add_argument("--name", default="pothole-seg")
    ap.add_argument("--project", default="runs/seg")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if not Path(a.data).exists():
        raise SystemExit(f"data yaml not found: {a.data}")
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Training on:", torch.cuda.get_device_name(0) if device == 0 else "CPU (this will be slow)")

    project = str(Path(a.project).resolve())      # absolute path: Ultralytics then does not nest it under runs/segment/
    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device, seed=a.seed,
        patience=a.patience, workers=a.workers, cache=(False if a.cache == "none" else a.cache),
        project=project, name=a.name, exist_ok=False, plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    print("Done. Weights:", save_dir / "weights" / "best.pt")
    print("Next: python evaluate.py --weights", save_dir / "weights" / "best.pt", "--data", a.data, "--split test --task segment")

if __name__ == "__main__":      # required on Windows
    main()
