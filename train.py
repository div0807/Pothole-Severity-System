import torch
from ultralytics import YOLO
from pathlib import Path

if __name__ == "__main__":

    DATA_YAML = Path("data.yaml")
    MODEL_NAME = "yolov8n.pt"
    EPOCHS = 50
    IMAGE_SIZE = 640
    BATCH_SIZE = 8

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available - install the CUDA build of PyTorch first (see README steps).")
    DEVICE = 0
    print("Training on:", torch.cuda.get_device_name(0))

    if not DATA_YAML.exists():
        raise FileNotFoundError("Copy your dataset's data.yaml into this project folder first.")

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project="runs/pothole",
        name="detection"
    )
