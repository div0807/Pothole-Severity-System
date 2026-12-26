
from ultralytics import YOLO
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True, help="Path to an image or video")
parser.add_argument("--weights", default="yolov8n.pt", help="Path to trained best.pt")
args = parser.parse_args()

weights = Path(args.weights)
if not weights.exists() and args.weights != "yolov8n.pt":
    raise FileNotFoundError(f"Weights not found: {weights}")

model = YOLO(str(weights))
model.predict(source=args.source, conf=0.10, imgsz=640, save=True, show=False)
print("Finished. Check the runs/detect/ directory for saved predictions.")
