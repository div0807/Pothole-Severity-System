"""
Edge-deployment test: export the segmenter and compare speed and accuracy of each runtime on the CPU.

  python tools/export_speed.py [--weights runs/seg/ft-pothrgbd-s0/weights/best.pt]

Formats: PyTorch (reference), ONNX FP32, OpenVINO FP32, OpenVINO INT8 (post-training quantisation, calibrated on the
training images listed in the data yaml). For every format it measures, on the CPU at 640 px with batch size 1:
  * Pothole box / mask AP@50 and AP@50-95 on the clean v14 test split (standard protocol)
  * per-image latency (pre-process + inference + post-process) over the first 100 test images, after a warm-up
  * file size of the exported model
Writes results/export_speed.csv and results/export_speed.json.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/pothole_seg_v14/dup_report/data_clean.yaml"


def size_mb(path):
    p = Path(path)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return round(sum(f.stat().st_size for f in files) / 1e6, 1)


def measure(model_path, images, n=100, warmup=10):
    from ultralytics import YOLO
    m = YOLO(str(model_path), task="segment")
    for p in images[:warmup]:
        m.predict(str(p), imgsz=640, device="cpu", verbose=False)
    tot = []
    for p in images[:n]:
        r = m.predict(str(p), imgsz=640, device="cpu", verbose=False)[0]
        tot.append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])
    met = m.val(data=str(DATA), split="test", imgsz=640, device="cpu", batch=1, plots=False, verbose=False)
    names = m.names
    pid = next(i for i, nm in names.items() if "pothole" in str(nm).lower())
    k = list(met.box.ap_class_index).index(pid)
    return {"ms_per_image": round(sum(tot) / len(tot), 1), "fps": round(1000 * len(tot) / sum(tot), 1),
            "box_ap50": round(float(met.box.class_result(k)[2]), 3), "box_ap50_95": round(float(met.box.class_result(k)[3]), 3),
            "mask_ap50": round(float(met.seg.class_result(k)[2]), 3), "mask_ap50_95": round(float(met.seg.class_result(k)[3]), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs/seg/ft-pothrgbd-s0/weights/best.pt"))
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    from evaluate import resolve_split_images
    from ultralytics import YOLO
    images = resolve_split_images(str(DATA), "test")
    w = Path(a.weights)
    formats = {"PyTorch FP32": w}
    t0 = time.time()
    formats["ONNX FP32"] = YOLO(str(w)).export(format="onnx", imgsz=640, device="cpu")
    formats["OpenVINO FP32"] = YOLO(str(w)).export(format="openvino", imgsz=640, device="cpu")
    formats["OpenVINO INT8"] = YOLO(str(w)).export(format="openvino", imgsz=640, int8=True, data=str(DATA), device="cpu")
    print(f"exports done in {time.time() - t0:.0f} s")
    rows = []
    for name, path in formats.items():
        r = {"format": name, "size_mb": size_mb(path), **measure(path, images)}
        rows.append(r)
        print(r)
    out = ROOT / "results"
    (out / "export_speed.json").write_text(json.dumps(rows, indent=2))
    import csv
    with open(out / "export_speed.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"saved {out / 'export_speed.csv'}")


if __name__ == "__main__":
    main()
