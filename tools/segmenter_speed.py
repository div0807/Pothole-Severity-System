"""Speed of the two segmenters as deployed (confidence 0.45, default output resolution), one image at a time,
GPU (100 images) and CPU (30 images), after a warm-up; plus parameter counts. Updates results/segmenter_comparison.json."""
import json, time, sys
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import compare_segmenters as cs

paths = sorted(cs.COCO_DIR.glob("*.jpg"))


def timeit(fn, ps, warm=5):
    for p in ps[:warm]: fn(p)
    t = time.perf_counter()
    for p in ps: fn(p)
    return round(1000 * (time.perf_counter() - t) / len(ps), 1)


rows = json.loads((ROOT / "results/segmenter_comparison.json").read_text())
from ultralytics import YOLO
from rfdetr import RFDETRSegNano
for r in rows:
    name = r["model"]
    for dev, n in (("cuda", 100), ("cpu", 30)):
        if name.startswith("YOLO"):
            m = YOLO(str(cs.YOLO[name]))
            fn = lambda p: m.predict(str(p), imgsz=640, conf=0.45, device=dev, verbose=False)
            params = sum(x.numel() for x in m.model.parameters())
        else:
            m = RFDETRSegNano(pretrain_weights=str(cs.RFDETR), device=dev)
            fn = lambda p: m.predict(Image.open(p).convert("RGB"), threshold=0.45, include_source_image=False)
            params = sum(x.numel() for x in m.model.model.parameters())
        r[("gpu_ms" if dev == "cuda" else "cpu_ms")] = timeit(fn, paths[:n])
        r["params_m"] = round(params / 1e6, 1)
    print(r, flush=True)
(ROOT / "results/segmenter_comparison.json").write_text(json.dumps(rows, indent=2))
