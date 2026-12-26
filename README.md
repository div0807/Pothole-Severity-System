# Pothole Detection and Severity Indicator

Segments potholes in road photos and video with YOLOv8n-seg and rates each one green / yellow / red.
Includes a Streamlit app, video tracking, an API with a database, and optional depth-based measurement.

> Prototype for coursework. Severity is an estimate, **not** a certified road-safety assessment.

## How severity is decided

| Input | Method |
|---|---|
| Road-level photo | Ordinal random forest with monotonic constraints (`models/severity_rf.json`), using mask area, position in frame, darkness and texture |
| Close-up photo | Area thresholds: yellow from 11.0%, red from 21.6% of the frame |
| Photo with aligned depth map (mm) | Depth and diameter are measured and rated using ASTM D6433 |
| Video, or if features cannot be computed | Area thresholds: yellow from 0.70%, red from 4.36% |

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python tests/run_all.py
```

For GPU training, install the CUDA build of PyTorch (see pytorch.org).

**Model weights and datasets are not included.** Get the datasets (see below) and train with `train_seg.py`.
The best results also need fine-tuning on v14 plus PothRGBD (`tools/prepare_pothrgbd.py` prepares the PothRGBD split).
The app and API expect the weights at `runs/seg/ft-pothrgbd-s0/weights/best.pt`.
Retrained models may not match the numbers below exactly.

## Usage

| Command | Purpose |
|---|---|
| `streamlit run app.py` | Interactive app |
| `uvicorn api.main:app --reload` | API (docs at http://localhost:8000/docs) |
| `python video_track.py --weights <best.pt> --source clip.mp4 --db data/potholes.db` | Track potholes in a video |
| `python train_seg.py --data data_seg.yaml --epochs 80 --name seg-n-s0` | Train the segmentation model |
| `python evaluate.py --weights <best.pt> --data <data.yaml> --split test` | Evaluate a model |
| `python tools/check_duplicates.py --root <dataset> --sheet 12 --write-clean` | Find duplicate images |

Other scripts in `tools/` cover threshold tuning, PothRGBD preparation and depth validation,
the severity model, export speed and segmenter comparison.

For training, copy `data_seg.yaml.example` to `data_seg.yaml` and set `path:`.

## Results

Measured on an i7-11800H laptop with an RTX 3050 Ti. "v14" is the main road dataset.

### Segmentation (pothole class)

| Metric | Before fine-tuning (seed 0) | Fine-tuned on v14 + PothRGBD |
|---|---|---|
| v14 test, mask AP50 | 0.842 | 0.851 |
| v14 test, mask AP50-95 | 0.584 | 0.575 |
| PothRGBD test, mask AP50 | 0.344 | 0.923 |
| PothRGBD test, mask AP50-95 | 0.189 | 0.629 |

The default confidence is 0.45 for images and 0.25 for video.

### Severity

Road-level model, 133 labelled photos (two raters), 5-fold cross-validation repeated 20 times:
**macro-F1 0.72 ± 0.10, accuracy 0.74**. This is slightly optimistic, because some settings were chosen
using the same cross-validation.

Close-up thresholds, PothRGBD test split: macro-F1 0.60, accuracy 0.61.

### Depth validation (PothRGBD, 1,069 potholes)

| Depth source | Spearman vs true depth | Median error |
|---|---|---|
| Sensor depth | 0.98 | 0.6 mm |
| Depth Anything V2 Small (monocular) | 0.16 | 74 mm |

The geometry works with real depth. Monocular depth is not reliable enough to measure potholes.

### Model comparison (v14 test)

| Model | Mask AP50 | GPU ms | CPU ms | Parameters |
|---|---|---|---|---|
| YOLOv8n-seg (3 seeds) | 0.828 to 0.845 | 25 to 26 | 116 to 126 | 3.4 M |
| RF-DETR-Seg Nano | 0.826 | 53 | 374 | 33.3 M |

### CPU deployment

OpenVINO INT8 ran at 31.5 ms per image against 56.4 ms for PyTorch, with mask AP50 of 0.850 against 0.851.
No dedicated edge device was tested.

## Limitations

- The two severity raters agreed poorly (Cohen's kappa 0.20), so treat severity scores with caution.
- Severity labels are not included. Label your own images to retrain or evaluate the severity model.
- On an unseen dataset (713 water-filled and dry pothole photos, box labels), F1 fell to about 0.5.
- Severity from one photo is a rough indicator. Green and yellow potholes often have similar areas.
- Close-up photos need the close-up camera view, or they tend to be rated red.
- Video tracking was scored on a single clip with 5 potholes: recall 0.80, precision 0.80.
- Dashcam clips were checked for false alarms only; recall was not measured.
- Unmarked bumps are detected poorly.

## Datasets and licences

- v14 road segmentation dataset: [Roboflow pothole-segmentation v14](https://universe.roboflow.com/gp-grakz/pothole-segmentation-g6hbh/dataset/14) (CC BY 4.0)
- PothRGBD (Yurdakul and Tasdemir): [paper](https://arxiv.org/abs/2505.04207), [authors' data page](https://github.com/ymyurdakul/PData)
- Earlier detection dataset: [Roboflow pothole-zejjf v1](https://universe.roboflow.com/potholedetection-xi4fs/pothole-zejjf/dataset/1) (ODbL v1.0)
- Cross-dataset test: Annotated Water-Filled and Dry Potholes (Mendeley Data)
- Ultralytics YOLOv8 (AGPL-3.0), Depth Anything V2 Small (Apache-2.0)
