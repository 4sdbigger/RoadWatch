# RoadWatch Model Comparison

Evaluation date: 2026-11-01 (Australia/Sydney).

YOLOv8s, YOLO12s, YOLO12m were evaluated on 48 images from RDD2022. Labels were checked against the official VOC annotations.

## Dataset and settings

The sample was selected with seed 20260928 and is listed in `evaluation/sample.json`. Of the 48 images, 33 contain a target annotation and 15 do not. The four target classes are D00, D10, D20 and D40. The mirror and official labels differ on 17 images; all scores below use the official labels.

Settings: confidence **0.25**, image size **640**, NMS IoU **0.7**, max detections **300**, device **cpu**. All models use the same images and settings, without retraining or augmentation.

## Image-level damage presence

An image is positive if it contains any target damage. This counts damage presence; a true positive can still have the wrong category or box location.

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | 30 | 14 | 1 | 3 | 96.8% | 90.9% | 93.8% |
| YOLO12s | 30 | 14 | 1 | 3 | 96.8% | 90.9% | 93.8% |
| YOLO12m | 30 | 15 | 0 | 3 | 100.0% | 90.9% | 95.2% |

## Image-level results by class

Each category is scored separately. Multiple boxes of one class in an image count as one positive case.

| Model | Class | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | longitudinal_crack | 14 | 0 | 1 | 100.0% | 93.3% | 96.6% |
| YOLOv8s | transverse_crack | 8 | 0 | 4 | 100.0% | 66.7% | 80.0% |
| YOLOv8s | alligator_crack | 9 | 2 | 2 | 81.8% | 81.8% | 81.8% |
| YOLOv8s | pothole | 12 | 0 | 2 | 100.0% | 85.7% | 92.3% |
| YOLO12s | longitudinal_crack | 14 | 1 | 1 | 93.3% | 93.3% | 93.3% |
| YOLO12s | transverse_crack | 8 | 0 | 4 | 100.0% | 66.7% | 80.0% |
| YOLO12s | alligator_crack | 9 | 1 | 2 | 90.0% | 81.8% | 85.7% |
| YOLO12s | pothole | 11 | 0 | 3 | 100.0% | 78.6% | 88.0% |
| YOLO12m | longitudinal_crack | 14 | 0 | 1 | 100.0% | 93.3% | 96.6% |
| YOLO12m | transverse_crack | 8 | 0 | 4 | 100.0% | 66.7% | 80.0% |
| YOLO12m | alligator_crack | 9 | 0 | 2 | 100.0% | 81.8% | 90.0% |
| YOLO12m | pothole | 12 | 0 | 2 | 100.0% | 85.7% | 92.3% |

## Bounding-box results

A match requires the same class and IoU >= 0.5. Matching is one-to-one, greedily selecting the highest IoU. Unmatched predictions are FP and unmatched references are FN. Confidence is fixed at 0.25 for this check.

| Model | Matched | Extra | Missed | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | 58 | 12 | 31 | 82.9% | 65.2% | 73.0% |
| YOLO12s | 55 | 15 | 34 | 78.6% | 61.8% | 69.2% |
| YOLO12m | 62 | 6 | 27 | 91.2% | 69.7% | 79.0% |

## Average precision

AP is calculated with the Ultralytics validator at confidence 0.001. mAP50 uses IoU 0.50; mAP50-95 averages over IoU 0.50:0.05:0.95. Validation uses batch=1, rect=True, max_det=300 and NMS IoU=0.7. VOC xyxy coordinates are converted directly to normalized YOLO xywh, without offset or clipping. These scores use Ultralytics AP, not the full COCO API evaluation.

| Model | mAP50 | mAP50-95 |
| --- | --- | --- |
| YOLOv8s | 81.9% | 52.0% |
| YOLO12s | 79.5% | 49.0% |
| YOLO12m | 84.2% | 54.8% |

| Model | Class | AP50 | AP50-95 |
| --- | --- | --- | --- |
| YOLOv8s | longitudinal_crack | 69.8% | 44.2% |
| YOLOv8s | transverse_crack | 80.8% | 37.4% |
| YOLOv8s | alligator_crack | 92.8% | 69.3% |
| YOLOv8s | pothole | 84.0% | 57.0% |
| YOLO12s | longitudinal_crack | 64.1% | 40.5% |
| YOLO12s | transverse_crack | 82.6% | 37.5% |
| YOLO12s | alligator_crack | 83.7% | 62.5% |
| YOLO12s | pothole | 87.8% | 55.4% |
| YOLO12m | longitudinal_crack | 73.0% | 46.4% |
| YOLO12m | transverse_crack | 83.2% | 40.9% |
| YOLO12m | alligator_crack | 95.1% | 73.5% |
| YOLO12m | pothole | 85.5% | 58.5% |

## Running the experiment

Use Python 3.12, install `requirements-evaluation.txt`, and place the model weights in the project root. Then run:

```powershell
python prepare_evaluation.py
python run_evaluation.py
```

Skip preparation if the images and labels are already present. Results are saved to `outputs/evaluation/`; older results are backed up in `outputs/evaluation_history/`. The image list, data versions and checksums are stored in `evaluation/sample.json`.

| File | Contents |
| --- | --- |
| `predictions.csv` | Per-image truth, predictions, categories, boxes and outcomes |
| `metrics.csv`, `summary.json` | Image-level overall/class/scene metrics and run metadata |
| `box_details.csv`, `box_summary.json` | Box matches, FP/FN and per-class counts |
| `map_summary.json` | Standard AP, class AP and validation settings |
| `run.json` | Settings, environment and file checksums |
| `report.md` | Evaluation report |

`evaluation/results.json` stores a copy of the results. `python evaluation_report.py` builds this document from that file and the review notes. See `DATA_SOURCES.md` for data and model attribution.

## Data and software versions

Mirror revision: `72b01f94c2e5bfe430861afd73995f2d412b8855`. Official Figshare file ID: `38030910` (article version 1).

| Input | SHA-256 |
| --- | --- |
| Selection | 8b2bd4c40db6796ee69bf807afca4977a4f5a176f04633e0c579ea8c91b5c0eb |
| Corrected manifest | 42b03f9c8b76f5845a654e92fde926ae805b4de87822026a924f723a01968b0c |
| Official annotation audit | 1811a25ed3fac2eb6f9e728da3ee3bd66709d7ddbe346575dea9c4c6fb017e3c |
| yolov8s_seed0_best.pt | 565aae6915e34e4f7f4c44dac0bdcf9fff21b83c4adc74cc97ca09cc31882ce8 |
| yolo12s_seed0_best.pt | 138d3c738d53fdb9dd53297607bc612a4835c0554d3c1acb3f272d9987ee3cb3 |
| yolo12m_seed0_best.pt | 3fe3eaf8fa8f9300d11286859f229aa61f151a06f11d334d654f716d6a63d57d |

Python 3.12.9; Ultralytics 8.4.163; PyTorch 2.14.0+cpu. Run ID: `20261101T041954251685Z`. Full environment details are in `run.json`.

## Limitations

The mirror's labelled test split was re-split from original training images and may overlap the models' training data. The sample is also small and deliberately selected. These results therefore cannot establish performance on unseen roads or a reliable ranking of the models. `normal` means no official annotation for the target classes; the road may still contain unlabelled damage.

An independent test set needs images from separate sources, reviewed class and box labels, and a held-out split that is not used for tuning.

## Image review

Image review by Yuxing, 26 October 2026. The official labels were kept unchanged.

- In `India_007232.jpg`, the YOLOv8s alligator-crack box appears to cover a reflection
  or lighting artefact. This is a likely false positive, though the cause is uncertain.
  The YOLO12s box and the original image still need review.
- In `China_Drone_000272.jpg`, the upper-left YOLO12s
  `alligator_crack` box ([0.3, 68.3, 174.4, 193.4]) covers branches rather than road
  cracking. The box check counts it as FP.
  A separate box on the right matches an official D20 annotation; that annotation
  has not been visually confirmed.
- `China_Drone_002185.jpg` has official class `Repair`, and `India_001869.jpg`
  has `D43`. Neither is a target `D40` pothole annotation.
