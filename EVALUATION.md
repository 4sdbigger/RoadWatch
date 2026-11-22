# RoadWatch Model Comparison

Evaluation date: 2026-11-09 (Australia/Sydney).

YOLOv8s, YOLO12s, YOLO12m were evaluated on 100 images from RDD2022. Labels were checked against the official VOC annotations.

## Dataset and settings

Selection seed: **20260928**. The sample is listed in `evaluation/sample.json`. Of the 100 images, 64 contain a target annotation and 36 do not. The four target classes are D00, D10, D20 and D40. The mirror and official labels differ on 34 images; all scores below use the official labels.

Selection origin: Original 48 images retained unchanged; 52 distinct additional images sampled from the same pinned mirror test split, excluding the original images, with expansion seed 20261109. Additional sampling uses 26 mirror-negative images and 26 selected round-robin across the four mirror damage classes, balancing countries within the added subset. Official VOC XML supplies all evaluation labels and boxes; the final official positive/negative counts can differ from the mirror quotas.

Expansion seed: **20261109**.

Parent sample: `rdd2022-48-seed20260928`.

Settings: confidence **0.25**, image size **640**, NMS IoU **0.7**, max detections **300**, device **cpu**. All models use the same images and settings, without retraining or augmentation.

## Image-level damage presence

An image is positive if it contains any target damage. This counts damage presence; a true positive can still have the wrong category or box location.

The always-damaged baseline marks every image as damaged without running a model. Its precision equals the share of damaged images, so a model must exceed it to show that it separates damaged from undamaged roads rather than reflecting the class balance of the sample.

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | 59 | 33 | 3 | 5 | 95.2% | 92.2% | 93.7% |
| YOLO12s | 58 | 34 | 2 | 6 | 96.7% | 90.6% | 93.5% |
| YOLO12m | 60 | 35 | 1 | 4 | 98.4% | 93.8% | 96.0% |
| Always-damaged baseline | 64 | 0 | 36 | 0 | 64.0% | 100.0% | 78.0% |

## Image-level results by class

Each category is scored separately. Multiple boxes of one class in an image count as one positive case. The always-present baseline marks every image as containing the class.

| Model | Class | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | longitudinal_crack | 27 | 2 | 2 | 93.1% | 93.1% | 93.1% |
| YOLOv8s | transverse_crack | 19 | 2 | 4 | 90.5% | 82.6% | 86.4% |
| YOLOv8s | alligator_crack | 15 | 4 | 5 | 78.9% | 75.0% | 76.9% |
| YOLOv8s | pothole | 24 | 1 | 3 | 96.0% | 88.9% | 92.3% |
| YOLO12s | longitudinal_crack | 26 | 2 | 3 | 92.9% | 89.7% | 91.2% |
| YOLO12s | transverse_crack | 19 | 0 | 4 | 100.0% | 82.6% | 90.5% |
| YOLO12s | alligator_crack | 15 | 3 | 5 | 83.3% | 75.0% | 78.9% |
| YOLO12s | pothole | 22 | 0 | 5 | 100.0% | 81.5% | 89.8% |
| YOLO12m | longitudinal_crack | 27 | 1 | 2 | 96.4% | 93.1% | 94.7% |
| YOLO12m | transverse_crack | 19 | 0 | 4 | 100.0% | 82.6% | 90.5% |
| YOLO12m | alligator_crack | 18 | 2 | 2 | 90.0% | 90.0% | 90.0% |
| YOLO12m | pothole | 25 | 0 | 2 | 100.0% | 92.6% | 96.2% |
| Always-present baseline | longitudinal_crack | 29 | 71 | 0 | 29.0% | 100.0% | 45.0% |
| Always-present baseline | transverse_crack | 23 | 77 | 0 | 23.0% | 100.0% | 37.4% |
| Always-present baseline | alligator_crack | 20 | 80 | 0 | 20.0% | 100.0% | 33.3% |
| Always-present baseline | pothole | 27 | 73 | 0 | 27.0% | 100.0% | 42.5% |

## Bounding-box results

A match requires the same class and IoU >= 0.5. Matching is one-to-one, greedily selecting the highest IoU. Unmatched predictions are FP and unmatched references are FN. Confidence is fixed at 0.25 for this check.

| Model | Matched | Extra | Missed | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8s | 115 | 28 | 48 | 80.4% | 70.6% | 75.2% |
| YOLO12s | 112 | 27 | 51 | 80.6% | 68.7% | 74.2% |
| YOLO12m | 124 | 19 | 39 | 86.7% | 76.1% | 81.0% |

## Average precision

AP is calculated with the Ultralytics validator at confidence 0.001. mAP50 uses IoU 0.50; mAP50-95 averages over IoU 0.50:0.05:0.95. Validation uses batch=1, rect=True, max_det=300 and NMS IoU=0.7. VOC xyxy coordinates are converted directly to normalized YOLO xywh, without offset or clipping. These scores use Ultralytics AP, not the full COCO API evaluation.

| Model | mAP50 | mAP50-95 |
| --- | --- | --- |
| YOLOv8s | 84.1% | 54.3% |
| YOLO12s | 81.1% | 50.3% |
| YOLO12m | 85.4% | 56.4% |

| Model | Class | AP50 | AP50-95 |
| --- | --- | --- | --- |
| YOLOv8s | longitudinal_crack | 72.9% | 48.6% |
| YOLOv8s | transverse_crack | 86.2% | 47.1% |
| YOLOv8s | alligator_crack | 87.0% | 62.3% |
| YOLOv8s | pothole | 90.3% | 59.1% |
| YOLO12s | longitudinal_crack | 64.9% | 43.2% |
| YOLO12s | transverse_crack | 89.1% | 46.2% |
| YOLO12s | alligator_crack | 78.9% | 54.6% |
| YOLO12s | pothole | 91.6% | 57.1% |
| YOLO12m | longitudinal_crack | 74.9% | 49.9% |
| YOLO12m | transverse_crack | 87.2% | 49.4% |
| YOLO12m | alligator_crack | 87.1% | 64.0% |
| YOLO12m | pothole | 92.5% | 62.3% |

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
| Selection | 9c1b050112e242950314f60ea3cdf5ae6723aa518bc30565b58a5b9e357cf84c |
| Corrected manifest | 41fd0b2bf8ad901d7fedf032e5d8dce3f41210487a66d72fd5fe18fe7efb6201 |
| Official annotation audit | 932b82adbb463db513fff2125bcff83948058e27db4f7c0bd6ffcdb9bbb1a2c2 |
| yolov8s_seed0_best.pt | 565aae6915e34e4f7f4c44dac0bdcf9fff21b83c4adc74cc97ca09cc31882ce8 |
| yolo12s_seed0_best.pt | 138d3c738d53fdb9dd53297607bc612a4835c0554d3c1acb3f272d9987ee3cb3 |
| yolo12m_seed0_best.pt | 3fe3eaf8fa8f9300d11286859f229aa61f151a06f11d334d654f716d6a63d57d |

Python 3.12.9; Ultralytics 8.4.163; PyTorch 2.14.0+cpu. Run ID: `20261109T124519331542Z`. Full environment details are in `run.json`.

## Limitations

The mirror's labelled test split was re-split from original training images and may overlap the models' training data. The sample is also small and deliberately selected. These results therefore cannot establish performance on unseen roads or a reliable ranking of the models. `normal` means no official annotation for the target classes; the road may still contain unlabelled damage.

An independent test set needs images from separate sources, reviewed class and box labels, and a held-out split that is not used for tuning.

## Tuning and held-back data

The scores above use settings fixed before the input-size study; no setting was chosen from these 100-image results. Input-size tuning (feedback C1, C2 and L1 in `evaluation/INPUT_SIZE_FEEDBACK.md`) uses only the original 48 images (`evaluation/history/rdd2022-48-seed20260928/sample.json`). The 52 images added with the expansion seed are held back: they are not used to choose settings, and any new default is checked on them and reported separately from the tuning images.

## Image review

Image review by Yuxing, updated 21 November 2026. Compared the original images, saved YOLOv8s and YOLO12s annotated images, and official XML boxes. The official labels were kept unchanged.

- In `India_007232.jpg`, the YOLOv8s and YOLO12s `alligator_crack` boxes cover
  the same pale patch on the road. No crack network is visible in the original image,
  and the official XML has no target damage box. Both detections are false positives;
  the pale patch may be a lighting or surface-colour change.
- In `China_Drone_000272.jpg`, the upper-left YOLO12s
  `alligator_crack` box ([0.3, 68.3, 174.4, 193.4]) covers branches rather than road
  cracking. The box check counts it as FP.
  The right-hand YOLO12s box ([368.6, 213.6, 482.2, 387.5]) overlaps the official
  D20 box ([370, 219, 507, 386]). Visual review shows an irregular pale road patch,
  but the image does not clearly show an alligator-crack network there. The
  prediction remains a box-level match to the official annotation; its visual
  damage class remains uncertain.
- `China_Drone_002185.jpg` has official class `Repair`, and `India_001869.jpg`
  has `D43`. Neither is a target `D40` pothole annotation.
