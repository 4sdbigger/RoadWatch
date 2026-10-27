# RoadWatch: Exploratory Comparison of Two Models

Evaluation date: 2026-09-28. We sampled 48 images from the re-split `test` partition of an RDD2022 four-class mirror, using random seed 20260928. The sample covers seven sources: China_Drone, China_MotorBike, Czech, India, Japan, Norway, and United_States. The labels were then checked against the original RDD2022 VOC XML: 33 images have at least one of the four target categories, and 15 have none. Both models used the same images, `conf=0.25`, and `imgsz=640`.

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 30 | 14 | 1 | 3 | 96.8% | 90.9% | 93.8% |
| YOLO12s | 30 | 14 | 1 | 3 | 96.8% | 90.9% | 93.8% |

The scoring unit is **whether an image contains any of the four damage categories**, not bounding-box IoU. A binary true positive only means that the model predicted some damage; its class may be wrong. After a local run, per-class and per-scene results are in `outputs/evaluation/metrics.csv`, image-level decisions and boxes in `outputs/evaluation/predictions.csv`, and full parameters in `outputs/evaluation/summary.json`. The corrected manifest and mirror-to-original audit are generated in `test_images/labels.csv` and `test_images/official_annotations.csv`. These local data and output directories are not committed to G02.

## Bounding-box check (IoU >= 0.5)

We also compared the saved predictions with the official VOC boxes for the same 48 images. A true positive requires the same damage class and at least 0.5 intersection-over-union (IoU) with one reference box. Each prediction and reference can be matched only once; unmatched predictions are false positives and unmatched references are false negatives. This is a greedy, highest-IoU matching check at the original evaluation's confidence threshold of 0.25, **not COCO mAP**.

| Model | Matched boxes | Extra boxes | Missed boxes | Box precision | Box recall | Box F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 58 | 12 | 31 | 82.9% | 65.2% | 73.0% |
| YOLO12s | 55 | 15 | 34 | 78.6% | 61.8% | 69.2% |

Run `python evaluate_boxes.py` after generating `outputs/evaluation/predictions.csv` and `test_images/official_annotations.csv`. The per-class counts are in `outputs/evaluation/box_summary.json`; `outputs/evaluation/box_details.csv` records each matched, extra, or missed box and the nearest box/class to aid review. For example, an image-level true positive can still contain a misplaced box, a wrong damage class, or an additional missed object. The box check is automated against the XML, not a human visual audit; uncertain or non-target annotations and possible overlap with model training data still limit the conclusions.

The four target classes are taken **only** from official `D00`, `D10`, `D20`, and `D40` annotations. The mirror disagreed on 17 of the 48 images. It mapped `Repair`, `D43`, or `D44` to potholes in some cases and omitted genuine `D40` boxes in others. All metrics reported before this correction are superseded.

## Samples to Review

- `China_Drone_002185.jpg` is labelled `Repair` and `India_001869.jpg` is labelled `D43` in the original XML, not `D40`. Both models predicted no target-class damage in these images; they are not pothole false negatives.
- Both models missed target-class damage in `United_States_000087.jpg` and `Norway_002367.jpg`. YOLOv8s additionally missed `China_Drone_000272.jpg`; YOLO12s additionally missed `China_Drone_000383.jpg`.
- Both models predicted alligator cracking in `India_007232.jpg`, whose original XML has no four-class target annotation. This is the single image-level false positive for each model and merits visual review.
- Preliminary human review (Yuxing, 26 October 2026) of the YOLOv8s annotated image suggests its `India_007232.jpg` alligator-crack box covers a reflection or lighting artefact rather than visible cracking. Record this as a likely false positive, not a confirmed explanation of the reflection. The official annotation and reported scores remain unchanged; the YOLO12s box and source image still need separate visual review.
- Human review (Yuxing, 26 October 2026) identified the upper-left YOLO12s `alligator_crack` box in `China_Drone_000272.jpg` ([0.3, 68.3, 174.4, 193.4]) as branches rather than road cracking. The box-level evaluation already counts this prediction as an FP. YOLO12s also has a separate right-side box matching the official D20 annotation (IoU 0.7841); this review does not validate that annotation. No labels or scores were changed.
- For image-level pothole presence, YOLOv8s had TP=12, FP=0, FN=2; YOLO12s had TP=11, FP=0, FN=3. These figures still do not validate the location of a predicted box.

## Limitations

The images come from a [four-class mirror](https://huggingface.co/datasets/dronefreak/RDD2022) of [RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547); labels now come from the official XML. `normal` means **no official annotation for the four target categories**, not a manually verified undamaged road. The sample may overlap with the models' training data. Forty-eight images, with only about six or seven per scene and an imbalanced 33/15 target split after correction, cannot support robust deployment estimates or a statistically meaningful model ranking. These figures validate the evaluation workflow and help identify errors; they are not independent-test accuracy. A formal evaluation needs previously unseen road images, manually reviewed image- and box-level labels, standard localization mAP across confidence/IoU thresholds, and confidence intervals. Re-run the evaluation when the newly calibrated model is available; do not compare its future results with the superseded mirror-label scores.
