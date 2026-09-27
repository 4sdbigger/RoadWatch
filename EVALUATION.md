# RoadWatch: Exploratory Comparison of Two Models

Evaluation date: 2026-09-28. We sampled 48 images from the re-split `test` partition of an RDD2022 four-class mirror, using random seed 20260928. The sample covers seven sources: China_Drone, China_MotorBike, Czech, India, Japan, Norway, and United_States. Twenty-four images have at least one target-damage annotation; 24 have no annotation for the four target categories. Both models used the same images, `conf=0.25`, and `imgsz=640`.

| Model | TP | TN | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s | 20 | 13 | 11 | 4 | 64.5% | 83.3% | 72.7% |
| YOLO12s | 21 | 14 | 10 | 3 | 67.7% | 87.5% | 76.4% |

The scoring unit is **whether an image contains any of the four damage categories**, not bounding-box IoU. A binary true positive only means that the model predicted some damage; its class may be wrong. Per-class and per-scene results are in `outputs/evaluation/metrics.csv`, image-level decisions and boxes in `outputs/evaluation/predictions.csv`, and full parameters in `outputs/evaluation/summary.json`. These generated files are ignored by Git and can be reproduced with the commands in the README.

## Samples to Review

- Both models missed the labelled longitudinal crack in `Norway_002367.jpg` and the labelled potholes in `China_Drone_002185.jpg` and `India_001869.jpg`.
- YOLOv8s also missed the labelled alligator cracking in `China_Drone_000272.jpg`; YOLO12s detected damage in that image.
- Both models predicted damage in `China_MotorBike_001236.jpg`, `China_MotorBike_000940.jpg`, `China_MotorBike_000985.jpg`, and `United_States_004496.jpg`, although these images have no annotation for the four target classes. Visible cracking or surface damage in these images means the predictions should not automatically be considered false alarms. Their labels and boxes need manual review.
- Pothole results were weak: YOLOv8s had TP=2, FP=10, FN=5; YOLO12s had TP=2, FP=9, FN=5. Some apparent false positives may be unannotated damage.

## Limitations

The source is a [four-class mirror](https://huggingface.co/datasets/dronefreak/RDD2022) of [RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547). The mirror retains only four target categories and re-splits original training images. Here, `normal` means **no annotation for those four categories**, not a manually verified undamaged road. The sample may overlap with the models' training data. Forty-eight images, with only about six or seven per scene, cannot support robust deployment estimates or a statistically meaningful model ranking. These figures validate the evaluation workflow and help identify errors; they are not independent-test accuracy. A formal evaluation needs previously unseen road images, manually reviewed image- and box-level labels, localization IoU/mAP, and confidence intervals.
