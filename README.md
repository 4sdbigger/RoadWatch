# RoadWatch AI

RoadWatch AI uses pre-trained YOLO models to detect road damage in images and videos. It saves annotated images, tracks damage across video frames, and compares model results against RDD2022 labels.

## 1. Clone the Repository

```bash
git clone https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02.git
cd G02
```

## 2. Environment Setup (Windows)

Run these commands from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ultralytics
```

The examples below use the virtual environment's Python executable.

## 3. Download Models and Prepare Test Data

Model weights and test videos are not included in the GitLab repository and must be downloaded separately.

Place the following model weights in the project root directory:

- `yolov8s_seed0_best.pt` — YOLOv8s model
- `yolo12s_seed0_best.pt` — YOLO12s model (optional, for comparison)

**Model source:**

[YOLO RDD2022 Benchmark – Hugging Face](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main/yolo-rdd2022-benchmark)

Both models were trained on RDD2022.

## 4. Image Detection

The default input folder is `test_images/`. JPG, JPEG and PNG files are supported. Use `--images-dir` for another folder; subdirectories are not scanned.

**Run detection using YOLOv8s:**

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt
```

**Run detection using YOLO12s:**

```powershell
.\.venv\Scripts\python.exe detect.py yolo12s_seed0_best.pt
```

Detection results are saved to:

```text
outputs/<model_name>/
```

To process the Australia samples:

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt --images-dir australia_test
```

| Parameter | Default | Description |
|---|---|---|
| Model filename | `yolov8s_seed0_best.pt` | Local model weights |
| `--images-dir` | `test_images` | Input image directory |
| `--output-dir` | `outputs/<model_name>` | Output folder |
| `--conf` | `0.25` | Confidence threshold, greater than 0 and at most 1 |
| `--imgsz` | `1280` | Inference image size, at least 32 |
| `--iou` | `0.3` | NMS IoU threshold, greater than 0 and at most 1 |
| `--device` | `cpu` | CPU or a supported CUDA GPU index, such as `0` |

To use the evaluation settings:

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt --images-dir australia_test --output-dir outputs/australia_640 --conf 0.25 --imgsz 640 --iou 0.7 --device cpu
```

Image detection defaults to `imgsz=1280` and `iou=0.3`; evaluation uses `640` and `0.7`. Output files are named `<original_filename>_detected.jpg`. Running again in the same folder replaces files with matching names. Input and output folders must differ.

The same function can be called from Python:

```python
from detect import detect_images

report = detect_images(images_dir="australia_test", output_dir="outputs/australia")
print(report["counts"])
```

Supported classes:

| Category | Description |
|---|---|
| `longitudinal_crack` | Cracks running along the road |
| `transverse_crack` | Cracks running across the road |
| `alligator_crack` | Interconnected cracks forming a network pattern |
| `pothole` | Holes or depressions in the road surface |

## 5. Model Evaluation

The comparison uses 48 RDD2022 images with labels from the official VOC XML. Results and limitations are in [EVALUATION.md](EVALUATION.md).

### 5.1 Dependencies

The evaluation uses Python 3.12 and CPU PyTorch:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
```

### 5.2 Prepare the Images

```powershell
.\.venv\Scripts\python.exe prepare_evaluation.py
```

`prepare_evaluation.py` downloads the images listed in `evaluation/sample.json` and reads their official annotations. The dataset version and file checksums are stored with the image list.

- `test_images/labels.csv`: image-level labels.
- `test_images/official_annotations.csv`: official classes and boxes, alongside the mirror labels.
- `test_images/provenance.json`: data versions and checksums.

Skip this command if the data is already prepared. Existing annotation files are not overwritten.

### 5.3 Run the Comparison

Place both `.pt` weights in the project root, then run:

```powershell
.\.venv\Scripts\python.exe run_evaluation.py
```

Settings: confidence `0.25`, image size `640`, NMS IoU `0.7`, up to 300 detections per image, CPU. AP is evaluated separately at confidence `0.001`, over IoU thresholds `0.50:0.05:0.95`.

Results are saved to `outputs/evaluation/`. Earlier results are backed up under `outputs/evaluation_history/`.

| File | Contents |
|---|---|
| `predictions.csv` | Per-image labels, detections/boxes and outcomes |
| `metrics.csv`, `summary.json` | Overall, per-class and per-scene image-level results |
| `box_details.csv`, `box_summary.json` | One-to-one same-class box matching at IoU >= 0.5 |
| `map_summary.json` | Overall and per-class AP50 and AP50-95 |
| `run.json` | Settings, environment and checksums |
| `report.md` | Evaluation report |
| Model subdirectories | Annotated reference images |

`evaluation/results.json` contains a copy of the results. `python evaluation_report.py` builds [EVALUATION.md](EVALUATION.md) from this file. Image review notes are kept in `evaluation/REVIEW_NOTES.md`.

### 5.4 Metrics

- Image-level binary precision/recall/F1 asks whether any of the four target damage categories is present. A true positive can still have a wrong class or a misplaced box.
- Image-level per-class metrics score each category independently.
- Box precision, recall and F1 use one-to-one, same-class matches at IoU >= 0.5.
- AP uses the Ultralytics validator across confidence and IoU thresholds, separately from the confidence-0.25 box check.
- `normal` means no official annotation for the four target classes, not a manually verified undamaged road. The sample may overlap model training data and cannot establish independent-test accuracy.

Data and model sources are listed in [DATA_SOURCES.md](DATA_SOURCES.md). Images, weights and detection outputs are excluded from Git.

### 5.5 Other Images

For a separate set of images, create an annotation template:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --init-manifest --images-dir independent_images --manifest independent_images/labels.csv
```

Fill `scene`, `source` and `labels` (`longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`, separated by semicolons; use `normal` only after review). Then run:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --manifest independent_images/labels.csv --model yolov8s_seed0_best.pt --model yolo12s_seed0_best.pt --conf 0.25 --imgsz 640 --iou 0.7 --output-dir outputs/independent_evaluation --save-images
```

This command evaluates image-level labels. Box metrics and AP also require bounding-box annotations. For an independent test, record the image sources and keep test images separate from images used for tuning.

## 6. Video Detection

Place a video file in the project root directory, for example:

```text
test.mp4
```

**Run detection using YOLOv8s:**

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --interval 0.3
```

**Run detection using YOLO12s:**

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --model yolo12s_seed0_best.pt --interval 0.3
```

### Parameters

| Parameter | Description |
|---|---|
| `--interval 0.3` | Saves a debug screenshot approximately every 0.3 seconds; tracking processes every frame |
| `--conf 0.25` | Sets the confidence threshold (default: 0.25) |
| `--model` | Specifies the YOLO model weights (default: YOLOv8s) |

Lowering the confidence threshold may increase the number of detected objects but can also increase false positives.

The current video script tracks all supported damage categories. `--min-hits` filters short tracks; optional `--relink-window START:END` merges compatible fragments only within manually verified static-camera shots.

After processing, the terminal displays the output directory.

The generated results include:

- Annotated screenshots with bounding boxes.
- `detections.json`, containing timestamps, detected categories, confidence scores, and bounding-box coordinates.

## 7. Current Limitations

- Lighting, viewing angle and image quality can cause false positives and missed damage.
- Tracking reduces repeated counts, but a lost track can receive a new ID. Static-shot relinking is only suitable for fixed-camera sections without scene cuts.
- The 48-image evaluation is small and may overlap with model training data. An independent, manually reviewed test set is still needed.

## 8. Project Information

**Project:** RoadWatch AI  
**Course:** COMP3110 — UNSW Sydney  
**Group:** G02  
**Repository:** [COMP3110 G02 GitLab](https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02)

## Notes

- `0 candidate(s)` means no detection passed the threshold in that frame.
- Frame-level box counts and confirmed track counts measure different things; neither guarantees the number of distinct physical defects.
