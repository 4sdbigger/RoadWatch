# RoadWatch AI

RoadWatch AI is a road damage detection project that uses pre-trained YOLO models to identify road damage in images and videos.

The system can detect different types of road damage, generate annotated images with bounding boxes, and provide detection statistics.

The project is currently a locally running prototype. Detection deduplication and comprehensive accuracy evaluation have not yet been completed.

## 1. Clone the Repository

Make sure Git and Python are installed and that you have access to the repository.

```bash
git clone https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02.git
cd G02
```

## 2. Environment Setup (Windows)

Open a terminal in the project directory and run the following commands one at a time:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ultralytics
```

The commands below use Python directly from the virtual environment, so manual activation is not required.

## 3. Download Models and Prepare Test Data

Model weights and test videos are not included in the GitLab repository and must be downloaded separately.

Place the following model weights in the project root directory:

- `yolov8s_seed0_best.pt` — YOLOv8s model
- `yolo12s_seed0_best.pt` — YOLO12s model (optional, for comparison)

**Model source:**

[YOLO RDD2022 Benchmark – Hugging Face](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main/yolo-rdd2022-benchmark)

These models have been trained for road damage detection using the RDD2022 dataset, rather than general-purpose object detection.

## 4. Image Detection

Create a folder named `test_images` in the project directory and add JPG, JPEG, or PNG images.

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

The image detection script identifies four categories of road damage:

| Category | Description |
|---|---|
| `longitudinal_crack` | Cracks running along the road |
| `transverse_crack` | Cracks running across the road |
| `alligator_crack` | Interconnected cracks forming a network pattern |
| `pothole` | Holes or depressions in the road surface |

## 5. Model Evaluation

The project includes an evaluation script for comparing YOLO models using labelled images.

### 5.1 Prepare Labelled Images

Place manually labelled images in the `test_images` folder.

Generate an annotation template:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --init-manifest
```

Open `test_images/labels.csv` and fill in the following fields:

- `scene`: The road scene or environment.
- `labels`: The road damage categories present in the image, separated by semicolons.
- `source` (optional): The source of the image.

Use `normal` only when none of the four target damage categories is present.

An empty label is not considered a normal road image.

### 5.2 Optional: Sample Images from RDD2022

If manually collected images are unavailable, the project provides a script to sample 48 images from an RDD2022 dataset mirror.

```powershell
.\.venv\Scripts\python.exe sample_rdd2022.py
```

**Dataset sources:**

- [RDD2022 Dataset – Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
- [RDD2022 Dataset Mirror – Hugging Face](https://huggingface.co/datasets/dronefreak/RDD2022)

The sampler checks each selected image against the official VOC XML, writes corrected labels to `test_images/labels.csv`, and preserves the original classes and boxes in `test_images/official_annotations.csv`. It does not overwrite an existing manifest or audit file. To correct an older mirror-labelled sample instead, run `python correct_rdd2022_labels.py --apply` after backing up its manifest.

**Important limitations:**

- The dataset mirror's labelled test split was created by re-splitting the original training images.
- It is not the official unlabelled RDD2022 test set.
- The `normal` label indicates that none of the four selected damage categories is annotated. It does not guarantee that the road is undamaged.
- Some images may contain visible cracks, road patches, or other damage that is not annotated.
- The sampled images may overlap with the model's training data.

Labels should therefore be reviewed before interpreting evaluation results.

### 5.3 Compare YOLO Models

After downloading both model weights, run:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --model yolov8s_seed0_best.pt --model yolo12s_seed0_best.pt --save-images
```

Default parameters:

- Confidence threshold: `0.25` (`--conf`)
- Input image size: `640` (`--imgsz`)

Evaluation results are saved in:

```text
outputs/evaluation/
```

The output includes:

| File | Description |
|---|---|
| `predictions.csv` | Ground truth labels, predictions, and TP/TN/FP/FN for each image |
| `metrics.csv` | Overall, per-class, and per-scene evaluation metrics |
| `summary.json` | Evaluation settings and complete metrics |
| Annotated images | Images with predicted bounding boxes (when `--save-images` is enabled) |

### 5.4 Evaluation Metrics

The evaluation calculates metrics including:

- **Precision:** The proportion of predicted positive cases that are correct.
- **Recall:** The proportion of actual positive cases detected.
- **F1-score:** The harmonic mean of precision and recall.

Formulas:

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1-score  = 2 × Precision × Recall / (Precision + Recall)
```

The metrics above are based on **image-level class presence**, not bounding-box location or Intersection over Union (IoU).

As a result, an image may count as a binary true positive even if the predicted road damage category is incorrect.

Undefined metric values are represented as `null`.

Additional experimental findings and limitations are documented in [EVALUATION.md](EVALUATION.md).

### 5.5 Check Bounding Boxes

After generating `outputs/evaluation/predictions.csv` and `test_images/official_annotations.csv`, run:

```powershell
.\.venv\Scripts\python.exe evaluate_boxes.py
```

This matches predictions one-to-one with official boxes of the same class at IoU >= 0.5. It writes `box_summary.json` and `box_details.csv` to `outputs/evaluation/`. This fixed-threshold check is not COCO mAP or an independent test estimate. The 48-image comparison and preliminary visual-review notes are in [EVALUATION.md](EVALUATION.md); dataset and model attribution is in [DATA_SOURCES.md](DATA_SOURCES.md). Model weights, test images, and generated outputs stay local and are not committed to G02.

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
| `--interval 0.3` | Processes a video frame approximately every 0.3 seconds |
| `--conf 0.25` | Sets the confidence threshold (default: 0.25) |
| `--model` | Specifies the YOLO model weights (default: YOLOv8s) |

Lowering the confidence threshold may increase the number of detected objects but can also increase false positives.

**Note:** The original video detection script only detects potholes. To enable detection of all supported categories, remove `classes=classes` from the model inference call if this argument is still present.

After processing, the terminal displays the output directory.

The generated results include:

- Annotated screenshots with bounding boxes.
- `detections.json`, containing timestamps, detected categories, confidence scores, and bounding-box coordinates.

## 7. Current Limitations

RoadWatch AI is still under development.

Current limitations include:

- Detection results may contain false positives or missed road damage.
- The same damage may be detected multiple times across different video frames.
- Image-level scores and a fixed-threshold box-IoU check are exploratory; standard mAP and an independent, manually reviewed test set are still needed.
- Some evaluation images may overlap with model training data.
- Detection performance may vary depending on lighting, road conditions, camera angle, and image quality.

Future improvements will focus on more reliable evaluation, reducing duplicate detections, and exploring practical road inspection applications.

## 8. Project Information

**Project:** RoadWatch AI  
**Course:** COMP3110 — UNSW Sydney  
**Group:** G02  
**Repository:** [COMP3110 G02 GitLab](https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02)

## 注意

- `0 candidate(s)` 表示该帧没有符合条件的检测结果，不代表程序出错，也不保证画面中没有损坏。
- 当前结果按帧记录，同一处损坏可能重复出现，不能直接把框的总数当作损坏数量。
- 权重和视频文件名必须与命令一致，注意 Windows 隐藏扩展名导致的 `test.mp4.mp4`。
- 不要提交 `.venv`、模型权重、视频、输出文件或 API 密钥。
