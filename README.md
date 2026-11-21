# RoadWatch AI

RoadWatch AI uses pre-trained YOLO models to detect road damage in images and videos. It saves annotated images, tracks damage across video frames, and compares model results against RDD2022 labels.

The project supports YOLOv8s, YOLO12s and YOLO12m, with four damage classes:

| Category | Description |
|---|---|
| `longitudinal_crack` | Cracks running along the road |
| `transverse_crack` | Cracks running across the road |
| `alligator_crack` | Interconnected cracks forming a network pattern |
| `pothole` | Holes or depressions in the road surface |

## 1. Clone the Repository

```bash
git clone https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02.git
cd G02
```

## 2. Environment Setup (Windows)

Use Python 3.12. Run these commands in PowerShell from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip install lap==0.5.13
```

The requirements file pins the package versions used for the saved evaluation. `lap` is also needed for video tracking. The examples below use the virtual environment's Python executable, so activating the environment is optional. Detection runs on CPU by default.

## 3. Models and Input Files

Model weights and test videos are not included in the GitLab repository and must be downloaded separately.

Place the following model weights in the project root directory:

- `yolov8s_seed0_best.pt` — YOLOv8s model
- `yolo12s_seed0_best.pt` — YOLO12s model
- `yolo12m_seed0_best.pt` — YOLO12m model

**Model source:**

[YOLO RDD2022 Benchmark – Hugging Face](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main/yolo-rdd2022-benchmark)

All three models were trained on RDD2022. The full comparison uses all three weights; individual image and video commands only need the selected model.

Keep the filenames exactly as listed above, without download suffixes such as ` (1)`.

- `australia_test/` contains 12 sample images included in the repository. These can be used for a first run; they have no ground-truth labels for scoring accuracy.
- `test_images/` is the separate 100-image evaluation set. It is downloaded by `prepare_evaluation.py` in Section 5 and is not included in Git.
- For video detection, supply a local video such as `test.mp4`. Videos are not included in the repository.

## 4. Image Detection

### Local web interface

RoadWatch also has a local browser interface for image and video detection and the saved three-model evaluation. After installing the dependencies above, start it from the project directory:

```powershell
.\.venv\Scripts\python.exe web_app.py
```

Open `http://127.0.0.1:8000` in your browser. Choose a JPG, PNG, MP4, AVI or MOV file (up to 200 MB), a model, and detection settings. Image results show annotated photos and candidate counts. Video results show per-track screenshots and confirmed track counts. The interface uses the existing `detect.py` and `detect_video.py` scripts; it does not change their model logic. It reads the saved evaluation from `evaluation/results.json` without rerunning the models.

Place the selected `.pt` weight in the project root before starting an analysis. The evaluation page remains available without weights. Uploads and generated results stay under the ignored `outputs/` directory on this computer. The server listens only on `127.0.0.1` and is intended for local use.


The commands below use the included `australia_test/` images. JPG, JPEG and PNG files are supported; subdirectories are not scanned. If `--images-dir` is omitted, the script uses `test_images/`, which must be prepared first.

**Run detection using YOLOv8s:**

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt --images-dir australia_test --imgsz 640 --iou 0.7
```

**Run detection using YOLO12s:**

```powershell
.\.venv\Scripts\python.exe detect.py yolo12s_seed0_best.pt --images-dir australia_test --imgsz 640 --iou 0.7
```

**Run detection using YOLO12m:**

```powershell
.\.venv\Scripts\python.exe detect.py yolo12m_seed0_best.pt --images-dir australia_test --imgsz 640 --iou 0.7
```

Detection results are saved to:

```text
outputs/<model_name>/<run_id>/
```

| Parameter | Default | Description |
|---|---|---|
| Model filename | `yolov8s_seed0_best.pt` | Local model weights |
| `--images-dir` | `test_images` | Input image directory |
| `--output-dir` | `outputs/<model_name>` | Parent folder; each run creates a separate subfolder |
| `--conf` | `0.25` | Confidence threshold, greater than 0 and at most 1 |
| `--imgsz` | `640` | Inference image size, at least 32 |
| `--iou` | `0.3` | NMS IoU threshold, greater than 0 and at most 1 |
| `--device` | `cpu` | CPU or a supported CUDA GPU index, such as `0` |

To choose a different output parent folder:

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt --images-dir australia_test --output-dir outputs/australia_640 --conf 0.25 --imgsz 640 --iou 0.7 --device cpu
```

Image detection defaults to `imgsz=640` and `iou=0.3`; evaluation uses `640` and `0.7`. The 640 default follows the [L1 input-size decision](evaluation/INPUT_SIZE_FEEDBACK.md). Each run creates a unique subfolder named with a UTC timestamp and a random suffix, including when `--output-dir` is supplied. The terminal prints the full result path. Input and output parent folders must differ.

Each run contains annotated images named `<original_filename>_detected.jpg` and `detections.json`. The JSON records the model and input paths, parameters, run times, category counts, and each image's classes, confidence scores and box coordinates. Images without detections have an empty detection list. Failed or interrupted runs save completed image records with a `failed` or `interrupted` status; only a finished run has status `completed`.

Image counts are detection-box counts. The same physical damage can appear in more than one image and be counted again.

The same function can be called from Python:

```python
from detect import detect_images

report = detect_images(images_dir="australia_test", output_dir="outputs/australia",
                       imgsz=640, iou=0.7)
print(report["counts"])
print(report["output_dir"])
```

## 5. Model Evaluation

The comparison uses 100 RDD2022 images with labels from the official VOC XML. The original 48 images are retained, with 52 additional images selected using seed `20261109`. Results and limitations are in [EVALUATION.md](EVALUATION.md). The earlier 48-image selection, scores and report are preserved in `evaluation/history/rdd2022-48-seed20260928/`.

### 5.1 Prepare the Images

After installing the dependencies in Section 2, download the evaluation data:

```powershell
.\.venv\Scripts\python.exe prepare_evaluation.py
```

`prepare_evaluation.py` downloads the images listed in `evaluation/sample.json` and reads their official annotations. The dataset version and file checksums are stored with the image list.

- `test_images/labels.csv`: image-level labels.
- `test_images/official_annotations.csv`: official classes and boxes, alongside the mirror labels.
- `test_images/provenance.json`: data versions and checksums.

Skip this command if the data is already prepared. Existing annotation files are not overwritten.

If you previously downloaded the 48-image selection, restore the expanded selection into a fresh folder and pass its annotations to the evaluator:

```powershell
.\.venv\Scripts\python.exe prepare_evaluation.py --output-dir test_images/expanded100
.\.venv\Scripts\python.exe run_evaluation.py --manifest test_images/expanded100/labels.csv --annotations test_images/expanded100/official_annotations.csv
```

### 5.2 Run the Comparison

Place all three `.pt` weights in the project root, then run:

```powershell
.\.venv\Scripts\python.exe run_evaluation.py
```

To compare a smaller selection, repeat `--model` for each model:

```powershell
.\.venv\Scripts\python.exe run_evaluation.py --model yolov8s_seed0_best.pt --model yolo12s_seed0_best.pt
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

The run also updates `evaluation/results.json` and [EVALUATION.md](EVALUATION.md). To rebuild the report from the saved results without running the models:

```powershell
.\.venv\Scripts\python.exe evaluation_report.py
```

Image review notes are kept in `evaluation/REVIEW_NOTES.md`.

### 5.3 Metrics

- Image-level binary precision/recall/F1 asks whether any of the four target damage categories is present. A true positive can still have a wrong class or a misplaced box.
- Image-level per-class metrics score each category independently.
- Box precision, recall and F1 use one-to-one, same-class matches at IoU >= 0.5.
- AP uses the Ultralytics validator across confidence and IoU thresholds, separately from the confidence-0.25 box check.
- `normal` means no official annotation for the four target classes, not a manually verified undamaged road. The sample may overlap model training data and cannot establish independent-test accuracy.

Data and model sources are listed in [DATA_SOURCES.md](DATA_SOURCES.md). The downloaded evaluation images, model weights and detection outputs are excluded from Git; the `australia_test/` sample images are included.

### 5.4 Other Images

Place a separate set of images in `independent_images/`, then create an annotation template:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --init-manifest --images-dir independent_images --manifest independent_images/labels.csv
```

Fill `scene`, `source` and `labels` (`longitudinal_crack`, `transverse_crack`, `alligator_crack`, `pothole`, separated by semicolons; use `normal` only after review). Then run:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --manifest independent_images/labels.csv --model yolov8s_seed0_best.pt --model yolo12s_seed0_best.pt --model yolo12m_seed0_best.pt --conf 0.25 --imgsz 640 --iou 0.7 --output-dir outputs/independent_evaluation --save-images
```

This command evaluates image-level labels. Box metrics and AP also require bounding-box annotations. For an independent test, record the image sources and keep test images separate from images used for tuning.

## 6. Video Detection

Place a video file in the project root directory, for example:

```text
test.mp4
```

**Run detection using YOLOv8s:**

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --model yolov8s_seed0_best.pt --imgsz 640 --iou 0.7 --interval 0.3
```

**Run detection using YOLO12s:**

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --model yolo12s_seed0_best.pt --imgsz 640 --iou 0.7 --interval 0.3
```

**Run detection using YOLO12m:**

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --model yolo12m_seed0_best.pt --imgsz 640 --iou 0.7 --interval 0.3
```

Replace `test.mp4` with your video path. Use quotes for paths containing spaces. Image detection takes the model filename as a positional argument; video detection uses `--model`.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `--model` | `yolov8s_seed0_best.pt` | Local model weights |
| `--interval` | `0.5` | Debug screenshot interval in seconds; tracking processes every frame |
| `--conf` | `0.25` | Detection confidence threshold |
| `--imgsz` | `640` | Inference image size |
| `--iou` | `0.3` | NMS IoU threshold; examples above use 0.7 |
| `--device` | `cpu` | CPU or a supported CUDA GPU index |
| `--min-hits` | `3` | Minimum observed frames before a track is counted |
| `--relink-window START:END` | Disabled | Optional static-camera interval in seconds for merging compatible track fragments |

Lowering the confidence threshold may increase the number of detected objects but can also increase false positives.

BoT-SORT tracks all four damage classes across frames. Increasing `--interval` saves fewer debug screenshots; it does not skip tracking frames. CPU processing can be slower than video playback.

`--min-hits` filters short tracks. Confirmed track counts are not guaranteed to equal the number of distinct physical defects: a lost track can return with a new ID. Optional `--relink-window START:END` merges compatible fragments only within manually verified fixed-camera shots, without cuts, pans, zooms or driving-camera movement. Repeat the option for separate static shots. Leave it disabled for moving-camera footage.

Each run creates a separate `outputs/video_<run_id>/` folder and prints its location. It contains:

| Output | Contents |
|---|---|
| `frame_*.jpg` | Annotated debug screenshots at the selected interval |
| `events/` | Best-confidence screenshot per track, including short unconfirmed tracks |
| `detections.json` | Settings, sampled detections, track summaries, counts and run status |
| `frame_tracks.jsonl` | Tracker output for every processed frame, including frames with no tracks |
| `tracker_config.yaml` | Tracker settings used for this run |
| `deduplicated_events/` | One screenshot per confirmed merged event, only when relinking is enabled |

The script saves screenshots and detection records; it does not export an annotated video. In the terminal, `visible` is the number of boxes returned for the current frame and `confirmed track(s)` is the cumulative count meeting `--min-hits`.

## 7. Checks

Run the automated checks from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe detect_video.py --self-test
```

These check image output handling, evaluation calculations and video counting/relinking logic. They do not measure detection accuracy on real footage.

## 8. Current Limitations

- Lighting, viewing angle and image quality can cause false positives and missed damage.
- Tracking reduces repeated counts, but a lost track can receive a new ID. Static-shot relinking is only suitable for fixed-camera sections without scene cuts.
- The 100-image evaluation is small and may overlap with model training data. An independent, manually reviewed test set is still needed.

### Differences between the demo and this submission

| Area | In this repository |
| --- | --- |
| Model weights, videos, evaluation images | Not included in Git. Download the weights as described in Section 3 and run `prepare_evaluation.py` for the evaluation images. Supply your own video. |
| Web interface | Runs only on `127.0.0.1` on the local computer. It is not deployed online. |
| Video output | Saves annotated screenshots and JSON records, not an annotated video file. |
| Track relinking | Disabled by default. `--relink-window` intervals must be checked manually for each video. |
| Input-size study | C1, C2 and L1 are complete. L1 keeps input size 640. The rerun commands are in `evaluation/INPUT_SIZE_FEEDBACK.md`. |
| Evaluation scores | `EVALUATION.md` shows the saved 100-image run. Re-running needs the three weights. Use the pinned versions in `requirements-evaluation.txt` to match the saved environment. |
| Debug and mentor outputs | Files under `outputs/` and `work/` (presentation builds, missed-example reviews, the C1 script) are local working files and are not tracked. |

## 9. Project Information

**Project:** RoadWatch AI  
**Course:** COMP3110 — UNSW Sydney  
**Group:** G02  
**Repository:** [COMP3110 G02 GitLab](https://gitlab.cse.unsw.edu.au/coursework/comp3110/26t3/students/groups/G02)

### Task ownership

Based on the commit history.

| Member | Main responsibilities | Key files |
| --- | --- | --- |
| Jiamin Ren | Image detection and output records; video tracking, counting and relinking; adding YOLO12m; mAP evaluation; reproducible evaluation pipeline and report generation; expansion from 48 to 100 images; input-size study C1; review of the joint L1 input-size decision; setup and usage documentation | `detect.py`, `detect_video.py`, `evaluate_map.py`, `prepare_evaluation.py`, `run_evaluation.py`, `evaluation_report.py`, `evaluation/INPUT_SIZE_FEEDBACK.md`, `README.md` |
| Yuxing Xie | Original RDD2022 sampling and image-level evaluation; correction against official VOC labels; box-level evaluation; local web interface and always-damaged baseline display; image review notes; input-size study C2 and the joint L1 input-size decision | `sample_rdd2022.py`, `rdd2022_official.py`, `correct_rdd2022_labels.py`, `evaluate_images.py`, `evaluate_boxes.py`, `compare_input_sizes.py`, `web_app.py`, `web/`, `evaluation/INPUT_SIZE_FEEDBACK.md`, `evaluation/REVIEW_NOTES.md` |

`.mailmap` merges each member's two UNSW email addresses so `git shortlog -sne` shows one entry per person.
