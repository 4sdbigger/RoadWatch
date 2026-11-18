"""Build EVALUATION.md from the saved evaluation results."""

import argparse
import json
from pathlib import Path

from evaluate_images import CLASSES


def percent(value):
    # Avoid rounding 93.749999... down to 93.7%.
    return "undefined" if value is None else f"{round(value * 100, 10):.1f}%"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


BASELINE = "Always-damaged baseline"


def always_positive(positives, images):
    """Scores for a trivial detector that marks every image as positive."""
    precision = positives / images if images else None
    recall = 1.0 if positives else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall else None)
    return {"TP": positives, "TN": 0, "FP": images - positives, "FN": 0,
            "precision": precision, "recall": recall, "f1": f1}


def render(snapshot, review_notes=""):
    run = snapshot["run"]
    summaries = snapshot["image_level"]["models"]
    box_models = snapshot["box_level"]["models"]
    map_models = snapshot["map"]["models"]
    settings = run["settings"]
    dataset = run["dataset"]
    selection_notes = []
    if dataset.get("selection_origin"):
        selection_notes.append(f"Selection origin: {dataset['selection_origin']}")
    if dataset.get("expansion_seed") is not None:
        selection_notes.append(f"Expansion seed: **{dataset['expansion_seed']}**.")
    if dataset.get("parent_sample_id"):
        selection_notes.append(f"Parent sample: `{dataset['parent_sample_id']}`.")
    display_names = {"yolov8s_seed0_best": "YOLOv8s", "yolo12s_seed0_best": "YOLO12s",
                     "yolo12m_seed0_best": "YOLO12m"}
    names = {s["model"]: display_names.get(s["model"], s["model"]) for s in summaries}
    model_names = ", ".join(names.values())
    rows = []
    for summary in summaries:
        m = summary["binary"]
        rows.append([names[summary['model']], *[m[k] for k in ("TP", "TN", "FP", "FN")],
                     *[percent(m[k]) for k in ("precision", "recall", "f1")]])
    first = summaries[0]
    m = always_positive(first["damaged_images"], first["images"])
    rows.append([BASELINE, *[m[k] for k in ("TP", "TN", "FP", "FN")],
                 *[percent(m[k]) for k in ("precision", "recall", "f1")]])
    sections = ["# RoadWatch Model Comparison",
                f"Evaluation date: {run['evaluation_date']} (Australia/Sydney).",
                f"{model_names} were evaluated on {summaries[0]['images']} images from RDD2022. "
                "Labels were checked against the official VOC annotations.",
                "## Dataset and settings",
                f"Selection seed: **{dataset['selection_seed']}**. The sample is listed "
                f"in `evaluation/sample.json`. Of the {summaries[0]['images']} images, "
                f"{summaries[0]['damaged_images']} "
                f"contain a target annotation and {summaries[0]['normal_images']} do not. "
                "The four target classes are D00, D10, D20 and D40. "
                f"The mirror and official labels differ on {run['dataset']['changed_labels']} images; "
                "all scores below use the official labels.",
                *selection_notes,
                f"Settings: confidence **{settings['confidence']}**, image size "
                f"**{settings['image_size']}**, NMS IoU **{settings['nms_iou']}**, max detections "
                f"**{settings['max_det']}**, device **{settings['device']}**. "
                "All models use the same images and settings, without retraining or augmentation.",
                "## Image-level damage presence",
                "An image is positive if it contains any target damage. This counts damage presence; "
                "a true positive can still have the wrong category or box location.",
                f"The {BASELINE.lower()} marks every image as damaged without running a model. "
                "Its precision equals the share of damaged images, so a model must exceed it "
                "to show that it separates damaged from undamaged roads rather than reflecting "
                "the class balance of the sample.",
                table(["Model", "TP", "TN", "FP", "FN", "Precision", "Recall", "F1"], rows)]
    class_rows = []
    for summary in summaries:
        for label in CLASSES:
            m = summary["by_class"][label]
            class_rows.append([names[summary['model']], label, *[m[k] for k in ("TP", "FP", "FN")],
                               *[percent(m[k]) for k in ("precision", "recall", "f1")]])
    for label in CLASSES:
        c = first["by_class"][label]
        m = always_positive(c["TP"] + c["FN"], first["images"])
        class_rows.append(["Always-present baseline", label, *[m[k] for k in ("TP", "FP", "FN")],
                           *[percent(m[k]) for k in ("precision", "recall", "f1")]])
    sections += ["## Image-level results by class",
                 "Each category is scored separately. Multiple boxes of one class in an image "
                 "count as one positive case. The always-present baseline marks every image as "
                 "containing the class.",
                 table(["Model", "Class", "TP", "FP", "FN", "Precision", "Recall", "F1"], class_rows)]
    box_rows, ap_rows = [], []
    for summary in summaries:
        name = summary["model"]
        m = box_models[name]["overall"]
        box_rows.append([names[name], *[m[k] for k in ("TP", "FP", "FN")],
                         *[percent(m[k]) for k in ("precision", "recall", "f1")]])
        ap = map_models[name]
        ap_rows.append([names[name], percent(ap["map50"]), percent(ap["map50_95"])])
    sections += ["## Bounding-box results",
                 f"A match requires the same class and IoU >= {settings['box_iou']}. "
                 "Matching is one-to-one, greedily selecting the highest IoU. Unmatched predictions "
                 "are FP and unmatched references are FN. Confidence is fixed at 0.25 for this check.",
                 table(["Model", "Matched", "Extra", "Missed", "Precision", "Recall", "F1"], box_rows),
                 "## Average precision",
                 "AP is calculated with the Ultralytics validator at confidence 0.001. "
                 "mAP50 uses IoU 0.50; mAP50-95 averages over IoU 0.50:0.05:0.95. "
                 f"Validation uses batch=1, rect=True, max_det=300 and NMS IoU={settings['nms_iou']}. "
                 "VOC xyxy coordinates are converted directly to normalized YOLO xywh, without "
                 "offset or clipping. These scores use Ultralytics AP, not the full COCO API evaluation.",
                 table(["Model", "mAP50", "mAP50-95"], ap_rows)]
    ap_class_rows = []
    for name in names:
        for label, ap in map_models[name]["by_class"].items():
            ap_class_rows.append([names[name], label, percent(ap["ap50"]), percent(ap["ap50_95"])])
    sections += [table(["Model", "Class", "AP50", "AP50-95"], ap_class_rows),
                 "## Running the experiment",
                 "Use Python 3.12, install `requirements-evaluation.txt`, and place the model "
                 "weights in the project root. Then run:",
                 "```powershell\npython prepare_evaluation.py\npython run_evaluation.py\n```",
                 "Skip preparation if the images and labels are already present. Results are saved "
                 "to `outputs/evaluation/`; older results are backed up in `outputs/evaluation_history/`. "
                 "The image list, data versions and checksums are stored in `evaluation/sample.json`.",
                 "| File | Contents |\n| --- | --- |\n"
                 "| `predictions.csv` | Per-image truth, predictions, categories, boxes and outcomes |\n"
                 "| `metrics.csv`, `summary.json` | Image-level overall/class/scene metrics and run metadata |\n"
                 "| `box_details.csv`, `box_summary.json` | Box matches, FP/FN and per-class counts |\n"
                 "| `map_summary.json` | Standard AP, class AP and validation settings |\n"
                 "| `run.json` | Settings, environment and file checksums |\n"
                 "| `report.md` | Evaluation report |",
                 "`evaluation/results.json` stores a copy of the results. "
                 "`python evaluation_report.py` builds this document from that file and the review notes. "
                 "See `DATA_SOURCES.md` for data and model attribution.",
                 "## Data and software versions",
                 f"Mirror revision: `{run['dataset']['revision']}`. Official Figshare file ID: "
                 f"`{run['dataset']['official_archive_file_id']}` (article version 1).",
                 table(["Input", "SHA-256"],
                       [["Selection", run["inputs"]["selection_sha256"]],
                        ["Corrected manifest", run["inputs"]["manifest_sha256"]],
                        ["Official annotation audit", run["inputs"]["annotations_sha256"]]] +
                       [[model["name"], model["sha256"]] for model in run["models"]]),
                 f"Python {run['environment']['python']}; "
                 f"Ultralytics {run['environment']['packages']['ultralytics']}; "
                 f"PyTorch {run['environment']['packages']['torch']}. "
                 f"Run ID: `{run['run_id']}`. Full environment details are in `run.json`.",
                 "## Limitations",
                 "The mirror's labelled test split was re-split from original training images and may "
                 "overlap the models' training data. The sample is also small and deliberately selected. "
                 "These results therefore cannot establish performance on unseen roads or a reliable "
                 "ranking of the models. `normal` means no official annotation for the target "
                 "classes; the road may still contain unlabelled damage.",
                 "An independent test set needs images from separate sources, reviewed class and box "
                 "labels, and a held-out split that is not used for tuning.",
                 "## Tuning and held-back data",
                 "The scores above use settings fixed before the input-size study; no setting was "
                 "chosen from these 100-image results. Input-size tuning (feedback C1, C2 and L1 in "
                 "`evaluation/INPUT_SIZE_FEEDBACK.md`) uses only the original 48 images "
                 "(`evaluation/history/rdd2022-48-seed20260928/sample.json`). The 52 images added "
                 "with the expansion seed are held back: they are not used to choose settings, and "
                 "any new default is checked on them and reported separately from the tuning images."]
    if review_notes.strip():
        sections += ["## Image review", review_notes.strip()]
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--notes", type=Path, default=Path("evaluation/REVIEW_NOTES.md"))
    parser.add_argument("--output", type=Path, default=Path("EVALUATION.md"))
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    args.output.write_text(render(snapshot, args.notes.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
