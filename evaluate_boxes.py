"""Score saved predictions against official RDD2022 boxes."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from rdd2022_official import TARGET_CLASSES


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4 and
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) and
            box[2] > box[0] and box[3] > box[1])


def match_boxes(truth, predicted, threshold):
    pairs = sorted(((iou(t["box"], p["box"]), ti, pi)
                    for ti, t in enumerate(truth) for pi, p in enumerate(predicted)
                    if t["label"] == p["label"]), reverse=True)
    used_truth, used_predicted, matches = set(), set(), []
    for overlap, ti, pi in pairs:
        if overlap < threshold:
            break
        if ti not in used_truth and pi not in used_predicted:
            matches.append((ti, pi, overlap))
            used_truth.add(ti)
            used_predicted.add(pi)
    return matches, used_truth, used_predicted


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def rates(counts):
    tp, fp, fn = (counts[k] for k in ("TP", "FP", "FN"))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None if precision is None or recall is None else (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate(annotation_rows, prediction_rows, threshold):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    annotations = {}
    for row in annotation_rows:
        image = row["image"]
        if image in annotations:
            raise ValueError(f"Duplicate annotation: {image}")
        objects = json.loads(row["official_objects"])
        truth = [{"label": TARGET_CLASSES[obj["class"]], "box": obj["box"]}
                 for obj in objects if obj["class"] in TARGET_CLASSES]
        if any(not valid_box(obj["box"]) for obj in truth):
            raise ValueError(f"Invalid annotation box: {image}")
        annotations[image] = truth

    if not annotations or not prediction_rows:
        raise ValueError("Annotations and predictions must not be empty")
    # Missing rows would leave some reference boxes unscored.
    expected_images = set(annotations)
    images_by_model = defaultdict(set)
    for row in prediction_rows:
        images_by_model[row["model"]].add(row["image"])
    for model, images in images_by_model.items():
        if images != expected_images:
            raise ValueError(f"Incomplete image coverage for {model}: "
                             f"missing={sorted(expected_images - images)}, "
                             f"unexpected={sorted(images - expected_images)}")

    counts = defaultdict(lambda: defaultdict(Counter))
    details, seen = [], set()
    for row in prediction_rows:
        model, image = row["model"], row["image"]
        if (model, image) in seen or image not in annotations:
            raise ValueError(f"Duplicate prediction or missing annotation: {model} {image}")
        seen.add((model, image))
        truth = annotations[image]
        predicted = json.loads(row["detections"])
        if any(not valid_box(p["box"]) or p["label"] not in TARGET_CLASSES.values()
               for p in predicted):
            raise ValueError(f"Invalid prediction: {model} {image}")
        matches, used_truth, used_predicted = match_boxes(truth, predicted, threshold)
        for ti, pi, overlap in matches:
            label = truth[ti]["label"]
            counts[model][label]["TP"] += 1
            details.append([model, image, "TP", label, json.dumps(truth[ti]["box"]),
                            json.dumps(predicted[pi]["box"]), predicted[pi]["confidence"],
                            round(overlap, 4), "", ""])
        for ti, obj in enumerate(truth):
            if ti in used_truth:
                continue
            nearest = max(((iou(obj["box"], p["box"]), p["label"]) for p in predicted),
                          default=(0.0, ""))
            counts[model][obj["label"]]["FN"] += 1
            details.append([model, image, "FN", obj["label"], json.dumps(obj["box"]),
                            "", "", "", nearest[1], round(nearest[0], 4)])
        for pi, obj in enumerate(predicted):
            if pi in used_predicted:
                continue
            nearest = max(((iou(obj["box"], t["box"]), t["label"]) for t in truth),
                          default=(0.0, ""))
            counts[model][obj["label"]]["FP"] += 1
            details.append([model, image, "FP", obj["label"], "", json.dumps(obj["box"]),
                            obj["confidence"], "", nearest[1], round(nearest[0], 4)])

    models = {}
    for model in sorted({model for model, _ in seen}):
        by_class = {label: rates(counts[model][label]) for label in TARGET_CLASSES.values()}
        overall = Counter()
        for label_counts in counts[model].values():
            overall.update(label_counts)
        models[model] = {"images": sum(name == model for name, _ in seen),
                         "overall": rates(overall), "by_class": by_class}
    return models, details


def write_results(models, details, output_dir, threshold, provenance=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"iou_threshold": threshold, "matching": "one-to-one, same-class, highest IoU first",
               "models": models}
    if provenance is not None:
        summary["inputs"] = provenance
    (output_dir / "box_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "box_details.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "image", "status", "class", "reference_box", "predicted_box",
                         "confidence", "iou", "nearest_class", "nearest_iou"])
        writer.writerows(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("test_images/official_annotations.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/evaluation/predictions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    models, details = evaluate(read_csv(args.annotations), read_csv(args.predictions), args.iou)
    from prepare_evaluation import sha256
    write_results(models, details, args.output_dir, args.iou,
                  {"annotations_sha256": sha256(args.annotations),
                   "predictions_sha256": sha256(args.predictions)})
    for model, result in models.items():
        print(model, result["overall"])


if __name__ == "__main__":
    main()
