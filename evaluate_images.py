"""Image-level evaluation of road damage detections."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


CLASSES = (
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
)
ALIASES = {
    "d00": "longitudinal_crack",
    "d10": "transverse_crack",
    "d20": "alligator_crack",
    "d40": "pothole",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def normalize_label(value):
    label = value.strip().lower().replace("-", "_").replace(" ", "_")
    label = ALIASES.get(label, label)
    if label not in CLASSES and label != "normal":
        raise ValueError(f"Unknown label: {value!r}")
    return label


def parse_labels(value):
    labels = {normalize_label(part) for part in value.split(";") if part.strip()}
    if not labels:
        raise ValueError("Labels cannot be empty; use 'normal' for a clean road")
    if "normal" in labels:
        if len(labels) != 1:
            raise ValueError("'normal' cannot be combined with damage labels")
        return set()
    return labels


def init_manifest(images_dir, manifest):
    images = sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"No JPG, JPEG, or PNG images in {images_dir}")
    if manifest.exists():
        raise FileExistsError(f"Manifest already exists: {manifest}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "scene", "source", "labels"])
        writer.writeheader()
        for image in images:
            writer.writerow({
                "image": Path(os.path.relpath(image, manifest.parent)).as_posix(),
                "scene": "",
                "source": "",
                "labels": "",
            })
    return len(images)


def load_manifest(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"image", "labels"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs image and labels columns")
        samples = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            raw_path = (row["image"] or "").strip()
            if not raw_path:
                raise ValueError(f"Line {line}: image path is empty")
            image = (manifest.parent / raw_path).resolve()
            if image in seen:
                raise ValueError(f"Line {line}: duplicate image {raw_path}")
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Line {line}: missing or unsupported image {raw_path}")
            try:
                truth = parse_labels(row["labels"] or "")
            except ValueError as exc:
                raise ValueError(f"Line {line}: {exc}") from exc
            seen.add(image)
            samples.append({
                "image": raw_path,
                "path": image,
                "scene": (row.get("scene") or "unspecified").strip() or "unspecified",
                "source": (row.get("source") or "").strip(),
                "truth": truth,
            })
    if not samples:
        raise ValueError("Manifest has no images")
    return samples


def new_counts():
    return {key: 0 for key in ("TP", "TN", "FP", "FN")}


def record(counts, expected, predicted):
    if expected and predicted:
        counts["TP"] += 1
        return "TP"
    if expected:
        counts["FN"] += 1
        return "FN"
    if predicted:
        counts["FP"] += 1
        return "FP"
    counts["TN"] += 1
    return "TN"


def metrics(counts):
    tp, tn, fp, fn = (counts[key] for key in ("TP", "TN", "FP", "FN"))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    total = tp + tn + fp + fn
    return {**counts, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / total if total else None}


def score_sample(truth, predicted):
    binary = new_counts()
    outcome = record(binary, bool(truth), bool(predicted))
    return {
        "binary_outcome": outcome,
        "correct_classes": sorted(truth & predicted),
        "missed_classes": sorted(truth - predicted),
        "extra_classes": sorted(predicted - truth),
    }


def detections_from_result(result, names):
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        label = normalize_label(names[class_id])
        if label == "normal":
            raise ValueError("A detection model cannot emit a 'normal' box")
        detections.append({
            "label": label,
            "confidence": round(float(box.conf.item()), 4),
            "box": [round(float(value), 1) for value in box.xyxy[0].tolist()],
        })
    return detections


def evaluate_model(model_path, samples, confidence, image_size, output_dir, save_images,
                   nms_iou=0.7, device="cpu"):
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    model_name = model_path.stem
    binary_counts = new_counts()
    class_counts = {label: new_counts() for label in CLASSES}
    scene_counts = defaultdict(new_counts)
    rows = []

    for index, sample in enumerate(samples, start=1):
        result = model(str(sample["path"]), conf=confidence, imgsz=image_size,
                       iou=nms_iou, device=device, max_det=300, augment=False,
                       quantize=32, verbose=False)[0]
        detections = detections_from_result(result, model.names)
        predicted = {item["label"] for item in detections}
        truth = sample["truth"]
        comparison = score_sample(truth, predicted)
        record(binary_counts, bool(truth), bool(predicted))
        record(scene_counts[sample["scene"]], bool(truth), bool(predicted))
        for label in CLASSES:
            record(class_counts[label], label in truth, label in predicted)

        if save_images:
            image_dir = output_dir / model_name / "annotated"
            image_dir.mkdir(parents=True, exist_ok=True)
            result.save(filename=str(image_dir / f"{index:04d}_{sample['path'].stem}.jpg"))

        rows.append({
            "model": model_name,
            "image": sample["image"],
            "scene": sample["scene"],
            "source": sample["source"],
            "truth": ";".join(sorted(truth)) or "normal",
            "predicted": ";".join(sorted(predicted)) or "normal",
            **{key: ";".join(comparison[key]) for key in
               ("correct_classes", "missed_classes", "extra_classes")},
            "binary_outcome": comparison["binary_outcome"],
            "detections": json.dumps(detections, ensure_ascii=False),
        })

    return rows, {
        "model": model_name,
        "images": len(samples),
        "normal_images": sum(not sample["truth"] for sample in samples),
        "damaged_images": sum(bool(sample["truth"]) for sample in samples),
        "binary": metrics(binary_counts),
        "by_class": {label: metrics(counts) for label, counts in class_counts.items()},
        "by_scene": {scene: metrics(counts) for scene, counts in sorted(scene_counts.items())},
    }


def write_results(rows, summaries, output_dir, confidence, image_size, run_metadata=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metric_rows = []
    for summary in summaries:
        for scope, groups in (("binary", {"damage": summary["binary"]}),
                              ("class", summary["by_class"]),
                              ("scene", summary["by_scene"])):
            for label, values in groups.items():
                metric_rows.append({"model": summary["model"], "scope": scope,
                                    "label": label, **values})
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    report = {
        "unit": "image-level presence of each class; box location is not scored",
        "confidence_threshold": confidence,
        "image_size": image_size,
        "models": summaries,
    }
    if run_metadata is not None:
        report["run"] = run_metadata
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("test_images/labels.csv"))
    parser.add_argument("--init-manifest", action="store_true",
                        help="Create an unlabelled CSV from --images-dir; fill labels before evaluating")
    parser.add_argument("--images-dir", type=Path, default=Path("test_images"))
    parser.add_argument("--model", type=Path, action="append",
                        help="Model weights; pass once per model")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()

    if args.init_manifest:
        count = init_manifest(args.images_dir.resolve(), args.manifest.resolve())
        print(f"Created {args.manifest} with {count} images. Fill scene and labels before evaluating.")
        return

    if not args.model:
        parser.error("Provide at least one --model")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")
    if not 0 < args.iou <= 1:
        parser.error("--iou must be in (0, 1]")
    models = [path.resolve() for path in args.model]
    if len({path.stem for path in models}) != len(models):
        parser.error("Model filenames must have distinct stems")
    for path in models:
        if not path.is_file():
            parser.error(f"Model not found: {path}")

    samples = load_manifest(args.manifest.resolve())
    rows = []
    summaries = []
    for model_path in models:
        model_rows, summary = evaluate_model(
            model_path, samples, args.conf, args.imgsz, args.output_dir, args.save_images,
            args.iou, args.device
        )
        rows.extend(model_rows)
        summaries.append(summary)
        binary = summary["binary"]
        print(f"{summary['model']}: TP={binary['TP']} FP={binary['FP']} "
              f"FN={binary['FN']} TN={binary['TN']} "
              f"precision={binary['precision']} recall={binary['recall']}")
    write_results(rows, summaries, args.output_dir, args.conf, args.imgsz,
                  {"nms_iou": args.iou, "device": args.device, "max_det": 300})
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
