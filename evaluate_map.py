"""Evaluate detection AP with the Ultralytics validator."""

import json
import shutil
from pathlib import Path

from evaluate_images import CLASSES, normalize_label
from evaluate_boxes import valid_box
from rdd2022_official import TARGET_CLASSES


def yolo_box(box, width, height):
    if not valid_box(box) or not (0 <= box[0] < box[2] <= width and
                                0 <= box[1] < box[3] <= height):
        raise ValueError(f"Invalid/out-of-image reference box: {box}, image={width}x{height}")
    x1, y1, x2, y2 = box
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def make_dataset(samples, annotation_rows, output_dir):
    from PIL import Image
    import yaml

    annotations = {row["image"]: json.loads(row["official_objects"]) for row in annotation_rows}
    if len(annotations) != len(annotation_rows) or set(annotations) != {s['image'] for s in samples}:
        raise ValueError("mAP annotations must cover the exact manifest image set")
    images = output_dir / "images" / "val"
    labels = output_dir / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for sample in samples:
        name = Path(sample["image"]).name
        with Image.open(sample["path"]) as image:
            width, height = image.size
        lines = []
        for obj in annotations[sample["image"]]:
            if obj["class"] not in TARGET_CLASSES:
                continue
            class_id = CLASSES.index(TARGET_CLASSES[obj["class"]])
            coordinates = yolo_box(obj["box"], width, height)
            lines.append(f"{class_id} " + " ".join(f"{v:.10f}" for v in coordinates))
        shutil.copyfile(sample["path"], images / name)
        (labels / Path(name).with_suffix(".txt")).write_text("\n".join(lines) + ("\n" if lines else ""),
                                                          encoding="utf-8")
    config = {"train": "images/val", "val": "images/val",
              "names": dict(enumerate(CLASSES))}
    path = output_dir / "dataset.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def evaluate_map(model_paths, samples, annotation_rows, output_dir, image_size=640,
                 nms_iou=0.7, device="cpu"):
    from ultralytics import YOLO

    dataset = make_dataset(samples, annotation_rows, output_dir / "map_dataset")
    results = {}
    for model_path in model_paths:
        model = YOLO(str(model_path))
        if tuple(normalize_label(model.names[i]) for i in range(len(model.names))) != CLASSES:
            raise ValueError(f"Model class order differs from the AP dataset: {model_path}")
        # Keep low-confidence predictions for the precision-recall curve.
        metrics = model.val(data=str(dataset.resolve()), split="val", imgsz=image_size,
                            conf=0.001, iou=nms_iou, device=device, batch=1, workers=0,
                            max_det=300, quantize=32, augment=False, rect=True,
                            plots=False, save_json=False, verbose=False,
                            project=str((output_dir / "map_validation").resolve()),
                            name=model_path.stem, exist_ok=False)
        by_class = {CLASSES[int(class_id)]: {"ap50": float(metrics.box.ap50[i]),
                                          "ap50_95": float(metrics.box.ap[i])}
                    for i, class_id in enumerate(metrics.box.ap_class_index)}
        results[model_path.stem] = {"images": len(samples), "map50": float(metrics.box.map50),
                                    "map50_95": float(metrics.box.map), "by_class": by_class,
                                    "speed_ms_per_image": metrics.speed}
    summary = {"implementation": "Ultralytics detection validator",
               "iou_thresholds": [round(0.5 + i * 0.05, 2) for i in range(10)],
               "confidence_floor": 0.001, "nms_iou": nms_iou, "max_det": 300,
               "batch": 1, "rect": True, "image_size": image_size,
               "coordinates": "Official VOC xyxy used directly, no offset or clipping; converted to normalized xywh",
               "models": results}
    (output_dir / "map_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
