"""Compare YOLO12m at 640 and 1280 on the fixed RDD2022 48-image sample."""

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from evaluate_boxes import evaluate as score_boxes
from evaluate_boxes import read_csv, write_results as write_boxes
from evaluate_images import detections_from_result
from prepare_evaluation import sha256
from run_evaluation import verify_inputs


def draw_case(image, truth, detections, title):
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for obj in truth:
        if obj["class"] == "D40":
            draw.rectangle(obj["box"], outline="#00d36e", width=4)
            draw.text((obj["box"][0], max(0, obj["box"][1] - 14)), "official pothole", fill="#00a858")
    for obj in detections:
        color = "#ff593f" if obj["label"] == "pothole" else "#3286ff"
        draw.rectangle(obj["box"], outline=color, width=3)
        draw.text((obj["box"][0], obj["box"][1]), obj["label"], fill=color)
    draw.rectangle((0, 0, min(canvas.width, 360), 24), fill="#ffffff")
    draw.text((8, 5), title, fill="#111111")
    return canvas


def compare(model_path, selection, snapshot_path, manifest, annotations_path, output_dir, device):
    from ultralytics import YOLO

    pinned, samples, annotation_rows = verify_inputs(selection, manifest, annotations_path)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    expected_weight = next(item["sha256"] for item in snapshot["run"]["models"]
                           if item["name"] == model_path.name)
    weight_hash = sha256(model_path)
    if weight_hash != expected_weight:
        raise ValueError("Model weight differs from the saved 640 baseline")
    model = YOLO(str(model_path.resolve()))
    settings = {"confidence": 0.25, "nms_iou": 0.7, "box_iou": 0.5,
                "max_det": 300, "augment": False, "device": device}
    # Exclude one cold-start inference per size from the timed comparison.
    for size in (640, 1280):
        model(str(samples[0]["path"]), conf=0.25, imgsz=size, iou=0.7,
              device=device, max_det=300, augment=False, quantize=32, verbose=False)

    rows = []
    timings = defaultdict(list)
    started = datetime.now(timezone.utc).isoformat()
    for index, sample in enumerate(samples, 1):
        for size in (640, 1280):
            start = time.perf_counter()
            result = model(str(sample["path"]), conf=0.25, imgsz=size, iou=0.7,
                           device=device, max_det=300, augment=False, quantize=32,
                           verbose=False)[0]
            elapsed = time.perf_counter() - start
            timings[size].append(elapsed)
            rows.append({"model": f"{model_path.stem}_{size}", "image": sample["image"],
                         "scene": sample["scene"], "size": size,
                         "elapsed_seconds": round(elapsed, 4),
                         "detections": json.dumps(detections_from_result(result, model.names))})
        print(f"{index}/{len(samples)} {sample['image']}", flush=True)

    scores, details = score_boxes(annotation_rows, rows, 0.5)
    baseline = snapshot["box_level"]["models"][model_path.stem]
    actual = scores[f"{model_path.stem}_640"]
    if (actual["overall"] != baseline["overall"] or
            actual["by_class"] != baseline["by_class"]):
        raise ValueError("640 result does not reproduce the saved baseline; do not compare 1280")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_boxes(scores, details, output_dir, 0.5,
                {"annotations_sha256": sha256(annotations_path), "model_sha256": weight_hash})

    by_image = defaultdict(lambda: defaultdict(Counter))
    for model_name, image, status, label, *_ in details:
        by_image[image][model_name][f"{label}_{status}"] += 1
    annotation_map = {row["image"]: json.loads(row["official_objects"])
                      for row in annotation_rows}
    row_map = {(row["image"], row["size"]): row for row in rows}
    case_rows = []
    cases_dir = output_dir / "missed_pothole_cases"
    cases_dir.mkdir(exist_ok=True)
    for sample in samples:
        image = sample["image"]
        counts640 = by_image[image][f"{model_path.stem}_640"]
        counts1280 = by_image[image][f"{model_path.stem}_1280"]
        record = {"image": image,
                  "official_potholes": sum(obj["class"] == "D40" for obj in annotation_map[image]),
                  "matched_640": counts640["pothole_TP"],
                  "missed_640": counts640["pothole_FN"],
                  "extra_640": counts640["pothole_FP"],
                  "matched_1280": counts1280["pothole_TP"],
                  "missed_1280": counts1280["pothole_FN"],
                  "extra_1280": counts1280["pothole_FP"],
                  "seconds_640": row_map[(image, 640)]["elapsed_seconds"],
                  "seconds_1280": row_map[(image, 1280)]["elapsed_seconds"]}
        case_rows.append(record)
        if record["missed_640"]:
            source = Image.open(sample["path"])
            panels = [draw_case(source, annotation_map[image],
                                json.loads(row_map[(image, size)]["detections"]), str(size))
                      for size in (640, 1280)]
            combined = Image.new("RGB", (source.width * 2, source.height), "white")
            for panel_index, panel in enumerate(panels):
                combined.paste(panel, (source.width * panel_index, 0))
            combined.save(cases_dir / f"{Path(image).stem}.jpg", quality=90)
    with (output_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)

    summary = {"started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "sample_id": pinned["sample_id"], "images": len(samples),
               "selection_sha256": sha256(selection),
               "manifest_sha256": sha256(manifest),
               "annotations_sha256": sha256(annotations_path),
               "model": model_path.name, "model_sha256": weight_hash,
               "settings": settings, "scores": scores,
               "timing": {str(size): {"total_seconds": round(sum(timings[size]), 2),
                                      "median_seconds": round(statistics.median(timings[size]), 3)}
                          for size in (640, 1280)},
               "baseline_reproduced": True}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("yolo12m_seed0_best.pt"))
    parser.add_argument("--selection", type=Path, default=Path("evaluation/history/rdd2022-48-seed20260928/sample.json"))
    parser.add_argument("--snapshot", type=Path, default=Path("evaluation/history/rdd2022-48-seed20260928/results.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/input_size_comparison"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = compare(args.model, args.selection, args.snapshot, args.manifest, args.annotations,
                     args.output_dir, args.device)
    print(json.dumps({"scores": result["scores"], "timing": result["timing"]}, indent=2))


if __name__ == "__main__":
    main()
