"""Run the image, bounding-box and AP evaluations."""

import argparse
import json
import platform
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

from evaluate_boxes import evaluate as score_boxes, read_csv, write_results as write_boxes
from evaluate_images import evaluate_model, load_manifest, parse_labels, write_results
from evaluate_map import evaluate_map
from evaluation_report import render
from prepare_evaluation import sha256
from rdd2022_official import target_labels


PACKAGES = ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "Pillow", "PyYAML",
            "scipy", "matplotlib", "polars", "ultralytics-thop", "tzdata")
SOURCE_FILES = ("prepare_evaluation.py", "run_evaluation.py", "evaluate_images.py",
                "evaluate_boxes.py", "evaluate_map.py", "evaluation_report.py",
                "rdd2022_official.py", "correct_rdd2022_labels.py", "sample_rdd2022.py",
                "evaluation/REVIEW_NOTES.md", "requirements-evaluation.txt")


def verify_inputs(selection_path, manifest, annotations):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    samples = load_manifest(manifest.resolve())
    expected = {s["image"]: s for s in selection["samples"]}
    if len(expected) != len(selection["samples"]) or {s['image'] for s in samples} != set(expected):
        raise ValueError("Manifest does not contain the exact fixed evaluation selection")
    for sample in samples:
        pinned = expected[sample["image"]]
        if sample["scene"] != pinned["scene"] or sha256(sample["path"]) != pinned["sha256"]:
            raise ValueError(f"Scene/image checksum mismatch: {sample['image']}")
    if sha256(annotations) != selection["official_annotations_sha256"]:
        raise ValueError("Official annotation audit checksum does not match the fixed snapshot")
    audit_rows = read_csv(annotations)
    audit = {r["image"]: r for r in audit_rows}
    if len(audit) != len(audit_rows) or set(audit) != set(expected):
        raise ValueError("Official annotations do not cover the exact evaluation selection")
    for sample in samples:
        row = audit[sample["image"]]
        official = target_labels(json.loads(row["official_objects"]))
        if sample["truth"] != official or parse_labels(row["corrected_labels"]) != official:
            raise ValueError(f"Manifest differs from official labels: {sample['image']}")
    return selection, samples, audit_rows


def publish(staging, output_dir, run_id):
    if output_dir.exists():
        archive = output_dir.parent / "evaluation_history" / f"{output_dir.name}_{run_id}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        output_dir.rename(archive)
        try:
            staging.rename(output_dir)
        except BaseException:
            archive.rename(output_dir)
            raise
        print(f"Previous results archived: {archive}")
    else:
        staging.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("evaluation/sample.json"))
    parser.add_argument("--manifest", type=Path, default=Path("test_images/labels.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("test_images/official_annotations.csv"))
    parser.add_argument("--model", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--snapshot", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--report", type=Path, default=Path("EVALUATION.md"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluation-date", help="Sydney calendar date; defaults to current Sydney date")
    args = parser.parse_args()
    model_paths = args.model or [Path("yolov8s_seed0_best.pt"), Path("yolo12s_seed0_best.pt"),
                                Path("yolo12m_seed0_best.pt")]
    if len({p.stem for p in model_paths}) != len(model_paths) or any(not p.is_file() for p in model_paths):
        parser.error("Provide existing model weights with distinct filename stems")
    selection, samples, annotation_rows = verify_inputs(args.selection, args.manifest, args.annotations)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    settings = dict(confidence=0.25, image_size=640, nms_iou=0.7, box_iou=0.5,
                    max_det=300, device=args.device, precision="fp32", augment=False)
    run = dict(run_id=run_id, started_at_utc=started.isoformat(),
               evaluation_date=args.evaluation_date or datetime.now(ZoneInfo("Australia/Sydney")).date().isoformat(),
               settings=settings,
               dataset={k: v for k, v in selection.items() if k != "samples"},
               inputs={"selection_sha256": sha256(args.selection),
                       "manifest_sha256": sha256(args.manifest),
                       "annotations_sha256": sha256(args.annotations)},
               models=[{"name": p.name, "sha256": sha256(p)} for p in model_paths],
               environment={"python": platform.python_version(), "platform": platform.platform(),
                            "packages": {name: version(name) for name in PACKAGES}},
               source_sha256={name: sha256(name) for name in SOURCE_FILES})
    run["dataset"]["changed_labels"] = sum(parse_labels(r["mirror_labels"]) != parse_labels(r["corrected_labels"])
                                            for r in annotation_rows)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".evaluation_", dir=args.output_dir.parent))
    print(f"Verified {len(samples)} images and official annotations. Working directory: {staging}", flush=True)
    try:
        rows, summaries = [], []
        for model in model_paths:
            print(f"Image inference: {model.name}", flush=True)
            model_rows, summary = evaluate_model(model, samples, 0.25, 640, staging, True, 0.7, args.device)
            rows.extend(model_rows)
            summaries.append(summary)
        write_results(rows, summaries, staging, 0.25, 640, run)
        box_models, details = score_boxes(annotation_rows, rows, 0.5)
        write_boxes(box_models, details, staging, 0.5,
                    {"run_id": run_id, "annotations_sha256": sha256(args.annotations),
                     "predictions_sha256": sha256(staging / "predictions.csv")})
        print("Standard AP validation at confidence floor 0.001...", flush=True)
        map_summary = evaluate_map(model_paths, samples, annotation_rows, staging, 640, 0.7, args.device)
        for name, digest in run["source_sha256"].items():
            if sha256(name) != digest:
                raise ValueError(f"Evaluation source changed during this run: {name}; rerun before publishing")
        run["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        artifacts = {name: sha256(staging / name) for name in
                     ("predictions.csv", "metrics.csv", "summary.json", "box_details.csv",
                      "box_summary.json", "map_summary.json")}
        snapshot = {"run": run, "artifacts_sha256": artifacts,
                    "image_level": json.loads((staging / "summary.json").read_text(encoding="utf-8")),
                    "box_level": json.loads((staging / "box_summary.json").read_text(encoding="utf-8")),
                    "map": map_summary}
        report = render(snapshot, Path("evaluation/REVIEW_NOTES.md").read_text(encoding="utf-8"))
        (staging / "run.json").write_text(json.dumps({"run": run, "artifacts_sha256": artifacts}, indent=2) + "\n",
                                          encoding="utf-8")
        (staging / "report.md").write_text(report, encoding="utf-8")
        publish(staging, args.output_dir, run_id)
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        args.report.write_text(report, encoding="utf-8")
        print(f"Complete: {args.output_dir}; snapshot: {args.snapshot}; report: {args.report}")
    except BaseException:
        print(f"Run failed. Previous results are retained in the output/history directories; "
              f"last working directory: {staging}", flush=True)
        raise


if __name__ == "__main__":
    main()
