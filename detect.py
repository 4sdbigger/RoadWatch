"""Detect road damage in images: python detect.py --images-dir australia_test."""

import argparse
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_MODEL = "yolov8s_seed0_best.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def detect_images(model_path=DEFAULT_MODEL, images_dir="test_images", output_dir=None,
                  conf=0.25, imgsz=1280, iou=0.3, device="cpu", on_image=None):
    """Save images and detections.json in a new run folder under output_dir.

    on_image receives each completed image's result dictionary.
    """
    model_path, images_dir = Path(model_path), Path(images_dir)
    output_dir = Path(output_dir) if output_dir is not None else Path("outputs") / model_path.stem
    if not 0 < conf <= 1:
        raise ValueError("--conf must be in (0, 1]")
    if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz < 32:
        raise ValueError("--imgsz must be an integer of at least 32")
    if not 0 < iou <= 1:
        raise ValueError("--iou must be in (0, 1]")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir.resolve()}")
    images = sorted(path for path in images_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No JPG, JPEG or PNG images in: {images_dir.resolve()}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path.resolve()}")
    if output_dir.resolve() == images_dir.resolve():
        raise ValueError("Output directory must differ from the input image directory")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    output_dir = Path(tempfile.mkdtemp(
        prefix=started.strftime("%Y%m%dT%H%M%S%fZ_"), dir=output_dir))
    total_counts, records = Counter(), []
    report = {
        "run_id": output_dir.name,
        "started_at_utc": started.isoformat(),
        "status": "processing",
        "model": str(model_path.resolve()),
        "images_dir": str(images_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "settings": {"conf": conf, "imgsz": imgsz, "iou": iou, "device": device},
        "input_images": len(images),
        "results": records,
    }
    try:
        for image in images:
            result = model(str(image), conf=conf, imgsz=imgsz, iou=iou,
                           device=device, verbose=False)[0]
            # Preserve extensions so a.jpg and a.png cannot collide.
            destination = output_dir / f"{image.name}_detected.jpg"
            result.save(filename=str(destination))
            detections = []
            counts = Counter()
            for box in result.boxes:
                category = model.names[int(box.cls.item())]
                counts[category] += 1
                detections.append({
                    "category": category,
                    "confidence": float(box.conf.item()),
                    "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                })
            record = {"image": image.name, "output": str(destination.resolve()),
                      "counts": dict(counts), "detections": detections}
            records.append(record)
            total_counts.update(counts)
            if on_image is not None:
                on_image(record)
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["processed_images"] = len(records)
        report["counts"] = {name: total_counts[name] for name in model.names.values()}
        (output_dir / "detections.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def print_image(record):
    print(f"\n{'-' * 50}\n{record['image']}")
    for detection in record["detections"]:
        print(f"  {detection['category']}: confidence={detection['confidence']:.2f}, "
              f"box={detection['bbox_xyxy']}")
    if not record["detections"]:
        print("  No road damage detected above the confidence threshold.")
    else:
        print("Image counts:")
        for name, count in record["counts"].items():
            print(f"  {name}: {count}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=Path(DEFAULT_MODEL),
                        help="Local model weights (default: %(default)s)")
    parser.add_argument("--images-dir", type=Path, default=Path("test_images"),
                        help="Folder containing JPG/JPEG/PNG images (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path,
                        help="Parent folder for separate runs (default: outputs/<model_name>)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: %(default)s)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference image size (default: %(default)s)")
    parser.add_argument("--iou", type=float, default=0.3,
                        help="NMS IoU threshold (default: %(default)s)")
    parser.add_argument("--device", default="cpu",
                        help="cpu, or a CUDA GPU index such as 0 (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        report = detect_images(args.model, args.images_dir, args.output_dir,
                               args.conf, args.imgsz, args.iou, args.device, print_image)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"\n{'=' * 50}\nSummary ({report['processed_images']} images):")
    for name, count in report["counts"].items():
        print(f"  {name}: {count}")
    print(f"Total detection boxes: {sum(report['counts'].values())}")
    print("Note: The same damage may be counted in more than one image.")
    print(f"Results: {report['output_dir']}")
    print(f"Detection data: {Path(report['output_dir']) / 'detections.json'}")
    return report


if __name__ == "__main__":
    main()
