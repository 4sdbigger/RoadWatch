"""Detect road damage in images: python detect.py --images-dir australia_test."""

import argparse
from collections import Counter
from pathlib import Path


DEFAULT_MODEL = "yolov8s_seed0_best.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def detect_images(model_path=DEFAULT_MODEL, images_dir="test_images", output_dir=None,
                  conf=0.25, imgsz=1280, iou=0.3, device="cpu", on_image=None):
    """Save annotated images and return counts and per-image detections.

    Paths are relative to the caller's working directory. ``output_dir`` is the
    exact destination; by default it is outputs/<model filename without suffix>.
    ``on_image``, when provided, receives each completed image's result dictionary.
    Importing this module does not load a model, run inference, or create files.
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
    total_counts, records = Counter(), []
    for image in images:
        result = model(str(image), conf=conf, imgsz=imgsz, iou=iou,
                       device=device, verbose=False)[0]
        # Keep the original extension in the name so a.jpg and a.png cannot collide.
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
    return {
        "model": str(model_path.resolve()),
        "images_dir": str(images_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "settings": {"conf": conf, "imgsz": imgsz, "iou": iou, "device": device},
        "processed_images": len(records),
        "counts": {name: total_counts[name] for name in model.names.values()},
        "results": records,
    }


def print_image(record):
    print(f"\n{'-' * 50}\n{record['image']}")
    for detection in record["detections"]:
        print(f"  {detection['category']}: 置信度={detection['confidence']:.2f}，"
              f"框={detection['bbox_xyxy']}")
    if not record["detections"]:
        print("  没有检测到符合阈值的道路损坏")
    else:
        print("本图统计：")
        for name, count in record["counts"].items():
            print(f"  {name}: {count} 个")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=Path(DEFAULT_MODEL),
                        help="Local model weights (default: %(default)s)")
    parser.add_argument("--images-dir", type=Path, default=Path("test_images"),
                        help="Folder containing JPG/JPEG/PNG images (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path,
                        help="Exact destination directory (default: outputs/<model_name>)")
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
    print(f"\n{'=' * 50}\n所有图片汇总（{report['processed_images']} 张）：")
    for name, count in report["counts"].items():
        print(f"  {name}: {count} 个")
    print(f"检测框总数：{sum(report['counts'].values())}")
    print("注意：不同图片中的同一处损坏可能被重复统计。")
    print(f"结果图片：{report['output_dir']}")
    return report


if __name__ == "__main__":
    main()
