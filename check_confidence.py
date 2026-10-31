"""查看两个模型在 conf=0.05 时的候选检测。"""
from pathlib import Path

from ultralytics import YOLO

IMAGES = sorted(Path("test_images").glob("*.jpg"))

for weights in ["yolov8s_seed0_best.pt", "yolo12s_seed0_best.pt"]:
    model = YOLO(weights)
    print(f"\n{'=' * 58}\n{weights}\n{'=' * 58}")
    for img in IMAGES:
        r = model(str(img), conf=0.05, verbose=False)[0]
        print(f"\n  {img.name}  →  共 {len(r.boxes)} 个候选")
        if len(r.boxes) == 0:
            print("      (连 5% 置信度的都没有)")
        for b in r.boxes:
            name = model.names[int(b.cls)]
            print(f"      {name:<20} 置信度={float(b.conf):.3f}")
