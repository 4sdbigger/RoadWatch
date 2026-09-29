"""RoadWatch AI：检测并统计模型支持的所有道路损坏类别。"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "yolov8s_seed0_best.pt"
IMAGE_DIR = Path("australia_test")
OUT_DIR = Path("outputs_1280_iou03") / Path(MODEL_PATH).stem
OUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

print("\n模型支持的类别：")
for class_id, name in model.names.items():
    print(f"  {class_id}: {name}")

images = sorted(
    path for path in IMAGE_DIR.glob("*")
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
if not images:
    raise SystemExit("test_images 文件夹里没有 JPG、JPEG 或 PNG 图片")

total_counts = Counter()

for img in images:
    print(f"\n{'-' * 50}\n{img.name}")

    # 不限制 classes，检测所有类别。
    result = model(
        str(img), conf=0.25, imgsz=1280, iou=0.3, verbose=False
    )[0]    

    result.save(filename=str(OUT_DIR / f"{img.name}_detected.jpg"))
    counts = Counter()

    for box in result.boxes:
        name = model.names[int(box.cls.item())]
        confidence = float(box.conf.item())
        xyxy = [round(v) for v in box.xyxy[0].tolist()]

        counts[name] += 1
        print(f"  {name}: 置信度={confidence:.2f}，框={xyxy}")

    if not counts:
        print("  没有检测到符合阈值的道路损坏")
    else:
        print("本图统计：")
        for name, count in counts.items():
            print(f"  {name}: {count} 个")

    total_counts.update(counts)

print(f"\n{'=' * 50}\n所有图片汇总：")
for name in model.names.values():
    print(f"  {name}: {total_counts[name]} 个")

print(f"检测框总数：{sum(total_counts.values())}")
print("注意：不同图片中的同一处损坏可能被重复统计。")
print(f"结果图片：{OUT_DIR.resolve()}")