"""下载几张自由授权的测试图片，用来验证 YOLO 模型能不能用。"""
import os
import urllib.request

UA = "RoadWatchAI-StudentProject/1.0 (COMP3110 course project)"
TARGETS = {
    # Wikimedia Commons，自由授权
    "pothole_uk.jpg": "https://commons.wikimedia.org/wiki/Special:FilePath/Newport_Carisbrooke_Road_pothole.JPG",
    "pothole_dirt.jpg": "https://commons.wikimedia.org/wiki/Special:FilePath/Dirtroadpotholes.JPG",
    # ultralytics 官方示例图（普通街道场景，用来做对照）
    "street.jpg": "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg",
}

os.makedirs("test_images", exist_ok=True)
for name, url in TARGETS.items():
    out = os.path.join("test_images", name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        with open(out, "wb") as fh:
            fh.write(data)
        print(f"OK   {name:<20} {len(data):>10,} bytes")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {name:<20} {type(exc).__name__}: {exc}")
