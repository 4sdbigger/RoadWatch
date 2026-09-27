# RoadWatch

使用现成 YOLO 道路损坏模型检测图片和视频，输出带检测框的截图。当前是本地运行的原型，尚未完成去重和正式准确率评估。

## 1. 下载项目

需要先安装 Git 和 Python，并获得此仓库的访问权限。

```bash
git clone https://gitlab.cse.unsw.edu.au/z5596481/roadwatch.git
cd roadwatch
```

## 2. 安装环境（Windows）

以下命令都在项目文件夹的终端中运行，每次运行一行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ultralytics
```

后面的命令直接使用虚拟环境中的 Python，不需要手动激活环境。

## 3. 准备模型和素材

模型权重、测试图片和视频没有上传到 GitLab，需要单独获取。

把以下权重放在项目根目录，与 Python 脚本放在一起：

- `yolov8s_seed0_best.pt`
- `yolo12s_seed0_best.pt`（可选，用于比较）

权重来源：
https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main/yolo-rdd2022-benchmark

使用这里训练过的道路损坏权重，不是普通的 YOLO 通用权重。

## 4. 检测图片

新建 `test_images` 文件夹，把 JPG、JPEG 或 PNG 图片放进去。

```powershell
.\.venv\Scripts\python.exe detect.py yolov8s_seed0_best.pt
```

换 YOLO12s：

```powershell
.\.venv\Scripts\python.exe detect.py yolo12s_seed0_best.pt
```

结果保存到 `outputs/模型名称/`。

图片脚本会检测和统计模型支持的四种类别：

- longitudinal_crack：纵向裂缝
- transverse_crack：横向裂缝
- alligator_crack：龟裂
- pothole：坑洞

## 5. Compare both models on labelled images

If you have manually labelled photos, place them in `test_images` and create an annotation template:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --init-manifest
```

In `test_images/labels.csv`, fill in `scene` and `labels`. Separate multiple labels with semicolons; use one or more of the four categories above. Enter `normal` only when none of the four target categories is present. The optional `source` column records provenance. A blank label is not treated as normal.

If you do not have your own photos, sample 48 images from a [four-class mirror](https://huggingface.co/datasets/dronefreak/RDD2022) of the [RDD2022 dataset](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547):

```powershell
.\.venv\Scripts\python.exe sample_rdd2022.py
```

The script will not overwrite an existing `labels.csv`. The mirror's labelled `test` split was created by re-splitting original training images; it is not RDD2022's official unlabelled test set. In this mirror, `normal` means **no annotation for the four retained categories**, not a verified undamaged road. Some sampled images visibly show cracks, patches, or other damage, so review labels before drawing conclusions. The model training data may also overlap with these images.

With both weights available, run:

```powershell
.\.venv\Scripts\python.exe evaluate_images.py --model yolov8s_seed0_best.pt --model yolo12s_seed0_best.pt --save-images
```

The default confidence threshold is 0.25 (`--conf`) and the input size is 640 (`--imgsz`). Results go to `outputs/evaluation/`: `predictions.csv` lists truth, predictions, and TP/TN/FP/FN for each image; `metrics.csv` contains overall, per-class, and per-scene metrics; `summary.json` records parameters and complete metrics. `--save-images` adds annotated images. Scoring checks **image-level class presence**, not box location or IoU. An image can be a binary true positive while its predicted damage class is wrong. Precision is TP/(TP+FP), and recall is TP/(TP+FN); an undefined ratio is recorded as `null`.

The exploratory results and limitations are documented in [EVALUATION.md](EVALUATION.md).

## 6. 检测视频

把视频放在项目根目录，例如 `test.mp4`：

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --interval 0.3
```

换 YOLO12s：

```powershell
.\.venv\Scripts\python.exe detect_video.py test.mp4 --model yolo12s_seed0_best.pt --interval 0.3
```

参数说明：

- `--interval 0.3`：每隔约 0.3 秒检测一次。
- `--conf 0.25`：置信度阈值，默认 0.25；降低可能增加检测结果，也可能增加误报。
- `--model`：指定权重，默认使用 YOLOv8s。

视频脚本原版只检测坑洞。如果推理调用里仍有 `classes=classes`，删除该参数即可检测全部类别。

完成后，终端会显示本次结果文件夹，里面包含截图和 `detections.json`（时间戳、类别、置信度和检测框）。

## 注意

- `0 candidate(s)` 表示该帧没有符合条件的检测结果，不代表程序出错，也不保证画面中没有损坏。
- 当前结果按帧记录，同一处损坏可能重复出现，不能直接把框的总数当作损坏数量。
- 权重和视频文件名必须与命令一致，注意 Windows 隐藏扩展名导致的 `test.mp4.mp4`。
- 不要提交 `.venv`、模型权重、视频、输出文件或 API 密钥。
