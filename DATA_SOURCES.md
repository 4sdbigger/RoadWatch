# Data and Model Sources

## RDD2022

The 48 evaluation images come from the labelled `test` split of the [dronefreak/RDD2022 mirror](https://huggingface.co/datasets/dronefreak/RDD2022). Labels and bounding boxes are taken from the VOC XML in the [official RDD2022 archive](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).

RDD2022 is credited to Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal, Yoshihide Sekimoto and the contributing institutions, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The image selection and mirror-label metadata in `evaluation/sample.json` use the same license. Changes consist of sampling, label conversion and checksums; annotated outputs also add detection overlays. The dataset authors do not endorse these results.

Full images, official box annotations and overlays are stored locally in `test_images/` and `outputs/`, which are excluded from Git.

## Models

The weights `yolov8s_seed0_best.pt`, `yolo12s_seed0_best.pt` and `yolo12m_seed0_best.pt` come from [SreekarAditya/yolo-rdd2022-benchmark](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are used without retraining or modification.

Dataset citation: Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., and Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic Road Damage Detection*. arXiv:2209.08538.

## Data versions

The image source uses Hugging Face revision
`72b01f94c2e5bfe430861afd73995f2d412b8855`; official annotations are pinned to
Figshare article version 1, archive file ID `38030910`. Image and annotation
checksums are listed in `evaluation/sample.json`. `prepare_evaluation.py` downloads
this selection and reads the XML using HTTP ranges.

`evaluation/results.json` stores scores, settings and checksums. The mirror's
labelled test split was re-split from the original training data, so the evaluation
images may overlap with model training.
