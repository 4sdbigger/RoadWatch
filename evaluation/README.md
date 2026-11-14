# Evaluation files

`sample.json` lists the 100 evaluation images, mirror labels, data versions and
checksums. `results.json` contains the evaluation results and settings.
`REVIEW_NOTES.md` contains observations from image review. Images, official box
annotations and model weights are stored locally.

The selection retains the original 48 images and adds 52 distinct images from
the same pinned mirror test split, using expansion seed `20261109`. Sampling
details are recorded in `sample.json`; all scores use official VOC labels.
The earlier selection, results and report are in
`history/rdd2022-48-seed20260928/`. Increasing the sample size does not make this
an independent test set.

Image selections and mirror labels are derived from dronefreak/RDD2022 and the
RDD2022 dataset by Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal,
Yoshihide Sekimoto and contributing institutions, under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The selection/label metadata is
shared under the same license. Changes are selection, format conversion and input
checksums. See [DATA_SOURCES.md](../DATA_SOURCES.md) for the sources and citation.

Run `python prepare_evaluation.py` to download the data, then
`python run_evaluation.py` to evaluate the models. Skip preparation if the data is
already present. Older results are saved under `outputs/evaluation_history/`.

`python evaluation_report.py` rebuilds `EVALUATION.md` from `results.json` and the
review notes.
