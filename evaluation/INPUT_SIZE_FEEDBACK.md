# Feedback on input size

| Feedback ID | Decision | Reason | Owner | Due | Expected result |
| --- | --- | --- | --- | --- | --- |
| C1, T1 | Run YOLO12m on `Japan_012888.jpg` at input sizes 640 and 1280 with all other settings fixed. | The cause of the miss is unknown. Isolate input size first. | Jiamin runs and documents the comparison. | 17 November 2026 | Record whether either prediction matches the previously missed official pothole box under the same matching rule. |
| C2 | Compare both input sizes on the same original 48-image RDD2022 baseline. Report the single-image case separately. | A result on one photo may not carry over to the rest of the dataset. | Yuxing runs both settings and logs the results. | 17 November 2026 | Compare missed detections, false positives and runtime side by side on the exact same images. |
| L1 | Review misses, false positives and runtime together before selecting the default input size. | More detections may come with more false alarms or longer runtimes. | Jiamin and Yuxing record measurements and review the results together. | 19 November 2026 | Produce a side-by-side metrics table and decide whether to keep 640 or switch to 1280. |

The 48-image baseline is listed in [the archived evaluation selection](history/rdd2022-48-seed20260928/sample.json).

**Tuning and held-back data**  
The input size is tuned only on these 48 images. The 52 images added to the 100-image evaluation (expansion seed `20261109`) are held back: they are not used for C1, C2 or L1. If L1 selects a new default, it is checked once on the 52 held-back images, and those results are reported separately from the tuning results. Until then, the published evaluation keeps input size 640.

## Status (20 November 2026)

| Feedback ID | Status |
| --- | --- |
| C1, T1 | Done. Result below. |
| C2 | Done. Results below. |
| L1 | Done. Keep 640. Reviewed and merged by Jiamin on 20 November 2026. |

**Open question**  
Will the findings hold on unseen road images outside the 48-image baseline?

## C1/T1 result

Run by Jiamin on 17 November 2026. YOLO12m (`yolo12m_seed0_best.pt`) on `Japan_012888.jpg` (540 x 540 pixels), with input size as the only change. Fixed settings: confidence 0.25, NMS IoU 0.7, max detections 300, CPU. Matching rule: same class, IoU >= 0.5, one-to-one, highest IoU first. The official annotation has 8 target boxes (7 pothole, 1 alligator crack).

| Input size | Predictions | Matched | Missed | Extra | Previously missed pothole box | Time |
| --- | --- | --- | --- | --- | --- | --- |
| 640 | 7 | 7 | 1 | 0 | Not matched | about 0.3 s |
| 1280 | 5 | 5 | 3 | 0 | Not matched | about 2.0 s |

- The previously missed official pothole box is `[215, 227, 272, 258]`. Neither input size produced a pothole prediction that overlaps it.
- At 1280 the model also missed the pothole box `[332, 387, 389, 540]` and the alligator-crack box `[1, 116, 351, 342]`, both of which it matched at 640. One matched pothole dropped from confidence 0.61 to 0.32.
- The 640 predictions are identical to the earlier saved run for this image.
- Times are from a single run on one image after a warm-up call, so they are only a rough guide.

For this image, a larger input size did not recover the missed box and gave fewer matches. The image is smaller than both input sizes, so 1280 only upscales it. This is one image; C2 still needs to compare both sizes on the 48-image baseline before the default is chosen.

Full predictions, annotated images and the script are in `outputs/mentor/input_size_c1/` (not tracked in Git).

## C2 result

Yuxing compared YOLO12m at input sizes 640 and 1280 on the same archived 48-image RDD2022 baseline. The model weights, confidence 0.25, NMS IoU 0.7, maximum detections 300, CPU device, and one-to-one same-class matching at box IoU 0.5 stayed fixed. The 640 run reproduced the archived baseline.

| Input size | Matched | Missed | Extra | Precision | Recall | Total inference time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 62 | 27 | 6 | 91.2% | 69.7% | 12.59 s |
| 1280 | 47 | 42 | 18 | 72.3% | 52.8% | 60.78 s |

These are box-level results across the four target damage classes. For potholes, 640 matched 18 of 21 official boxes and missed 3; 1280 matched 13 and missed 8. The 1280 run recovered none of the three potholes missed at 640 and lost five pothole matches made at 640. Median CPU time per image was 0.271 s at 640 and 1.356 s at 1280.

The C1 image `Japan_012888.jpg` is outside this 48-image sample; its individual result is reported separately above. These results support the L1 decision to keep 640: it found more potholes and more damage boxes overall, produced fewer extra boxes, and ran faster.

The reproducible script is `compare_input_sizes.py`. It checks the archived sample, annotation and model hashes, and verifies that its 640 result matches the archived evaluation. Local per-image measurements and side-by-side missed-pothole images are under `outputs/input_size_comparison/`.

To rerun C2, restore the 48 baseline images into a separate folder, then run the comparison. Only `yolo12m_seed0_best.pt` is needed.

```powershell
.\.venv\Scripts\python.exe prepare_evaluation.py --selection evaluation/history/rdd2022-48-seed20260928/sample.json --output-dir test_images/baseline48
.\.venv\Scripts\python.exe compare_input_sizes.py --manifest test_images/baseline48/labels.csv --annotations test_images/baseline48/official_annotations.csv
```

The manifest must list exactly the 48 baseline images, so the 100-image `test_images/labels.csv` is rejected. Box counts are deterministic; times depend on the computer. Jiamin reran the comparison on a second computer on 21 November 2026 and got the same box counts at both sizes (total time 11.26 s at 640 and 58.06 s at 1280).

## L1 input-size decision

**Keep 640 as the default input size.** The 48-image comparison matched 62 boxes at 640 and 47 at 1280. At 1280, missed boxes rose from 27 to 42, extra boxes rose from 6 to 18, and total inference time rose from 12.59 s to 60.78 s. The larger input did not recover any of the three potholes missed at 640. The separate C1 case also had fewer matches at 1280.

The image and video commands now default to 640, matching the web interface and saved evaluation. Jiamin reviewed this decision and merged it on 20 November 2026.
