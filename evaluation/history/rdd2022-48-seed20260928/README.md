# Original 48-image evaluation

These files preserve the selection, scores and report from before the expansion
to 100 images on 9 November 2026. All original 48 image identities are retained
in the current 100-image selection. The archived scores are historical results,
not scores for the expanded selection.

To restore the old image selection without overwriting the current dataset:

```powershell
python prepare_evaluation.py --selection evaluation/history/rdd2022-48-seed20260928/sample.json --output-dir test_images/original48
```

The archived `results.json` includes the original run settings and checksums.
Its `EVALUATION.md` is the report as it existed before the expansion; paths in
that report refer to the original run layout.
