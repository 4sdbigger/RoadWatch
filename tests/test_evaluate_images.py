import csv
import tempfile
import unittest
from pathlib import Path

from evaluate_images import init_manifest, load_manifest, metrics, new_counts, parse_labels, record, score_sample


class LabelTests(unittest.TestCase):
    def test_normal_and_multiple_damage_classes(self):
        self.assertEqual(parse_labels("normal"), set())
        self.assertEqual(parse_labels("D00; pothole"), {"longitudinal_crack", "pothole"})

    def test_invalid_or_missing_labels_fail(self):
        for value in ("", "normal;pothole", "D50"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_labels(value)

    def test_manifest_initialization_and_loading(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            images = base / "images"
            images.mkdir()
            (images / "road.jpg").write_bytes(b"example")
            manifest = base / "annotations" / "labels.csv"
            self.assertEqual(init_manifest(images, manifest), 1)
            with manifest.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["image"], "../images/road.jpg")
            rows[0]["labels"] = "D40"
            with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            samples = load_manifest(manifest)
            self.assertEqual(samples[0]["truth"], {"pothole"})
            with self.assertRaises(FileExistsError):
                init_manifest(images, manifest)


class MetricTests(unittest.TestCase):
    def test_confusion_matrix_and_rates(self):
        counts = new_counts()
        for expected, predicted, outcome in (
            (True, True, "TP"), (False, True, "FP"),
            (True, False, "FN"), (False, False, "TN"),
        ):
            self.assertEqual(record(counts, expected, predicted), outcome)
        self.assertEqual(counts, {"TP": 1, "TN": 1, "FP": 1, "FN": 1})
        self.assertEqual(metrics(counts)["precision"], 0.5)
        self.assertEqual(metrics(counts)["recall"], 0.5)
        self.assertEqual(metrics(counts)["f1"], 0.5)

    def test_no_positive_denominator(self):
        self.assertIsNone(metrics(new_counts())["precision"])
        self.assertIsNone(metrics(new_counts())["recall"])

    def test_class_outcomes_are_separate_from_binary(self):
        scored = score_sample({"pothole"}, {"longitudinal_crack"})
        self.assertEqual(scored["binary_outcome"], "TP")
        self.assertEqual(scored["missed_classes"], ["pothole"])
        self.assertEqual(scored["extra_classes"], ["longitudinal_crack"])


if __name__ == "__main__":
    unittest.main()
