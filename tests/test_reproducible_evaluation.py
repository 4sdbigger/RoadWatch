import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from correct_rdd2022_labels import AUDIT_FIELDS, FIELDS, write_csv
from evaluate_map import yolo_box
from evaluation_report import always_positive, percent, render
from prepare_evaluation import sha256
from run_evaluation import publish, verify_inputs


class ReproducibilityTests(unittest.TestCase):
    def make_inputs(self, root):
        image = root / "road.jpg"
        image.write_bytes(b"fixed image content")
        manifest = root / "labels.csv"
        write_csv(manifest, FIELDS, [{"image": "road.jpg", "scene": "test", "source": "fixture", "labels": "pothole"}])
        annotations = root / "official_annotations.csv"
        write_csv(annotations, AUDIT_FIELDS, [{"image": "road.jpg", "mirror_labels": "normal",
                  "official_classes": "D40", "official_objects": json.dumps([
                      {"class": "D40", "box": [0, 0, 10, 10]}]), "corrected_labels": "pothole"}])
        selection = root / "sample.json"
        selection.write_text(json.dumps({"samples": [{"image": "road.jpg", "scene": "test", "sha256": sha256(image)}],
                                        "official_annotations_sha256": sha256(annotations)}), encoding="utf-8")
        return selection, manifest, annotations

    def test_verified_inputs_and_altered_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = self.make_inputs(root)
            _, samples, _ = verify_inputs(*args)
            self.assertEqual(samples[0]["truth"], {"pothole"})
            (root / "road.jpg").write_bytes(b"different image")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_inputs(*args)

    def test_legacy_mirror_labels_cannot_be_used_as_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = self.make_inputs(root)
            write_csv(args[1], FIELDS, [{"image": "road.jpg", "scene": "test", "source": "fixture", "labels": "normal"}])
            with self.assertRaisesRegex(ValueError, "differs from official labels"):
                verify_inputs(*args)

    def test_annotation_edits_require_a_new_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            args = self.make_inputs(Path(folder))
            args[2].write_text("changed annotation", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "annotation audit checksum"):
                verify_inputs(*args)

    def test_publishing_preserves_previous_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output, staging = root / "evaluation", root / "staging"
            output.mkdir()
            staging.mkdir()
            (output / "summary.json").write_text("old result", encoding="utf-8")
            (staging / "summary.json").write_text("new result", encoding="utf-8")
            publish(staging, output, "test-run")
            self.assertEqual((output / "summary.json").read_text(), "new result")
            self.assertEqual((root / "evaluation_history/evaluation_test-run/summary.json").read_text(), "old result")

    def test_voc_conversion_for_nonsquare_images(self):
        self.assertEqual(yolo_box([20, 10, 60, 30], 100, 50), (.4, .4, .4, .4))
        with self.assertRaises(ValueError):
            yolo_box([20, 10, 101, 30], 100, 50)

    def test_report_rounding_ignores_binary_float_noise(self):
        self.assertEqual(percent(.9374999999999999), "93.8%")

    def test_always_positive_baseline(self):
        m = always_positive(64, 100)
        self.assertEqual((m["TP"], m["TN"], m["FP"], m["FN"]), (64, 0, 36, 0))
        self.assertEqual(percent(m["precision"]), "64.0%")
        self.assertEqual(percent(m["recall"]), "100.0%")
        self.assertEqual(percent(m["f1"]), "78.0%")
        self.assertIsNone(always_positive(0, 10)["f1"])

    def test_report_includes_baselines(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/results.json"
        report = render(json.loads(path.read_text(encoding="utf-8")))
        self.assertIn("| Always-damaged baseline |", report)
        self.assertEqual(report.count("| Always-present baseline |"), 4)

    def test_report_uses_evaluated_image_count(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/results.json"
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        for summary in snapshot["image_level"]["models"]:
            summary.update(images=100, damaged_images=73, normal_images=27)
        report = render(snapshot)
        self.assertIn("evaluated on 100 images", report)
        self.assertIn("Of the 100 images, 73 contain a target annotation and 27 do not", report)
        self.assertNotIn("Of the 48 images", report)

    def test_report_preserves_expanded_sample_provenance(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/results.json"
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        origin = "Original 48 images retained; 52 additional images sampled from the remaining pool."
        snapshot["run"]["dataset"].update(
            selection_seed=20260928, expansion_seed=20261109,
            parent_sample_id="original-48", selection_origin=origin)
        report = render(snapshot)
        self.assertIn("Selection origin: " + origin, report)
        self.assertIn("Expansion seed: **20261109**", report)
        self.assertIn("Parent sample: `original-48`", report)
        self.assertIn("Selection seed: **20260928**", report)

    def test_report_accepts_legacy_sample_without_expansion_metadata(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/results.json"
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        for key in ("selection_origin", "expansion_seed", "parent_sample_id"):
            snapshot["run"]["dataset"].pop(key, None)
        report = render(snapshot)
        self.assertNotIn("Selection origin:", report)
        self.assertNotIn("Expansion seed:", report)
        self.assertNotIn("Parent sample:", report)

    def test_report_includes_additional_models(self):
        path = Path(__file__).resolve().parents[1] / "evaluation/results.json"
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        first = snapshot["image_level"]["models"][0]
        added = deepcopy(first)
        added["model"] = "additional_detector"
        snapshot["image_level"]["models"].append(added)
        for key in ("box_level", "map"):
            snapshot[key]["models"][added["model"]] = deepcopy(snapshot[key]["models"][first["model"]])
        snapshot["run"]["models"].append({"name": "additional_detector.pt", "sha256": "test"})
        report = render(snapshot)
        self.assertIn("additional_detector", report.split("## Dataset")[0])
        self.assertIn("| additional_detector |", report)
        self.assertNotIn("Both models", report)


if __name__ == "__main__":
    unittest.main()
