import importlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import detect


class ImageDetectionTests(unittest.TestCase):
    def test_import_does_not_require_ultralytics(self):
        with patch.dict(sys.modules, {"ultralytics": None}):
            importlib.reload(detect)

    def test_processing_returns_counts_and_separate_outputs_for_matching_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, output = root / "images", root / "results"
            images.mkdir()
            for name in ("road.JPG", "road.png", "notes.txt"):
                (images / name).write_bytes(b"fixture")
            model_path = root / "weights.pt"
            model_path.write_bytes(b"fixture weights")
            box = SimpleNamespace(cls=Mock(item=Mock(return_value=0)),
                                  conf=Mock(item=Mock(return_value=.8)),
                                  xyxy=[Mock(tolist=Mock(return_value=[1, 2, 10, 20]))])
            positive, empty = Mock(boxes=[box]), Mock(boxes=[])
            positive.save.side_effect = lambda filename: Path(filename).write_bytes(b"positive")
            empty.save.side_effect = lambda filename: Path(filename).write_bytes(b"empty")
            model = Mock(names={0: "pothole", 1: "alligator_crack"},
                         side_effect=[[positive], [empty]])
            constructor = Mock(return_value=model)
            callback = Mock()
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=constructor)}):
                report = detect.detect_images(model_path, images, output, conf=.4, imgsz=640,
                                               iou=.7, device="cpu", on_image=callback)
            self.assertEqual(report["processed_images"], 2)
            self.assertEqual(report["counts"], {"pothole": 1, "alligator_crack": 0})
            self.assertEqual(report["results"][1]["detections"], [])
            self.assertEqual({p.name for p in output.iterdir()}, {"road.JPG_detected.jpg", "road.png_detected.jpg"})
            self.assertEqual(callback.call_count, 2)
            self.assertEqual(model.call_args_list[0].kwargs,
                             {"conf": .4, "imgsz": 640, "iou": .7, "device": "cpu", "verbose": False})

    def test_bad_inputs_report_the_actual_path_before_loading_a_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            constructor = Mock()
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=constructor)}):
                missing = root / "missing"
                with self.assertRaises(FileNotFoundError) as caught:
                    detect.detect_images(images_dir=missing)
                self.assertIn(str(missing), str(caught.exception))
                empty = root / "empty"
                empty.mkdir()
                with self.assertRaises(ValueError) as caught:
                    detect.detect_images(images_dir=empty)
                self.assertIn(str(empty), str(caught.exception))
                (empty / "road.jpg").write_bytes(b"fixture")
                with self.assertRaises(FileNotFoundError) as caught:
                    detect.detect_images(root / "missing.pt", empty)
                self.assertIn("missing.pt", str(caught.exception))
            constructor.assert_not_called()

    def test_invalid_thresholds_are_rejected(self):
        for kwargs in ({"conf": 0}, {"conf": float("nan")}, {"iou": float("inf")},
                       {"iou": -1}, {"imgsz": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                detect.detect_images(**kwargs)

    def test_cli_keeps_positional_model_and_default_output(self):
        report = {"processed_images": 0, "counts": {}, "output_dir": "outputs/other_model"}
        with patch.object(detect, "detect_images", return_value=report) as run, redirect_stdout(io.StringIO()):
            detect.main(["other_model.pt", "--images-dir", "australia_test"])
        self.assertEqual(run.call_args.args[:4], (Path("other_model.pt"), Path("australia_test"), None, .25))

    def test_cli_invalid_input_has_a_clear_error_and_exit_code(self):
        with patch.object(detect, "detect_images", side_effect=ValueError("No images in selected-folder")), \
                redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as caught:
            detect.main([])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("selected-folder", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
