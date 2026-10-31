import json
import unittest

from evaluate_boxes import evaluate, iou, match_boxes, rates, valid_box


class BoxEvaluationTests(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(iou([0, 0, 10, 10], [10, 10, 20, 20]), 0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_one_to_one_and_class_required(self):
        truth = [{"label": "pothole", "box": [0, 0, 10, 10]}]
        predicted = [{"label": "pothole", "box": [0, 0, 10, 10]},
                     {"label": "pothole", "box": [0, 0, 10, 10]},
                     {"label": "alligator_crack", "box": [0, 0, 10, 10]}]
        matches, used_truth, used_predicted = match_boxes(truth, predicted, .5)
        self.assertEqual(len(matches), 1)
        self.assertEqual(used_truth, {0})
        self.assertEqual(len(used_predicted), 1)

    def test_wrong_class_and_low_overlap_are_errors(self):
        annotations = [{"image": "a.jpg", "official_objects": json.dumps([
            {"class": "D40", "box": [0, 0, 10, 10]},
            {"class": "D00", "box": [20, 20, 30, 30]},
            {"class": "Repair", "box": [40, 40, 50, 50]}])}]
        predictions = [{"model": "m", "image": "a.jpg", "detections": json.dumps([
            {"label": "alligator_crack", "box": [0, 0, 10, 10], "confidence": .8},
            {"label": "longitudinal_crack", "box": [27, 27, 37, 37], "confidence": .7}])}]
        models, details = evaluate(annotations, predictions, .5)
        self.assertEqual(models["m"]["overall"]["TP"], 0)
        self.assertEqual(models["m"]["overall"]["FP"], 2)
        self.assertEqual(models["m"]["overall"]["FN"], 2)
        self.assertEqual(len(details), 4)
        self.assertEqual(next(d for d in details if d[3] == "pothole")[8], "alligator_crack")

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            evaluate([], [], 0)

    def test_missing_image_is_rejected_instead_of_inflating_recall(self):
        annotations = [{"image": name, "official_objects": json.dumps([
            {"class": "D40", "box": [0, 0, 10, 10]}])} for name in ("a.jpg", "b.jpg")]
        predictions = [{"model": "m", "image": "a.jpg", "detections": json.dumps([
            {"label": "pothole", "box": [0, 0, 10, 10], "confidence": .9}])}]
        with self.assertRaisesRegex(ValueError, "Incomplete image coverage"):
            evaluate(annotations, predictions, .5)

    def test_empty_detection_row_still_counts_reference_as_missed(self):
        annotations = [{"image": "a.jpg", "official_objects": json.dumps([
            {"class": "D40", "box": [0, 0, 10, 10]}])}]
        models, _ = evaluate(annotations, [{"model": "m", "image": "a.jpg", "detections": "[]"}], .5)
        self.assertEqual(models["m"]["overall"]["FN"], 1)

    def test_zero_true_positives_has_zero_f1_when_rates_defined(self):
        self.assertEqual(rates({"TP": 0, "FP": 1, "FN": 1})["f1"], 0)
        self.assertIsNone(rates({"TP": 0, "FP": 0, "FN": 1})["precision"])

    def test_nonfinite_coordinates_are_rejected(self):
        self.assertFalse(valid_box([0, 0, float("inf"), 10]))
        self.assertFalse(valid_box([0, float("nan"), 10, 10]))


if __name__ == "__main__":
    unittest.main()
