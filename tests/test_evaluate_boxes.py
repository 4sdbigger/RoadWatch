import json
import unittest

from evaluate_boxes import evaluate, iou, match_boxes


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


if __name__ == "__main__":
    unittest.main()
