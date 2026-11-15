"""Known-result examples for AP, confidence tuning and detector evaluation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from evaluation.detection_metrics import average_precision, summarize_detection_metrics, threshold_curve
from evaluation.evaluate_helmet_model import evaluate, operating_predictions


class TestDetectionMetrics(unittest.TestCase):
    def test_ap_known_orderings_and_unseen_class(self):
        self.assertEqual(average_precision([(0.9, True), (0.8, False)], 1), 1.0)
        self.assertEqual(average_precision([(0.9, False), (0.8, True)], 1), 0.5)
        self.assertAlmostEqual(average_precision([(0.9, True)], 2), 51 / 101)
        self.assertEqual(average_precision([], 2), 0.0)
        self.assertIsNone(average_precision([(0.9, False)], 0))

    def test_matching_is_per_image_and_per_class_and_rejects_duplicates(self):
        box = (0, 0, 20, 20)
        samples = [([(0, 0.8, box), (0, 0.7, box), (1, 0.9, box)], [(0, box)]),
                   ([(0, 0.95, box)], [])]
        metrics = summarize_detection_metrics(samples, ["helmet", "no_helmet", "absent"])
        helmet = metrics["per_class"]["helmet"]
        # The higher-score detection on a negative image is an FP, not a match
        # against a truth in another image. The duplicate is also an FP.
        self.assertEqual(helmet["AP50"], 0.5)
        low = helmet["confidence_curve"][0]
        self.assertEqual((low["TP"], low["FP"], low["FN"]), (1, 2, 0))
        self.assertIsNone(metrics["per_class"]["no_helmet"]["AP50"])
        self.assertEqual(metrics["per_class"]["no_helmet"]["confidence_curve"][0]["FP"], 1)
        self.assertEqual(metrics["classes_with_ground_truth"], 1)
        self.assertEqual(metrics["mAP50"], 0.5)

    def test_localization_quality_changes_ap_at_stricter_iou(self):
        metrics = summarize_detection_metrics([([(0, 0.9, (0, 0, 20, 20))],
                                                 [(0, (0, 0, 16, 20))])], ["car"])
        car = metrics["per_class"]["car"]
        self.assertEqual(car["AP50"], 1.0)
        self.assertEqual(car["AP_by_IoU"]["0.95"], 0.0)
        self.assertLess(car["AP50_95"], car["AP50"])

    def test_standard_iou_sweep_accepts_the_exact_decimal_boundary(self):
        metrics = summarize_detection_metrics(
            [([(0, 0.9, (0, 0, 100, 100))], [(0, (0, 0, 85, 100))])], ["car"])
        self.assertEqual(metrics["per_class"]["car"]["AP_by_IoU"]["0.85"], 1.0)
        self.assertEqual(metrics["per_class"]["car"]["AP_by_IoU"]["0.90"], 0.0)

    def test_threshold_sweep_keeps_equal_scores_together(self):
        curve = threshold_curve([(0.6, True), (0.6, False), (0.3, True)], 2, [0.3, 0.6, 0.9])
        self.assertEqual([(m["TP"], m["FP"], m["FN"]) for m in curve],
                         [(2, 1, 0), (1, 1, 1), (0, 0, 2)])

    def test_ineligible_head_cannot_suppress_an_eligible_alternative(self):
        box = (0, 0, 20, 20)
        predictions = [(1, 0.49, box), (0, 0.46, box)]
        kept = operating_predictions(predictions, ["helmet", "no_helmet"], 0.45,
                                     {"no_helmet": 0.50}, suppress_head_conflicts=True)
        self.assertEqual(kept, [(0, 0.46, box)])
        kept = operating_predictions(predictions, ["helmet", "no_helmet"], 0.45,
                                     {"no_helmet": 0.48}, suppress_head_conflicts=True)
        self.assertEqual(kept, [(1, 0.49, box)])

    def test_operating_helmet_predictions_match_live_postprocessing(self):
        from src.config import DetectionConfig
        from src.helmet_detector import Detection, TrafficDetector
        config = DetectionConfig()
        detector = TrafficDetector.__new__(TrafficDetector)
        detector.config = config
        detector.road_model = object()
        detector.helmet_model = object()
        detector.plate_reader = None
        predictions = [(0, 0.8, (10, 10, 30, 30)), (1, 0.8, (10, 10, 30, 30)),
                       (0, 0.9, (50, 50, 90, 90)), (0, 0.7, (60, 60, 80, 80)),
                       (1, 0.49, (110, 10, 130, 30)), (0, 0.46, (110, 10, 130, 30))]
        labels = ["helmet", "no_helmet"]
        for ordered in (predictions, predictions[::-1]):
            heads = [Detection(labels[c], labels[c], score, box) for c, score, box in ordered]
            with patch.object(detector, "_run_model", side_effect=[[], heads]):
                live = detector.detect(np.zeros((150, 150, 3), np.uint8))
            evaluated = operating_predictions(ordered, labels, config.helmet_confidence,
                                              {"no_helmet": config.no_helmet_confidence},
                                              suppress_head_conflicts=True)
            self.assertEqual([(labels.index(d.label), d.confidence, d.box) for d in live
                              if d.label != "helmet_uncertain"], evaluated)
            self.assertEqual(sum(d.label == "helmet_uncertain" for d in live), 1)
            self.assertEqual(len(evaluated), 2)

    def test_evaluation_separates_operating_thresholds_from_ap_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            (dataset / "images").mkdir()
            (dataset / "labels").mkdir()
            cv2.imwrite(str(dataset / "images" / "frame.png"), np.zeros((100, 100, 3), np.uint8))
            (dataset / "labels" / "frame.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            boxes = MagicMock()
            boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[40, 40, 60, 60]])
            boxes.conf.cpu.return_value.numpy.return_value = np.array([0.48])
            boxes.cls.cpu.return_value.numpy.return_value = np.array([1])
            model = MagicMock(names={0: "helmet", 1: "no_helmet"})
            model.predict.return_value = [SimpleNamespace(boxes=boxes)]
            with patch("evaluation.evaluate_helmet_model.YOLO", return_value=model):
                metrics = evaluate(dataset, Path("model.pt"), 0.45, 640,
                                   class_thresholds={"no_helmet": 0.50})
            self.assertEqual(metrics["per_class"]["no_helmet"]["FN"], 1)
            self.assertEqual(metrics["average_precision"]["per_class"]["no_helmet"]["AP50"], 1.0)
            self.assertEqual(model.predict.call_args.kwargs["conf"], 0.001)
            self.assertEqual(metrics["class_confidence_thresholds"]["no_helmet"], 0.5)

    def test_invalid_options_fail_before_loading_model(self):
        for options in ({"confidence": float("nan")}, {"image_size": 0},
                        {"iou_threshold": 0}, {"inference_confidence": 1.1},
                        {"class_thresholds": {"helmet": float("inf")}}, {"max_detections": True}):
            with self.subTest(options=options), patch("evaluation.evaluate_helmet_model.YOLO") as model:
                arguments = {"confidence": 0.5, "image_size": 640, **options}
                with self.assertRaises(ValueError):
                    evaluate(Path("missing"), Path("model.pt"), **arguments)
                model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
