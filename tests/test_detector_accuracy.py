"""Regression checks for inference, association and temporal evidence, without weights."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from run_detection import build_parser
from src.config import DetectionConfig
from src.helmet_detector import Detection, TrafficDetector, link_heads_to_riders
from src.report_generator import DetectionReport


class TestDetectionConfiguration(unittest.TestCase):
    def test_rejects_invalid_thresholds_and_dimensions(self):
        for kwargs in ({"road_confidence": float("nan")}, {"nms_iou": 0},
                       {"helmet_confidence": 1.1}, {"max_detections": True},
                       {"road_image_size": 0}, {"class_confidences": {"unknown": 0.4}},
                       {"class_confidences": {"car": float("inf")}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DetectionConfig(**kwargs)

    def test_class_threshold_override_is_an_immutable_snapshot(self):
        thresholds = {"car": 0.2, "no_helmet": 0.6}
        config = DetectionConfig(class_confidences=thresholds)
        thresholds["car"] = 0.9
        self.assertEqual(config.threshold_for("car"), 0.2)
        self.assertEqual(config.threshold_for("no_helmet"), 0.6)
        self.assertEqual(config.inference_floor(), 0.2)
        self.assertEqual(json.loads(json.dumps(config.to_dict()))["class_confidences"]["car"], 0.2)

    def test_cli_exposes_camera_and_domain_settings(self):
        args = build_parser().parse_args(["input.jpg", "--class-conf", "car=0.4", "--indian-ocr",
                                          "--helmet-imgsz", "1600"])
        self.assertEqual(args.class_conf, [("car", 0.4)])
        self.assertTrue(args.indian_ocr)
        self.assertEqual(args.helmet_imgsz, 1600)
        self.assertFalse(build_parser().parse_args(["input.jpg"]).indian_ocr)

    def test_helmet_resolution_default_is_shared_with_cli(self):
        self.assertEqual(DetectionConfig().helmet_image_size, 1920)
        self.assertEqual(build_parser().parse_args(["input.jpg"]).helmet_imgsz, 1920)

    def test_overrides_must_exist_in_the_loaded_models(self):
        config = DetectionConfig(class_confidences={"vehicle": 0.4})
        with self.assertRaisesRegex(ValueError, "absent from the loaded models"):
            config.validate_model_labels(["vehicle fallback", "helmet", "no_helmet"])
        config.validate_model_labels(["vehicle", "helmet", "no_helmet"])

    def test_swapped_or_mislabelled_models_fail_before_plate_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            road, helmet = Path(directory) / "road.pt", Path(directory) / "helmet.pt"
            road.touch()
            helmet.touch()
            for road_names, helmet_names, message in (
                    ({0: "helmet", 1: "no_helmet"}, {0: "car"}, "no supported road classes"),
                    ({0: "motorcycle"}, {0: "helmet", 1: "no-helmet"}, "exact class names")):
                with self.subTest(road_names=road_names, helmet_names=helmet_names):
                    with patch("src.helmet_detector.YOLO", side_effect=[
                            SimpleNamespace(names=road_names), SimpleNamespace(names=helmet_names)]):
                        with self.assertRaisesRegex(ValueError, message):
                            TrafficDetector(road, helmet, enable_plates=False)

    def test_override_for_a_class_only_in_the_wrong_stage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            road, helmet = Path(directory) / "road.pt", Path(directory) / "helmet.pt"
            road.touch()
            helmet.touch()
            models = [SimpleNamespace(names={0: "motorcycle"}),
                      SimpleNamespace(names={0: "helmet", 1: "no_helmet", 2: "car"})]
            with patch("src.helmet_detector.YOLO", side_effect=models):
                with self.assertRaisesRegex(ValueError, "absent from the loaded models"):
                    TrafficDetector(road, helmet, enable_plates=False,
                                    config=DetectionConfig(class_confidences={"car": 0.4}))


class TestInferencePostprocessing(unittest.TestCase):
    @staticmethod
    def model_result(boxes, scores, classes, names, ids=None):
        return SimpleNamespace(boxes=SimpleNamespace(
            xyxy=torch.tensor(boxes, dtype=torch.float32),
            conf=torch.tensor(scores), cls=torch.tensor(classes),
            id=torch.tensor(ids) if ids is not None else None,
            __len__=lambda: len(boxes)), names=names)

    def test_model_output_clips_boxes_and_rejects_invalid_predictions(self):
        result = self.model_result(
            [(-4, -2, 12, 12), (2, 2, 2, 8), (0, 0, 5, 5), (0, 0, 5, 5),
             (0, 0, 5, 5), (0, 0, 5, 5), (0, 0, 5, 5)],
            [0.9, 0.9, float("nan"), 0.8, 0.8, 0.8, 0.9],
            [14, 14, 14, float("nan"), 0.5, 999, 14], {14: "vehicle fallback"},
            [7, 8, 9, 10, 11, 12, float("nan")])
        # Special methods are resolved on the type by len().
        result.boxes = type("Boxes", (), {**vars(result.boxes), "__len__": lambda _: 7})()
        model = MagicMock()
        model.predict.return_value = [result]
        detections = TrafficDetector._run_model(model, np.zeros((10, 10, 3), np.uint8), False, 640, 0.35)
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0].box, (0, 0, 10, 10))
        self.assertEqual(detections[0].category, "vehicle")
        self.assertEqual(detections[1].track_id, -1)
        self.assertEqual(model.predict.call_args.kwargs["max_det"], 1000)

    def detector(self):
        detector = TrafficDetector.__new__(TrafficDetector)
        detector.config = DetectionConfig()
        detector.road_model = object()
        detector.helmet_model = object()
        detector.plate_reader = None
        detector.tracking_backend = None
        return detector

    def test_class_thresholds_precede_conflicting_head_suppression(self):
        detector = self.detector()
        helmet = Detection("helmet", "helmet", 0.46, (10, 10, 30, 30))
        ineligible = Detection("no_helmet", "no_helmet", 0.49, (10, 10, 30, 30))
        with patch.object(detector, "_run_model", side_effect=[[], [ineligible, helmet]]):
            found = detector.detect(np.zeros((50, 50, 3), np.uint8))
        self.assertEqual(found, [helmet])

    def test_conflicting_heads_cast_only_one_detection(self):
        detector = self.detector()
        heads = [Detection("helmet", "helmet", 0.7, (10, 10, 30, 30)),
                 Detection("no_helmet", "no_helmet", 0.8, (10, 10, 30, 30))]
        with patch.object(detector, "_run_model", side_effect=[[], heads]):
            found = detector.detect(np.zeros((50, 50, 3), np.uint8))
        self.assertEqual([d.label for d in found], ["no_helmet"])

    def test_equal_score_head_conflicts_are_uncertain_in_both_orders(self):
        heads = [Detection("helmet", "helmet", 0.8, (10, 10, 30, 30)),
                 Detection("no_helmet", "no_helmet", 0.8, (10, 10, 30, 30))]
        for order in (heads, heads[::-1]):
            detector = self.detector()
            with patch.object(detector, "_run_model", side_effect=[[], order]):
                found = detector.detect(np.zeros((50, 50, 3), np.uint8))
            self.assertEqual([d.label for d in found], ["helmet_uncertain"])
            self.assertFalse(found[0].is_violation)
        self.assertEqual([d.label for d in heads], ["helmet", "no_helmet"])

    def test_native_head_tracking_receives_resolved_observations_and_weak_recovery(self):
        detector = self.detector()
        detector.tracking_backend = "bytetrack"
        detector.helmet_native_tracker = MagicMock()
        frame = np.zeros((100, 100, 3), np.uint8)
        eligible = Detection("helmet", "helmet", 0.46, (10, 10, 30, 30))
        ineligible_conflict = Detection("no_helmet", "no_helmet", 0.49, (10, 10, 30, 30))
        weak = Detection("helmet", "helmet", 0.2, (60, 60, 80, 80))
        heads = [eligible, ineligible_conflict, weak]
        with patch.object(detector, "_run_model", side_effect=[[], heads]) as run:
            found = detector.detect(frame, use_tracking=True)
        self.assertTrue(run.call_args_list[0].args[2])  # road still uses native tracking
        self.assertFalse(run.call_args_list[1].args[2])  # head model predicts before tracking
        self.assertEqual(run.call_args_list[1].kwargs["min_confidence"], 0.1)
        tracked, actual_frame = detector.helmet_native_tracker.update.call_args.args
        self.assertEqual(tracked, [eligible, weak])
        self.assertIs(actual_frame, frame)
        self.assertEqual(found, [eligible])  # weak observations never enter class votes

    def test_abstained_native_head_cannot_be_replaced_by_a_weak_class(self):
        detector = self.detector()
        detector.tracking_backend = "bytetrack"
        detector.helmet_native_tracker = MagicMock()
        heads = [Detection(label, label, score, (10, 10, 30, 30))
                 for label, score in (("helmet", 0.8), ("no_helmet", 0.8), ("helmet", 0.2))]
        with patch.object(detector, "_run_model", side_effect=[[], heads]):
            found = detector.detect(np.zeros((50, 50, 3), np.uint8), use_tracking=True)
        self.assertEqual([d.label for d in found], ["helmet_uncertain"])
        self.assertEqual([d.label for d in detector.helmet_native_tracker.update.call_args.args[0]],
                         ["helmet_uncertain"])

    def test_ambiguous_frames_stay_on_the_head_track_and_reduce_agreement(self):
        from src.tracking import BoxTracker
        detector = self.detector()
        detector.tracking_backend = "box_tracker"
        detector.road_box_tracker = BoxTracker()
        detector.helmet_box_tracker = BoxTracker()
        report = DetectionReport("uncertain.mp4")
        for number in range(9):
            rider = Detection("rider", "rider", 0.9, (10, 0, 80, 150))
            heads = [Detection("no_helmet", "no_helmet", 0.8, (30, 10, 50, 30))]
            if number >= 3:
                heads.append(Detection("helmet", "helmet", 0.8, (30, 10, 50, 30)))
            with patch.object(detector, "_run_model", side_effect=[[rider], heads]):
                found = detector.detect(np.zeros((200, 200, 3), np.uint8), use_tracking=True,
                                        frame_number=number)
            report.add_frame(number, found, 0.01)
        summary = report.summary()
        self.assertEqual(len(summary["head_assessments"]), 1)
        assessment = summary["head_assessments"][0]
        self.assertEqual(assessment["frames_seen"], 9)
        self.assertEqual(assessment["ambiguous_frames"], 6)
        self.assertEqual(assessment["status"], "review")
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)
        self.assertEqual(summary["categories"]["helmet_uncertain"]["detections"], 6)

    def test_invalid_input_is_rejected_before_inference(self):
        detector = self.detector()
        for frame in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.uint8),
                      np.zeros((10, 10, 3), np.float32)):
            with self.subTest(frame=type(frame)), self.assertRaisesRegex(ValueError, "BGR"):
                detector.detect(frame)


class TestConservativeRiderLinking(unittest.TestCase):
    def test_head_near_motorcycle_wheels_is_not_a_rider(self):
        bike = Detection("motorcycle", "motorcycle", 0.9, (100, 200, 200, 300))
        head = Detection("no_helmet", "no_helmet", 0.9, (130, 260, 150, 280))
        link_heads_to_riders([head], [bike])
        self.assertFalse(head.is_violation)

    def test_head_inside_rider_legs_is_not_linked(self):
        rider = Detection("rider", "rider", 0.9, (100, 100, 200, 300))
        head = Detection("no_helmet", "no_helmet", 0.9, (130, 250, 150, 270))
        link_heads_to_riders([head], [rider])
        self.assertFalse(head.is_violation)

    def test_detected_pedestrian_prevents_motorcycle_only_fallback(self):
        bike = Detection("motorcycle", "motorcycle", 0.9, (100, 200, 200, 300))
        pedestrian = Detection("person", "person", 0.9, (100, 100, 180, 300))
        head = Detection("no_helmet", "no_helmet", 0.9, (130, 120, 150, 140))
        link_heads_to_riders([head], [bike, pedestrian])
        self.assertFalse(head.is_violation)

    def test_link_records_source_and_resets_stale_associations(self):
        bike = Detection("motorcycle", "motorcycle", 0.9, (100, 200, 200, 300), track_id=23)
        head = Detection("no_helmet", "no_helmet", 0.9, (130, 130, 150, 150))
        link_heads_to_riders([head], [bike])
        self.assertEqual((head.association_source, head.vehicle_track_id), ("motorcycle", 23))
        link_heads_to_riders([head], [])
        self.assertEqual((head.on_motorcycle, head.association_source, head.vehicle_track_id), (False, "", -1))

    def test_visible_cyclist_is_not_a_motorcycle_helmet_candidate(self):
        rider = Detection("rider", "rider", 0.9, (100, 100, 200, 300))
        bicycle = Detection("bicycle", "vehicle", 0.9, (100, 200, 200, 320))
        head = Detection("no_helmet", "no_helmet", 0.9, (130, 110, 170, 150))
        link_heads_to_riders([head], [rider, bicycle])
        self.assertFalse(head.is_violation)


class TestTemporalHelmetEvidence(unittest.TestCase):
    def report(self, labels, linked=True):
        report = DetectionReport("evidence.mp4")
        for frame, label in enumerate(labels):
            report.add_frame(frame, [Detection(label, label, 0.8, (0, 0, 10, 10),
                                               track_id=1, on_motorcycle=linked)], 0.1)
        return report

    def test_class_flicker_does_not_count_one_head_twice(self):
        summary = self.report(["helmet"] * 6 + ["no_helmet"] * 3).summary()
        self.assertEqual(summary["categories"]["helmet"]["unique_objects"], 0)  # 6/9 is below .67
        self.assertEqual(summary["categories"]["no_helmet"]["unique_objects"], 0)
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)
        self.assertEqual(summary["helmet_violations"]["inconsistent_tracks"], 1)

    def test_dominant_helmet_evidence_prevents_false_candidate(self):
        summary = self.report(["helmet"] * 9 + ["no_helmet"] * 3).summary()
        self.assertEqual(summary["categories"]["helmet"]["unique_objects"], 1)
        self.assertEqual(summary["categories"]["no_helmet"]["unique_objects"], 0)
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)

    def test_consistent_candidate_requires_linking_as_well_as_no_helmet(self):
        summary = self.report(["no_helmet"] * 3 + ["helmet"]).summary()
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 1)
        unlinked = self.report(["no_helmet"] * 4, linked=False).summary()
        self.assertEqual(unlinked["helmet_violations"]["unique_riders_without_helmet"], 0)

    def test_tied_contradictory_observations_in_one_frame_remain_ambiguous(self):
        report = DetectionReport("test.mp4")
        for frame in range(3):
            report.add_frame(frame, [Detection(label, label, 0.8, (0, 0, 10, 10),
                                               track_id=1, on_motorcycle=True)
                                     for label in ("no_helmet", "helmet")], 0.1)
        summary = report.summary()
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)
        self.assertEqual(summary["head_assessments"][0]["ambiguous_frames"], 3)

    def test_evidence_exports_preserve_traceability(self):
        report = self.report(["no_helmet"] * 3)
        with tempfile.TemporaryDirectory() as directory:
            paths = report.save(Path(directory))
            with paths["heads_csv"].open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["status"], "consistent_no_helmet")
            self.assertEqual(row["linked_no_helmet_frames"], "3")
            with paths["detections_csv"].open(newline="", encoding="utf-8") as stream:
                self.assertIn("association_source", next(csv.DictReader(stream)))

    def test_tied_association_disagreement_cannot_depend_on_detection_order(self):
        for linked_order in ((True, False), (False, True)):
            with self.subTest(linked_order=linked_order):
                report = DetectionReport("test.mp4")
                for frame in range(3):
                    report.add_frame(frame, [Detection("no_helmet", "no_helmet", 0.8, (0, 0, 10, 10),
                                                       track_id=1, on_motorcycle=linked)
                                             for linked in linked_order], 0.1)
                summary = report.summary()
                self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)
                self.assertEqual(summary["head_assessments"][0]["linked_no_helmet_frames"], 0)


if __name__ == "__main__":
    unittest.main()
