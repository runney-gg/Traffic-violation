"""
Small automatic tests. They check our own logic (IoU, matching, rider
linking, reports) with made-up boxes - they do NOT measure model accuracy.

Run from the project folder:
    python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evaluate_helmet_model import box_iou, match_predictions  # noqa: E402
from src.helmet_detector import Detection, link_heads_to_riders  # noqa: E402
from src.report_generator import DetectionReport  # noqa: E402


class TestIoU(unittest.TestCase):
    def test_same_box(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_no_overlap(self):
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_half_overlap(self):
        # overlap 50, union 150 -> 1/3
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)


class TestMatching(unittest.TestCase):
    def test_correct_wrong_missed_and_extra(self):
        truths = [(0, (0, 0, 10, 10)),        # helmet, found correctly
                  (1, (50, 50, 60, 60)),      # no_helmet, predicted as helmet
                  (0, (100, 100, 110, 110))]  # helmet, missed
        predictions = [(0, 0.9, (0, 0, 10, 10)),
                       (0, 0.8, (50, 50, 60, 60)),
                       (1, 0.7, (200, 200, 210, 210))]  # nothing there
        pairs = sorted(match_predictions(predictions, truths), key=str)
        self.assertIn((0, 0), pairs)       # true positive
        self.assertIn((1, 0), pairs)       # wrong class
        self.assertIn((0, None), pairs)    # missed
        self.assertIn((None, 1), pairs)    # false positive
        self.assertEqual(len(pairs), 4)


class TestRiderLinking(unittest.TestCase):
    def make(self, label, category, box):
        return Detection(label=label, category=category, confidence=0.9, box=box)

    def test_head_inside_rider_is_violation(self):
        rider = self.make("rider", "rider", (100, 100, 200, 300))
        head = self.make("no_helmet", "no_helmet", (130, 110, 170, 150))
        link_heads_to_riders([head], [rider])
        self.assertTrue(head.is_violation)

    def test_head_above_motorcycle_is_linked(self):
        bike = self.make("motorcycle", "motorcycle", (100, 200, 200, 300))
        head = self.make("helmet", "helmet", (130, 130, 170, 170))
        link_heads_to_riders([head], [bike])
        self.assertTrue(head.on_motorcycle)
        self.assertFalse(head.is_violation)   # wearing a helmet

    def test_pedestrian_head_is_not_violation(self):
        bike = self.make("motorcycle", "motorcycle", (100, 200, 200, 300))
        head = self.make("no_helmet", "no_helmet", (500, 130, 540, 170))
        link_heads_to_riders([head], [bike])
        self.assertFalse(head.is_violation)


class TestReport(unittest.TestCase):
    def test_total_vehicles_counts_track_once_across_class_changes(self):
        report = DetectionReport("test.mp4")
        for frame, category in enumerate(["motorcycle", "vehicle", "motorcycle"]):
            vehicle = Detection(category, category, 0.8, (0, 0, 10, 10), track_id=7)
            report.add_frame(frame, [vehicle], detection_seconds=0.1)
        total = report.summary()["vehicles_total"]
        self.assertEqual(total["detections"], 3)
        self.assertEqual(total["unique_tracked_objects"], 1)

    def test_untracked_vehicles_are_reported_but_not_in_unique_count(self):
        report = DetectionReport("test.mp4")
        report.add_frame(0, [Detection("car", "vehicle", 0.9, (0, 0, 10, 10))], 0.1)
        total = report.summary()["vehicles_total"]
        self.assertEqual(total["untracked_detections"], 1)
        self.assertEqual(total["unique_tracked_objects"], 0)

    def test_report_explains_excluded_tracks_and_untracked_candidates(self):
        report = DetectionReport("test.mp4")
        bike = Detection("motorcycle", "motorcycle", 0.8, (0, 0, 10, 10), track_id=7)
        tracked_head = Detection("no_helmet", "no_helmet", 0.8, (0, 0, 10, 10),
                                 track_id=8, on_motorcycle=True)
        untracked_head = Detection("no_helmet", "no_helmet", 0.7, (0, 0, 10, 10),
                                   on_motorcycle=True)
        report.add_frame(0, [bike, tracked_head, untracked_head], 0.1)
        summary = report.summary()
        self.assertEqual(summary["vehicles_total"]["short_lived_tracks"], 1)
        self.assertEqual(summary["categories"]["no_helmet"]["short_lived_tracks"], 1)
        self.assertEqual(summary["categories"]["no_helmet"]["untracked_detections"], 1)
        self.assertEqual(summary["helmet_violations"]["short_lived_tracks"], 1)
        self.assertEqual(summary["helmet_violations"]["untracked_detections"], 1)
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)

    def test_duplicate_track_in_one_frame_does_not_become_stable(self):
        report = DetectionReport("test.mp4")
        bike = Detection("motorcycle", "motorcycle", 0.8, (0, 0, 10, 10), track_id=7)
        for _ in range(3):
            report.add_frame(0, [bike], 0.1)
        self.assertEqual(report.summary()["vehicles_total"]["unique_tracked_objects"], 0)

    def test_duplicate_detections_do_not_inflate_category_or_violation_tracks(self):
        report = DetectionReport("test.mp4")
        head = Detection("no_helmet", "no_helmet", 0.8, (0, 0, 10, 10), track_id=7,
                         on_motorcycle=True)
        report.add_frame(0, [head, head, head], 0.1)
        summary = report.summary()
        self.assertEqual(summary["categories"]["no_helmet"]["unique_objects"], 0)
        self.assertEqual(summary["helmet_violations"]["unique_riders_without_helmet"], 0)

    def test_unique_counts_use_track_ids(self):
        report = DetectionReport("test.mp4")
        for frame in range(3):   # the same motorcycle (track 7) in 3 frames
            bike = Detection("motorcycle", "motorcycle", 0.8, (0, 0, 10, 10), track_id=7)
            report.add_frame(frame, [bike], detection_seconds=0.1)
        motorcycle = report.summary()["categories"]["motorcycle"]
        self.assertEqual(motorcycle["detections"], 3)
        self.assertEqual(motorcycle["unique_objects"], 1)
        self.assertAlmostEqual(motorcycle["average_confidence"], 0.8)

    def test_short_lived_track_is_not_counted(self):
        report = DetectionReport("test.mp4")
        flicker = Detection("motorcycle", "motorcycle", 0.5, (0, 0, 10, 10), track_id=99)
        report.add_frame(0, [flicker], detection_seconds=0.1)   # seen in only 1 frame
        motorcycle = report.summary()["categories"]["motorcycle"]
        self.assertEqual(motorcycle["detections"], 1)
        self.assertEqual(motorcycle["unique_objects"], 0)


if __name__ == "__main__":
    unittest.main()
