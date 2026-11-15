"""Reporting regressions using synthetic observations, not model accuracy tests."""

import unittest

from src.helmet_detector import Detection
from src.report_generator import DetectionReport


class TestHeadExclusionCounts(unittest.TestCase):
    def report(self, observations):
        report = DetectionReport("clip.mp4")
        for frame, (category, linked) in enumerate(observations):
            report.add_frame(frame, [Detection(category, category, 0.9, (0, 0, 20, 20),
                                               track_id=1, on_motorcycle=linked)], 0.01)
        return report.summary()

    def test_long_head_with_split_classes_is_conflicting_not_short_lived(self):
        summary = self.report([("helmet", True)] * 2 + [("no_helmet", True)] * 2)
        for category in ("helmet", "no_helmet"):
            counts = summary["categories"][category]
            self.assertEqual(counts["unique_objects"], 0)
            self.assertEqual(counts["short_lived_tracks"], 0)
            self.assertEqual(counts["inconsistent_tracks"], 1)
        candidates = summary["helmet_violations"]
        self.assertEqual(candidates["short_lived_tracks"], 0)
        self.assertEqual(candidates["inconsistent_tracks"], 1)

    def test_long_no_helmet_track_with_one_link_is_insufficient_link_agreement(self):
        summary = self.report([("no_helmet", True)] + [("no_helmet", False)] * 3)
        self.assertEqual(summary["categories"]["no_helmet"]["unique_objects"], 1)
        candidates = summary["helmet_violations"]
        self.assertEqual(candidates["unique_riders_without_helmet"], 0)
        self.assertEqual(candidates["short_lived_tracks"], 0)
        self.assertEqual(candidates["inconsistent_tracks"], 1)

    def test_actual_short_head_stays_in_short_lived_bucket(self):
        summary = self.report([("no_helmet", True)] * 2)
        for counts in (summary["categories"]["no_helmet"], summary["helmet_violations"]):
            self.assertEqual(counts["short_lived_tracks"], 1)
            self.assertEqual(counts["inconsistent_tracks"], 0)


if __name__ == "__main__":
    unittest.main()
