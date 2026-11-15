import unittest
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

from src.helmet_detector import Detection, TrafficDetector
from src.association import maximum_weight_assignment
from src.tracking import BoxTracker


class TestGlobalAssignment(unittest.TestCase):
    def test_ambiguous_best_edge_does_not_strand_second_track(self):
        pairs = maximum_weight_assignment(2, 2, [(0, 0, 0.95), (0, 1, 0.90), (1, 0, 0.90)])
        self.assertEqual(set(pairs), {(0, 1), (1, 0)})

    def test_unmatched_rows_never_take_forbidden_pairs(self):
        self.assertEqual(maximum_weight_assignment(3, 2, [(1, 0, 1.0)]), [(1, 0)])
        self.assertEqual(maximum_weight_assignment(2, 2, []), [])

    def test_only_positive_edges_can_match(self):
        self.assertEqual(maximum_weight_assignment(2, 3, [(0, 0, 0), (1, 1, -1)]), [])

    def test_rejects_nonfinite_scores(self):
        with self.assertRaises(ValueError):
            maximum_weight_assignment(1, 1, [(0, 0, float("nan"))])


class TestFallbackTracker(unittest.TestCase):
    @staticmethod
    def car(x, width=20):
        return Detection("car", "vehicle", 0.9, (x, 0, x + width, 20))

    def test_tracks_motion_and_class_changes_without_reusing_ids(self):
        tracker = BoxTracker()
        first = [Detection("motorcycle", "motorcycle", 0.9, (10, 10, 50, 50)),
                 Detection("car", "vehicle", 0.9, (100, 10, 150, 50))]
        tracker.update(first)
        second = [Detection("car", "vehicle", 0.9, (105, 10, 155, 50)),
                  Detection("vehicle", "vehicle", 0.9, (15, 10, 55, 50))]
        tracker.update(second)
        self.assertEqual([d.track_id for d in first], [1, 2])
        self.assertEqual([d.track_id for d in second], [2, 1])

    def test_person_does_not_inherit_vehicle_id(self):
        tracker = BoxTracker()
        tracker.update([Detection("car", "vehicle", 0.9, (10, 10, 50, 50))])
        person = Detection("person", "person", 0.9, (10, 10, 50, 50))
        tracker.update([person])
        self.assertEqual(person.track_id, 2)

    def test_global_matching_preserves_both_ids_in_ambiguous_frame(self):
        tracker = BoxTracker()
        tracker.update([self.car(0), self.car(12)])
        detections = [self.car(4), self.car(-8)]
        tracker.update(detections)
        # Only track 1 can reach the second box. Greedy pairing chose track 1
        # for the first box and needlessly created a third vehicle ID.
        self.assertEqual([d.track_id for d in detections], [2, 1])
        self.assertEqual(tracker.next_id, 3)

    def test_motion_preserves_ids_after_crossing_and_missed_frame(self):
        tracker = BoxTracker()
        tracker.update([self.car(0, 40), self.car(60, 40)])
        tracker.update([self.car(20, 40), self.car(40, 40)])
        tracker.update([])
        detections = [self.car(0, 40), self.car(60, 40)]
        tracker.update(detections)
        self.assertEqual([d.track_id for d in detections], [2, 1])

    def test_large_containing_vehicle_cannot_steal_small_vehicle_id(self):
        tracker = BoxTracker()
        tracker.update([self.car(0)])
        bus = Detection("bus", "vehicle", 0.9, (-40, -40, 60, 60))
        tracker.update([bus])
        self.assertEqual(bus.track_id, 2)

    def test_invalid_geometry_is_untracked_and_does_not_corrupt_state(self):
        tracker = BoxTracker()
        tracker.update([self.car(0)])
        invalid = [Detection("car", "vehicle", 0.9, box, track_id=99)
                   for box in ((0, 0, 0, 20), (20, 0, 0, 20),
                               (float("nan"), 0, 20, 20), (0, 0, float("inf"), 20))]
        tracker.update(invalid)
        self.assertTrue(all(d.track_id == -1 for d in invalid))
        recovered = self.car(0)
        tracker.update([recovered])
        self.assertEqual(recovered.track_id, 1)
        self.assertEqual(tracker.next_id, 2)

    def test_expired_track_ids_are_never_reused(self):
        tracker = BoxTracker(max_gap=2)
        tracker.update([self.car(0)])
        tracker.update([])
        tracker.update([])
        returned = self.car(0)
        tracker.update([returned])
        self.assertEqual(returned.track_id, 2)

    def test_rejects_invalid_track_gap(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                BoxTracker(max_gap=value)


class TestNativeTrackerIds(unittest.TestCase):
    def test_initializing_another_tracker_does_not_lower_id_high_water_mark(self):
        # A new Ultralytics tracker resets BaseTrack's shared counter before
        # assigning its first IDs. Existing trackers must not reuse their IDs.
        module = ModuleType("ultralytics.trackers.basetrack")
        module.BaseTrack = type("BaseTrack", (), {"_count": 20})
        model = MagicMock()

        def initialize_tracker(*args, **kwargs):
            module.BaseTrack._count = 3
            result = MagicMock()
            result.boxes = None
            return [result]

        model.track.side_effect = initialize_tracker
        with patch.dict(sys.modules, {"ultralytics.trackers.basetrack": module}):
            self.assertEqual(TrafficDetector._run_model(model, None, True, 640, 0.5), [])
        self.assertEqual(module.BaseTrack._count, 20)
        self.assertEqual(model.track.call_args.kwargs["conf"], 0.1)
        self.assertEqual(model.track.call_args.kwargs["iou"], 0.5)
        self.assertEqual(model.track.call_args.kwargs["max_det"], 1000)

    def test_counter_is_restored_when_tracking_fails(self):
        module = ModuleType("ultralytics.trackers.basetrack")
        module.BaseTrack = type("BaseTrack", (), {"_count": 20})
        model = MagicMock()

        def fail_after_reset(*args, **kwargs):
            module.BaseTrack._count = 0
            raise RuntimeError("tracking failed")

        model.track.side_effect = fail_after_reset
        with patch.dict(sys.modules, {"ultralytics.trackers.basetrack": module}):
            with self.assertRaisesRegex(RuntimeError, "tracking failed"):
                TrafficDetector._run_model(model, None, True, 640, 0.5)
        self.assertEqual(module.BaseTrack._count, 20)


class TestTrackerReset(unittest.TestCase):
    @staticmethod
    def detector():
        detector = TrafficDetector.__new__(TrafficDetector)
        detector.road_model, detector.helmet_model = MagicMock(), MagicMock()
        detector.plate_reader = MagicMock()
        return detector

    def test_new_video_discards_fallback_tracks_and_plate_consensus(self):
        detector = self.detector()
        # Explicitly simulate the unavailable native dependency. This verifies
        # our fallback/reset logic without claiming to exercise ByteTrack.
        with patch.dict(sys.modules, {"lap": None}):
            with self.assertLogs(level="WARNING"):
                detector.reset_tracking()
            previous_tracker = detector.road_box_tracker
            previous_tracker.update([Detection("car", "vehicle", 0.9, (0, 0, 20, 20))])
            with self.assertLogs(level="WARNING"):
                detector.reset_tracking()
        self.assertEqual(detector.tracking_backend, "box_tracker")
        self.assertIsNot(previous_tracker, detector.road_box_tracker)
        self.assertEqual(detector.road_box_tracker.tracks, [])
        self.assertEqual(detector.helmet_box_tracker.tracks, [])
        self.assertEqual(detector.road_box_tracker.next_id, 1)
        self.assertIsNone(detector.road_model.predictor)
        self.assertIsNone(detector.helmet_model.predictor)
        self.assertEqual(detector.plate_reader.reset.call_count, 2)

    def test_image_reset_does_not_retain_a_tracking_backend(self):
        detector = self.detector()
        detector.tracking_backend = "box_tracker"
        detector.road_box_tracker, detector.helmet_box_tracker = BoxTracker(), BoxTracker()
        detector.reset_tracking(use_tracking=False)
        self.assertIsNone(detector.tracking_backend)
        self.assertIsNone(detector.road_box_tracker)
        self.assertIsNone(detector.helmet_box_tracker)
        detector.plate_reader.reset.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
