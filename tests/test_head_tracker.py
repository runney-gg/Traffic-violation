"""Head IDs follow resolved source observations, not native output ordering."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from ultralytics.engine.results import Boxes

from src.head_tracker import HeadTracker


class TestHeadTracker(unittest.TestCase):
    @staticmethod
    def head(label="helmet", x=10):
        return SimpleNamespace(label=label, category=label, confidence=0.8,
                               box=(x, 10, x + 20, 30), track_id=99)

    def native_modules(self, rows):
        base_module = ModuleType("ultralytics.trackers.basetrack")
        base_module.BaseTrack = type("BaseTrack", (), {"_count": 20})
        byte_module = ModuleType("ultralytics.trackers.byte_tracker")
        byte_module.BYTETracker = MagicMock()
        tracker = byte_module.BYTETracker.return_value
        tracker.update.return_value = np.asarray(rows, dtype=np.float32).reshape(-1, 8)
        return base_module, byte_module, tracker

    def test_fallback_keeps_identity_when_helmet_class_changes(self):
        tracker = HeadTracker()
        first, second = [self.head()], [self.head("no_helmet", 12)]
        self.assertIs(tracker.update(first, None), first)
        self.assertIs(tracker.update(second, None), second)
        self.assertEqual(first[0].track_id, second[0].track_id)

    def test_uncertain_observations_retain_identity_between_known_classes(self):
        tracker = HeadTracker()
        ids = []
        for label in ("no_helmet", "helmet_uncertain", "helmet"):
            detections = [self.head(label)]
            tracker.update(detections, None)
            ids.append(detections[0].track_id)
        self.assertEqual(ids, [1, 1, 1])

    def test_native_maps_detection_indices_and_preserves_original_evidence(self):
        # Native rows are deliberately reordered and have predicted geometry,
        # labels and scores that must not replace the original observations.
        base, byte, native = self.native_modules([
            [999, 999, 1000, 1000, 7, 0.1, 0, 1],
            [0, 0, 1, 1, 8, 0.2, 1, 0],
        ])
        def initialize(*args, **kwargs):
            base.BaseTrack._count = 2
            return native

        byte.BYTETracker.side_effect = initialize
        heads = [self.head(), self.head("no_helmet", 80), self.head("helmet_uncertain", 150)]
        evidence = [(d.box, d.label, d.confidence) for d in heads]
        frame = np.zeros((200, 300, 3), np.uint8)
        with patch.dict(sys.modules, {base.__name__: base, byte.__name__: byte}):
            tracker = HeadTracker(native=True)
            self.assertIsNone(tracker.tracker)
            self.assertIs(tracker.update(heads, frame), heads)
        self.assertEqual([d.track_id for d in heads], [8, 7, -1])
        self.assertEqual(base.BaseTrack._count, 20)
        self.assertEqual([(d.box, d.label, d.confidence) for d in heads], evidence)
        boxes, supplied_frame = native.update.call_args.args
        self.assertIsInstance(boxes, Boxes)
        self.assertIs(supplied_frame, frame)
        np.testing.assert_array_equal(boxes.cls, [0, 1, 2])
        np.testing.assert_array_equal(boxes.xyxy, [d.box for d in heads])
        self.assertEqual(boxes.data.dtype, np.float32)

    def test_native_empty_updates_advance_and_do_not_reinitialize(self):
        base, byte, native = self.native_modules([])
        frame = np.zeros((20, 20, 3), np.uint8)
        with patch.dict(sys.modules, {base.__name__: base, byte.__name__: byte}):
            tracker = HeadTracker(native=True)
            self.assertEqual(tracker.update([], frame), [])
            self.assertEqual(tracker.update([], frame), [])
        byte.BYTETracker.assert_called_once()
        self.assertEqual(native.update.call_count, 2)
        self.assertEqual(native.update.call_args.args[0].data.shape, (0, 6))

    def test_native_counter_is_restored_after_initialization_and_update_failure(self):
        base, byte, native = self.native_modules([])

        def initialize(*args, **kwargs):
            base.BaseTrack._count = 0
            return native

        def fail(*args, **kwargs):
            base.BaseTrack._count = 1
            raise RuntimeError("failed association")

        byte.BYTETracker.side_effect = initialize
        native.update.side_effect = fail
        with patch.dict(sys.modules, {base.__name__: base, byte.__name__: byte}):
            with self.assertRaisesRegex(RuntimeError, "failed association"):
                HeadTracker(native=True).update([self.head()], np.zeros((40, 40, 3), np.uint8))
        self.assertEqual(base.BaseTrack._count, 20)

    def test_native_rejects_invalid_or_duplicate_output_assignments(self):
        base, byte, native = self.native_modules([
            [0, 0, 1, 1, 7, 0.8, 0, float("nan")],
            [0, 0, 1, 1, 7, 0.8, 0, 1.5],
            [0, 0, 1, 1, 7, 0.8, 0, 6],
            [0, 0, 1, 1, 7, 0.8, 0, 0],
            [0, 0, 1, 1, 8, 0.8, 0, 0],
            [0, 0, 1, 1, 7, 0.8, 0, 1],
            [0, 0, 1, 1, -1, 0.8, 0, 2],
        ])
        heads = [self.head(x=x) for x in (0, 40, 80)]
        with patch.dict(sys.modules, {base.__name__: base, byte.__name__: byte}):
            HeadTracker(native=True).update(heads, np.zeros((100, 100, 3), np.uint8))
        self.assertEqual([d.track_id for d in heads], [7, -1, -1])


if __name__ == "__main__":
    unittest.main()
