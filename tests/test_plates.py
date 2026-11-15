"""Regression tests for plate association, OCR confidence and reports.

These test our logic, not the accuracy of the pretrained models.
"""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.plate_reader import (PlateCandidate, PlateReader, PlateTracker,
                              deduplicate, indian_format_hint, normalize_reading, vehicle_for_plate)
from src.report_generator import DetectionReport


def candidate(box=(10, 10, 40, 25), text="AB12CD34", vehicle_id=-1,
              score=0.9, fill=100, crop_size=(15, 30)):
    return PlateCandidate(box=box, confidence=0.8, vehicle_id=vehicle_id,
                          text=text, ocr_confidence=score,
                          crop=np.full((*crop_size, 3), fill, dtype=np.uint8))


class TestPlateReadings(unittest.TestCase):
    def test_indian_format_hint_covers_bh_and_unusual_series_without_correcting_text(self):
        self.assertEqual(indian_format_hint("KA01AB1234"), "state/RTO shape")
        self.assertEqual(indian_format_hint("22BH1234A"), "BH series shape")
        self.assertEqual(indian_format_hint("UNUSUAL42"), "other or unknown")
        self.assertEqual(indian_format_hint(""), "unreadable")

    def test_padding_confidence_is_not_included(self):
        result = SimpleNamespace(text="AB12", confidence=[0.4, 0.5, 0.6, 0.7, 1, 1, 1])
        text, confidence = normalize_reading(result)
        self.assertEqual(text, "AB12")
        self.assertAlmostEqual(confidence, 0.55)

    def test_internal_padding_cannot_be_silently_removed(self):
        result = SimpleNamespace(text="AB_123", confidence=[0.99] * 6)
        self.assertEqual(normalize_reading(result), ("", 0.0))

    def test_unknown_letters_and_glyphs_cannot_manufacture_shorter_plate(self):
        for text in ("KA\u0966\u0967AB1234", "AB|1234", "AB\u00df1234", "AB?1234"):
            with self.subTest(text=text):
                self.assertEqual(normalize_reading(SimpleNamespace(text=text, confidence=0.99)), ("", 0.0))
        self.assertEqual(normalize_reading(SimpleNamespace(text="ka 01-ab.1234__", confidence=0.9)),
                         ("KA01AB1234", 0.9))

    def test_invalid_character_scores_cannot_be_averaged_into_usable_confidence(self):
        for scores in ([1.5, 0.9, 0.9, 0.9], [-0.1, 0.99, 0.99, 0.99],
                       [float("nan")] * 4, [0.9] * 3, "bad score", float("inf")):
            with self.subTest(scores=scores):
                self.assertEqual(normalize_reading(SimpleNamespace(text="AB12", confidence=scores)), ("AB12", 0.0))

    def test_indian_reader_can_return_eleven_characters(self):
        result = SimpleNamespace(text="KA01ABC1234", confidence=0.9)
        self.assertEqual(normalize_reading(result)[0], "KA01ABC1234")

    def test_overlapping_tiles_are_deduplicated(self):
        detections = [candidate((10, 10, 40, 25)), candidate((11, 10, 41, 25)),
                      candidate((50, 10, 80, 25))]
        detections[1].confidence = 0.95
        kept = deduplicate(detections)
        self.assertEqual(len(kept), 2)
        self.assertIn((11, 10, 41, 25), [item.box for item in kept])

    def test_full_box_connects_two_partial_tile_detections(self):
        right = candidate((336, 167, 602, 242)); right.confidence = 0.70
        whole = candidate((204, 127, 600, 232)); whole.confidence = 0.65
        left = candidate((206, 166, 462, 241)); left.confidence = 0.69
        kept = deduplicate([right, whole, left])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0].variants), 2)

    def test_duplicate_boxes_cannot_merge_known_different_vehicles(self):
        first = candidate((10, 10, 40, 25), vehicle_id=1)
        second = candidate((20, 10, 50, 25), vehicle_id=2)
        bridge = candidate((10, 10, 50, 25))
        kept = deduplicate([first, second, bridge])
        self.assertEqual(len(kept), 2)

    def test_vehicle_ownership_requires_more_than_plate_centre(self):
        roads = [SimpleNamespace(category="vehicle", track_id=1, box=(20, 0, 31, 30)),
                 SimpleNamespace(category="vehicle", track_id=2, box=(0, 0, 60, 40))]
        self.assertEqual(vehicle_for_plate((10, 10, 40, 25), roads), 2)
        self.assertEqual(vehicle_for_plate((10, 10, 40, 25), roads[:1]), -1)

    def test_detector_boxes_are_clipped_to_the_observed_tile(self):
        class Detector:
            def predict(self, image):
                return [SimpleNamespace(bounding_box=SimpleNamespace(x1=-5.5, y1=-1.2, x2=35.2, y2=21.2), confidence=0.8),
                        SimpleNamespace(bounding_box=SimpleNamespace(x1=1, y1=1, x2=10, y2=10), confidence=float("nan")),
                        SimpleNamespace(bounding_box=SimpleNamespace(x1=1, y1=1, x2=float("inf"), y2=10), confidence=0.9)]

        class OCR:
            def predict(self, image):
                return SimpleNamespace(text="", confidence=0.0)

        reader = PlateReader(Detector(), OCR())
        reader._regions = lambda frame, roads, step: [(10, 10, 40, 30)]
        plates = reader.process_frame(np.zeros((50, 70, 3), dtype=np.uint8), [], 0)
        self.assertEqual(len(plates), 1)
        self.assertEqual(plates[0].box, (10, 10, 40, 30))

    def test_expanded_ocr_crop_does_not_move_the_detected_plate(self):
        class Detector:
            def predict(self, image):
                return [SimpleNamespace(bounding_box=SimpleNamespace(x1=10, y1=5, x2=40, y2=20), confidence=0.9)]

        class OCR:
            def predict(self, image):
                return SimpleNamespace(text="AB12CD34" if image.shape[1] > 30 else "", confidence=0.9)

        reader = PlateReader(Detector(), OCR())
        reader._regions = lambda frame, roads, step: [(0, 0, 60, 30)]
        roads = [SimpleNamespace(category="vehicle", track_id=7, box=(10, 5, 40, 20))]
        plates = reader.process_frame(np.zeros((30, 60, 3), dtype=np.uint8), roads, 0)
        self.assertEqual(plates[0].box, (10, 5, 40, 20))
        self.assertEqual(plates[0].vehicle_id, 7)
        reading, crops = reader.tracker.results()
        crop_box = reading[0]["best_box"]
        self.assertEqual(crop_box, [8, 4, 42, 21])
        self.assertEqual(crops[1].shape[:2], (crop_box[3] - crop_box[1], crop_box[2] - crop_box[0]))

    def test_two_model_passes_on_one_frame_count_as_one_vote(self):
        class Detector:
            def predict(self, image):
                box = SimpleNamespace(x1=10, y1=5, x2=40, y2=20)
                return [SimpleNamespace(bounding_box=box, confidence=0.8)]

        class OCR:
            def predict(self, image):
                return SimpleNamespace(text="AB12CD34", confidence=[0.9] * 10)

        reader = PlateReader(Detector(), OCR())
        reader._regions = lambda frame, roads, step: [(0, 0, 60, 30)] * 2
        plates = reader.process_frame(np.zeros((30, 60, 3), dtype=np.uint8), [], 0)
        readings, _ = reader.tracker.results()
        self.assertEqual(len(plates), 1)
        self.assertEqual(readings[0]["frames_read"], 1)
        self.assertEqual(readings[0]["agreeing_frames"], 1)
        self.assertEqual(readings[0]["status"], "review")

    def test_indian_and_general_readers_still_cast_only_one_frame_vote(self):
        class Detector:
            def predict(self, image):
                return [SimpleNamespace(bounding_box=SimpleNamespace(x1=10, y1=5, x2=40, y2=20), confidence=0.9)]

        class OCR:
            def __init__(self, text):
                self.text = text

            def predict(self, image):
                return SimpleNamespace(text=self.text, confidence=0.9)

        reader = PlateReader(Detector(), OCR("KA01AB1234"), OCR("KA01AB1235"))
        reader._regions = lambda frame, roads, step: [(0, 0, 60, 30)]
        reader.process_frame(np.zeros((30, 60, 3), dtype=np.uint8), [], 0)
        reading = reader.tracker.results()[0][0]
        self.assertEqual(reading["text"], "KA01AB1235")
        self.assertEqual(reading["frames_read"], 1)
        self.assertEqual(reading["model_comparisons"], 1)
        self.assertEqual(reading["model_agreements"], 0)

    def test_identical_video_frames_do_not_create_artificial_consensus(self):
        tracker = PlateTracker()
        for frame in range(4):
            observation = candidate()
            observation.frame_hash = b"same image"
            tracker.update([observation], frame)
        reading = tracker.results()[0][0]
        self.assertEqual(reading["frames_seen"], 4)
        self.assertEqual(reading["frames_read"], 1)
        self.assertEqual(reading["status"], "review")

    def test_unchanged_plate_crop_does_not_vote_when_background_changes(self):
        class Detector:
            def predict(self, image):
                box = SimpleNamespace(x1=10, y1=5, x2=40, y2=20)
                return [SimpleNamespace(bounding_box=box, confidence=0.9)]

        class OCR:
            def predict(self, image):
                return SimpleNamespace(text="AB12CD34", confidence=0.9)

        reader = PlateReader(Detector(), OCR())
        reader._regions = lambda frame, roads, step: [(0, 0, 60, 30)]
        for number in range(4):
            frame = np.full((30, 60, 3), number, dtype=np.uint8)
            # Include the OCR expansion margin, so every attempted crop is identical.
            frame[4:21, 8:42] = 100
            reader.process_frame(frame, [], number)
        reading = reader.tracker.results()[0][0]
        self.assertEqual(reading["frames_seen"], 4)
        self.assertEqual(reading["frames_read"], 1)
        self.assertEqual(reading["status"], "review")


class TestPlateTracking(unittest.TestCase):
    def test_consensus_requires_separate_frames(self):
        tracker = PlateTracker()
        for frame, text in enumerate(["AB12CD34", "AB12CD34", "AB12CD34", "AB12CD38"]):
            tracker.update([candidate(text=text)], frame)
        reading = tracker.results()[0][0]
        self.assertEqual(reading["text"], "AB12CD34")
        self.assertEqual(reading["agreeing_frames"], 3)
        self.assertEqual(reading["frames_read"], 4)
        self.assertEqual(reading["status"], "consistent")

    def test_disagreement_remains_for_review(self):
        tracker = PlateTracker()
        for frame, text in enumerate(["AB12CD34", "AB12CD38", "AB12CD34"]):
            tracker.update([candidate(text=text)], frame)
        self.assertEqual(tracker.results()[0][0]["status"], "review")

    def test_persistent_disagreement_between_readers_prevents_consistent_status(self):
        tracker = PlateTracker(indian_mode=True)
        for frame in range(4):
            observation = candidate(text="KA01AB1234")
            observation.ocr_source = "indian"
            observation.secondary_text = "KA01AB1235"
            tracker.update([observation], frame)
        reading = tracker.results()[0][0]
        self.assertEqual(reading["agreeing_frames"], 4)
        self.assertEqual(reading["model_comparisons"], 4)
        self.assertEqual(reading["status"], "review")

    def test_nonconsecutive_repeated_frame_number_cannot_cast_another_vote(self):
        tracker = PlateTracker()
        for frame in [0, 1, 0, 1]:
            tracker.update([candidate()], frame)
        reading = tracker.results()[0][0]
        self.assertEqual(reading["frames_seen"], 2)
        self.assertEqual(reading["frames_read"], 2)
        self.assertEqual(reading["status"], "review")

    def test_global_association_avoids_greedy_plate_identity_loss(self):
        tracker = PlateTracker()
        tracker.update([candidate(text="AB12CD34"), candidate((70, 10, 100, 25), text="XY98ZZ76")], 0)
        # Track 2 has only one admissible observation. Assigning track 1's locally
        # best pair first would discard that identity and create a third track.
        scores = {(1, "AB12CD34"): 3.0, (1, "XY98ZZ76"): 2.0, (2, "AB12CD34"): 2.0}
        tracker._match_score = lambda track, item, step: scores.get((track.track_id, item.text))
        observed = tracker.update([candidate(), candidate(text="XY98ZZ76")], 1)
        self.assertEqual([item.track_id for item in observed], [2, 1])
        self.assertEqual(len(tracker.tracks), 2)

    def test_moving_plate_keeps_identity_when_another_plate_occupies_old_position(self):
        tracker = PlateTracker()
        tracker.update([candidate((10, 10, 40, 25))], 0)
        tracker.update([candidate((30, 10, 60, 25))], 1)
        moving = candidate((55, 10, 85, 25))
        other = candidate((30, 10, 60, 25), text="XY98ZZ76")
        tracker.update([moving, other], 2)
        self.assertEqual(moving.track_id, 1)
        self.assertNotEqual(other.track_id, 1)
        self.assertEqual(tracker.results()[0][0]["text"], "AB12CD34")

    def test_oversized_containing_box_cannot_inherit_small_plate_identity(self):
        tracker = PlateTracker()
        tracker.update([candidate((100, 100, 130, 115))], 0)
        large = candidate((-35, 32, 265, 183), text="XY98ZZ76")
        tracker.update([large], 1)
        self.assertEqual(large.track_id, 2)
        self.assertEqual([reading["text"] for reading in tracker.results()[0]], ["AB12CD34", "XY98ZZ76"])

    def test_incomplete_indian_reading_stays_for_review_even_if_repeated(self):
        tracker = PlateTracker(indian_mode=True)
        for frame in range(4):
            tracker.update([candidate(text="MH0224")], frame)
        reading = tracker.results()[0][0]
        self.assertEqual(reading["agreeing_frames"], 4)
        self.assertEqual(reading["status"], "review")

    def test_overlapping_different_vehicles_never_share_readings(self):
        tracker = PlateTracker()
        tracker.update([candidate(vehicle_id=1)], 0)
        tracker.update([candidate(vehicle_id=2, text="XY98ZZ76")], 1)
        readings, _ = tracker.results()
        self.assertEqual(len(readings), 2)
        self.assertEqual([r["text"] for r in readings], ["AB12CD34", "XY98ZZ76"])

    def test_two_plates_on_one_vehicle_remain_distinct(self):
        tracker = PlateTracker()
        first = [candidate((10, 10, 40, 25), vehicle_id=1),
                 candidate((80, 10, 110, 25), text="XY98ZZ76", vehicle_id=1)]
        tracker.update(first, 0)
        second = [candidate((82, 10, 112, 25), text="XY98ZZ76", vehicle_id=1),
                  candidate((12, 10, 42, 25), vehicle_id=1)]
        tracker.update(second, 1)
        readings, _ = tracker.results()
        self.assertEqual(len(readings), 2)
        self.assertEqual([r["frames_seen"] for r in readings], [2, 2])
        self.assertEqual([r["text"] for r in readings], ["AB12CD34", "XY98ZZ76"])

    def test_old_track_is_not_reused_after_long_gap(self):
        tracker = PlateTracker()
        tracker.update([candidate()], 0)
        for frame in range(1, 10):
            tracker.update([], frame)
        tracker.update([candidate()], 10)
        self.assertEqual(len(tracker.results()[0]), 2)

    def test_expired_tracks_do_not_expand_current_assignment_problem(self):
        from src.association import maximum_weight_assignment

        tracker = PlateTracker()
        tracker.update([candidate()], 0)
        for frame in range(1, 10):
            tracker.update([], frame)
        with patch("src.plate_reader.maximum_weight_assignment", wraps=maximum_weight_assignment) as assign:
            tracker.update([candidate()], 10)
        self.assertEqual(assign.call_args.args[:2], (0, 1))
        self.assertEqual(len(tracker.results()[0]), 2)

    def test_evidence_crop_matches_the_winning_reading(self):
        tracker = PlateTracker()
        tracker.update([candidate(text="AB12CD34", fill=10)], 0)
        tracker.update([candidate(text="XY98ZZ76", fill=20, crop_size=(30, 60))], 1)
        tracker.update([candidate(text="AB12CD34", fill=30)], 2)
        readings, crops = tracker.results()
        self.assertEqual(readings[0]["text"], "AB12CD34")
        self.assertEqual(readings[0]["best_frame"], 0)
        self.assertEqual(int(crops[1][0, 0, 0]), 10)

    def test_best_crop_for_a_reading_survives_temporary_change_of_leader(self):
        tracker = PlateTracker()
        observations = [candidate(fill=10, crop_size=(30, 60)), candidate(fill=11),
                        candidate(text="XY98ZZ76", fill=20), candidate(text="XY98ZZ76", fill=21),
                        candidate(text="XY98ZZ76", fill=22), candidate(fill=12), candidate(fill=13)]
        for frame, observation in enumerate(observations):
            tracker.update([observation], frame)
        readings, crops = tracker.results()
        self.assertEqual(readings[0]["text"], "AB12CD34")
        self.assertEqual(readings[0]["best_frame"], 0)
        self.assertEqual(int(crops[1][0, 0, 0]), 10)

    def test_report_saves_plate_csv_and_original_crop(self):
        tracker = PlateTracker()
        tracker.update([candidate()], 12)
        report = DetectionReport("clip.mp4")
        report.set_plate_results(*tracker.results())
        with tempfile.TemporaryDirectory() as directory:
            files = report.save(Path(directory))
            with files["plates_csv"].open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["text"], "AB12CD34")
            self.assertEqual(row["status"], "review")
            self.assertTrue((Path(directory) / row["evidence_crop"]).is_file())


if __name__ == "__main__":
    unittest.main()
