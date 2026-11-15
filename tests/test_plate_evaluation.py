"""Check scoring against hand-labelled positive and negative frames."""

import unittest

from evaluation.evaluate_plates import edit_distance, evaluate


class TestPlateEvaluation(unittest.TestCase):
    def test_final_and_running_text_use_separate_readings_and_character_errors(self):
        truths = [{"frame": "0", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB12"},
                  {"frame": "1", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB12"}]
        detections = [{"frame": str(frame), "category": "plate", "confidence": "0.9", "track_id": "1",
                       "plate_text": text, "x1": "0", "y1": "0", "x2": "20", "y2": "10"}
                      for frame, text in [(0, "AB17"), (1, "AB12")]]
        metrics = evaluate(truths, detections, [{"plate_id": "1", "text": "AB12"}])
        self.assertEqual(metrics["ocr_exact_accuracy_on_matched_readable"], 1.0)
        self.assertEqual(metrics["running_text_exact_accuracy_on_matched_readable"], 0.5)
        self.assertEqual(metrics["final_text_character_error_rate_on_matched_readable"], 0.0)
        self.assertEqual(metrics["running_text_character_error_rate_on_matched_readable"], 1 / 8)

    def test_missing_readings_count_as_deletions(self):
        truth = {"frame": "0", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB12"}
        detection = {**truth, "category": "plate", "confidence": "0.9", "track_id": "1"}
        metrics = evaluate([truth], [detection], [])
        self.assertEqual(metrics["final_text_coverage_on_matched_readable"], 0.0)
        self.assertEqual(metrics["final_text_character_error_rate_on_matched_readable"], 1.0)
        self.assertEqual(metrics["running_text_character_error_rate_on_matched_readable"], 1.0)
        self.assertEqual(edit_distance("AB123", "AB12"), 1)
        self.assertEqual(edit_distance("ABC", "ADC"), 1)

    def test_unsupported_prediction_text_is_not_silently_removed(self):
        truth = {"frame": "0", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB12"}
        with self.assertRaisesRegex(ValueError, "non-ASCII"):
            evaluate([truth], [], [{"plate_id": "1", "text": "AB\u096712"}])

    def test_invalid_labels_and_detections_are_rejected(self):
        good = {"frame": "0", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB12"}
        negative = {"frame": "0", "x1": "", "y1": "", "x2": "", "y2": "", "text": ""}
        for rows in ([good, negative], [negative, good], [negative, negative],
                     [{**good, "x1": "nan"}], [{**good, "text": "बा१२"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(rows, [], [])
        prediction = {"frame": "0", "category": "plate", "confidence": "nan", "track_id": "1",
                      "x1": "0", "y1": "0", "x2": "20", "y2": "10"}
        with self.assertRaisesRegex(ValueError, "confidence"):
            evaluate([good], [prediction], [])
        with self.assertRaisesRegex(ValueError, "duplicate plate ID"):
            evaluate([good], [], [{"plate_id": "1"}, {"plate_id": "1"}])

    def test_summary_rejects_unprocessed_frames_and_disabled_plate_detection(self):
        negative = {"frame": "4", "x1": "", "y1": "", "x2": "", "y2": "", "text": ""}
        summary = {"frames_processed": 3, "video_info": {"input_type": "video", "frame_step": 2,
                                                         "plate_recognition_enabled": True}}
        self.assertEqual(evaluate([negative], [], [], summary=summary)["labelled_frames"], 1)
        for frame in ("1", "6"):
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "not processed"):
                evaluate([{**negative, "frame": frame}], [], [], summary=summary)
        summary["video_info"]["plate_recognition_enabled"] = False
        with self.assertRaisesRegex(ValueError, "plate recognition enabled"):
            evaluate([negative], [], [], summary=summary)

    def test_detection_and_final_text_metrics_include_misses_and_negative_frames(self):
        truths = [
            {"frame": "0", "x1": "0", "y1": "0", "x2": "20", "y2": "10", "text": "AB 12"},
            {"frame": "0", "x1": "30", "y1": "0", "x2": "50", "y2": "10", "text": "CD34"},
            {"frame": "1", "x1": "", "y1": "", "x2": "", "y2": "", "text": ""},
        ]
        detections = [
            {"frame": "0", "category": "plate", "confidence": "0.9", "track_id": "4",
             "x1": "0", "y1": "0", "x2": "20", "y2": "10"},
            {"frame": "1", "category": "plate", "confidence": "0.8", "track_id": "5",
             "x1": "0", "y1": "0", "x2": "20", "y2": "10"},
            {"frame": "99", "category": "plate", "confidence": "0.8", "track_id": "6",
             "x1": "0", "y1": "0", "x2": "20", "y2": "10"},
        ]
        metrics = evaluate(truths, detections, [{"plate_id": "4", "text": "AB12"}])
        self.assertEqual((metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]),
                         (1, 1, 1))
        self.assertEqual(metrics["detection_precision"], 0.5)
        self.assertEqual(metrics["detection_recall"], 0.5)
        self.assertEqual(metrics["ocr_exact_accuracy_on_matched_readable"], 1.0)
        self.assertEqual(metrics["end_to_end_exact_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
