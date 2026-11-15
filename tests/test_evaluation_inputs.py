"""Checks that evaluation cannot silently turn incomplete labels into metrics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.evaluate_helmet_model import class_detection_counts, evaluate, read_ground_truth
from evaluation.extract_frames import extract_frames


class TestHelmetEvaluationInputs(unittest.TestCase):
    def test_class_metrics_do_not_let_wrong_class_steal_a_correct_match(self):
        box = (10, 10, 30, 30)
        predictions = [(1, 0.95, box), (0, 0.8, box), (0, 0.7, box)]
        self.assertEqual(class_detection_counts(predictions, [(0, box)], 2),
                         [(1, 1, 0), (0, 1, 0)])

    def test_empty_label_file_is_an_explicit_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            label = Path(directory) / "frame.txt"
            label.write_text("", encoding="utf-8")
            self.assertEqual(read_ground_truth(label, 100, 100, 2), [])
            label.unlink()
            with self.assertRaisesRegex(ValueError, "Missing label file"):
                read_ground_truth(label, 100, 100, 2)

    def test_invalid_yolo_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            label = Path(directory) / "frame.txt"
            for line in ("2 0.5 0.5 0.2 0.2", "1 0.5 0.5 0 0.2",
                         "1 nan 0.5 0.2 0.2", "1 0.05 0.5 0.2 0.2", "oops"):
                with self.subTest(line=line):
                    label.write_text(line, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Invalid label"):
                        read_ground_truth(label, 100, 100, 2)

    def test_evaluation_rejects_unlabelled_images_before_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            (dataset / "images").mkdir()
            (dataset / "images" / "frame.jpg").touch()
            with patch("evaluation.evaluate_helmet_model.YOLO") as model:
                with self.assertRaisesRegex(ValueError, "Missing label file"):
                    evaluate(dataset, Path("model.pt"), 0.5, 640)
                model.assert_not_called()

    def test_frame_extraction_requires_positive_count(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            extract_frames(Path("unused.mp4"), Path("unused"), 0)


if __name__ == "__main__":
    unittest.main()
