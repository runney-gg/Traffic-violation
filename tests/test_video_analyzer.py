"""Exercise media handling without loading the detection models."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import tempfile

import cv2
import numpy as np

from src.config import DetectionConfig
from src.video_analyzer import analyze_image, analyze_video, open_video_writer


class TestVideoAnalyzer(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((16, 24, 3), dtype=np.uint8)
        self.detector = MagicMock()
        self.detector.plate_reader = None
        self.detector.tracking_backend = "box_tracker"
        self.detector.detect.return_value = []
        self.detector.plate_results.return_value = ([], {})

    def test_unknown_frame_count_reads_until_eof(self):
        video = MagicMock()
        video.isOpened.return_value = True
        video.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: float("nan"),
                                              cv2.CAP_PROP_FRAME_COUNT: 0}[prop]
        video.read.side_effect = [(True, self.frame.copy()) for _ in range(5)] + [(False, None)]
        writer = MagicMock()
        progress = []
        with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
             patch("src.video_analyzer.open_video_writer", return_value=(writer, Path("out.webm"), "VP80")) as create:
            _, report = analyze_video("source.webm", self.detector, frame_step=2,
                                      progress_callback=progress.append)
        self.assertEqual(report.frames_processed, 3)
        self.assertEqual([call.kwargs["frame_number"] for call in self.detector.detect.call_args_list], [0, 2, 4])
        self.assertEqual(create.call_args.args[1:], (12.5, (24, 16)))
        self.assertEqual(writer.write.call_count, 3)
        self.assertEqual(progress[-1], 1.0)
        self.assertTrue(report.video_info["input_fps_estimated"])
        self.assertIsNone(report.video_info["reported_input_fps"])
        self.assertAlmostEqual(report.video_info["decoded_duration_seconds"], 5 / 25)
        self.assertAlmostEqual(report.video_info["output_duration_seconds"], 6 / 25)
        video.release.assert_called_once()
        writer.release.assert_called_once()

    def test_capture_is_released_when_writer_creation_fails(self):
        video = MagicMock()
        video.isOpened.return_value = True
        video.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: 25, cv2.CAP_PROP_FRAME_COUNT: 1}[prop]
        video.read.return_value = (True, self.frame)
        with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
             patch("src.video_analyzer.open_video_writer", side_effect=RuntimeError("writer failed")):
            with self.assertRaisesRegex(RuntimeError, "writer failed"):
                analyze_video("source.webm", self.detector)
        video.release.assert_called_once()

    def test_underreported_frame_count_does_not_truncate_video(self):
        video = MagicMock()
        video.isOpened.return_value = True
        video.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: 25,
                                              cv2.CAP_PROP_FRAME_COUNT: 2}[prop]
        video.read.side_effect = [(True, self.frame.copy()) for _ in range(5)] + [(False, None)]
        writer = MagicMock()
        with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
             patch("src.video_analyzer.open_video_writer", return_value=(writer, Path("out.webm"), "VP80")):
            _, report = analyze_video("source.webm", self.detector)
        self.assertEqual(report.frames_processed, 5)
        self.assertEqual(report.video_info["frames_decoded"], 5)
        self.assertEqual(writer.write.call_count, 5)

    def test_max_seconds_limits_actual_frames_even_if_metadata_is_short(self):
        video = MagicMock()
        video.isOpened.return_value = True
        video.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: 2,
                                              cv2.CAP_PROP_FRAME_COUNT: 1}[prop]
        video.read.side_effect = [(True, self.frame.copy()) for _ in range(5)]
        with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
             patch("src.video_analyzer.open_video_writer", return_value=(MagicMock(), Path("out.webm"), "VP80")):
            _, report = analyze_video("source.webm", self.detector, max_seconds=2)
        self.assertEqual(report.frames_processed, 4)
        self.assertEqual(report.video_info["frames_decoded"], 4)
        self.assertEqual(report.video_info["stop_reason"], "max_seconds")

    def test_real_configuration_and_model_paths_are_saved_as_metadata(self):
        config = DetectionConfig(class_confidences={"car": 0.6})
        self.detector.config = config
        self.detector.model_paths = {"road": Path("road.pt"), "helmet": "helmet.pt"}
        with patch("src.video_analyzer.cv2.imread", return_value=self.frame), \
             patch("src.video_analyzer.cv2.imwrite", return_value=True):
            with tempfile.TemporaryDirectory() as directory:
                _, report = analyze_image("source.jpg", self.detector, output_folder=directory)
        self.assertEqual(report.video_info["detection_config"], config.to_dict())
        self.assertEqual(report.video_info["model_paths"], {"road": "road.pt", "helmet": "helmet.pt"})
        self.assertEqual((report.video_info["width"], report.video_info["height"]), (24, 16))

    def test_failed_decode_and_changing_dimensions_release_media_resources(self):
        for second in (np.empty((0, 0, 3), dtype=np.uint8), np.zeros((24, 16, 3), dtype=np.uint8)):
            with self.subTest(shape=second.shape):
                video = MagicMock()
                video.isOpened.return_value = True
                video.get.side_effect = lambda prop: {cv2.CAP_PROP_FPS: 25, cv2.CAP_PROP_FRAME_COUNT: 2}[prop]
                video.read.side_effect = [(True, self.frame), (True, second)]
                writer = MagicMock()
                with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
                     patch("src.video_analyzer.open_video_writer", return_value=(writer, Path("out.webm"), "VP80")):
                    with self.assertRaises(ValueError):
                        analyze_video("source.webm", self.detector)
                video.release.assert_called_once()
                writer.release.assert_called_once()

    def test_empty_video_and_empty_image_fail_before_model_inference(self):
        video = MagicMock()
        video.isOpened.return_value = True
        video.get.return_value = 25
        video.read.return_value = (False, None)
        with patch("src.video_analyzer.cv2.VideoCapture", return_value=video), \
             patch("src.video_analyzer.open_video_writer") as writer:
            with self.assertRaisesRegex(ValueError, "no readable frames"):
                analyze_video("empty.webm", self.detector)
        video.release.assert_called_once()
        writer.assert_not_called()
        with patch("src.video_analyzer.cv2.imread", return_value=np.empty((0, 0, 3), dtype=np.uint8)):
            with self.assertRaisesRegex(ValueError, "could not open the image"):
                analyze_image("empty.jpg", self.detector)
        self.detector.detect.assert_not_called()

    def test_output_writer_preserves_dots_in_original_stem_and_releases_failed_codec(self):
        failed, successful = MagicMock(), MagicMock()
        failed.isOpened.return_value = False
        successful.isOpened.return_value = True
        with tempfile.TemporaryDirectory() as directory, \
             patch("src.video_analyzer.cv2.VideoWriter", side_effect=[failed, successful]) as create:
            writer, output, codec = open_video_writer(Path(directory) / "camera.2026_annotated", 25, (24, 16))
        self.assertIs(writer, successful)
        self.assertEqual(output.name, "camera.2026_annotated.mp4")
        self.assertEqual(Path(create.call_args_list[0].args[0]).name, "camera.2026_annotated.webm")
        self.assertEqual(codec, "mp4v")
        failed.release.assert_called_once()

    def test_image_save_failure_is_reported(self):
        with patch("src.video_analyzer.cv2.imread", return_value=self.frame), \
             patch("src.video_analyzer.cv2.imwrite", return_value=False):
            with self.assertRaisesRegex(OSError, "Could not save annotated image"):
                analyze_image("source.jpg", self.detector)

    def test_rejects_invalid_options(self):
        for options in ({"frame_step": 1.5}, {"frame_step": 0}, {"max_seconds": float("nan")},
                        {"max_seconds": True}, {"max_seconds": "10"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                analyze_video("source.webm", self.detector, **options)


if __name__ == "__main__":
    unittest.main()
