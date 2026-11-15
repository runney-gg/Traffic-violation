"""UI regressions use synthetic detections, real image/report IO and Streamlit AppTest.

These checks do not load model weights or establish recognition accuracy.
"""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import DetectionConfig
from src.helmet_detector import Detection


class Upload(BytesIO):
    name = "traffic.sample.png"
    file_id = "first-upload"


class FakeDetector:
    plate_reader = None
    tracking_backend = None
    model_paths = {}

    def __init__(self, **options):
        self.config = options["config"]

    def reset_tracking(self, **options):
        pass

    def detect(self, frame, **options):
        return [Detection("motorcycle", "motorcycle", 0.8, (5, 5, 25, 25))]

    def plate_results(self):
        return [], {}


class TestApp(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch("src.settings.INPUT_FOLDER", directory / "input"))
        self.stack.enter_context(patch("src.settings.OUTPUT_FOLDER", directory / "output"))
        self.stack.enter_context(patch("src.settings.RESULTS_FOLDER", directory / "results"))
        self.stack.enter_context(patch("src.helmet_detector.TrafficDetector", FakeDetector))
        _, data = cv2.imencode(".png", np.zeros((80, 120, 3), np.uint8))
        self.upload = Upload(data.tobytes())
        self.stack.enter_context(patch("streamlit.file_uploader", side_effect=lambda *a, **k: self.upload))
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        self.app.run()
        self.app.radio[0].set_value("Image")
        self.app.checkbox[0].uncheck()
        self.app.run()

    def test_result_snapshot_downloads_and_replaced_upload(self):
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        result = self.app.session_state["analysis_result"]
        self.assertEqual(result[2]["source"], "traffic.sample.png")
        self.assertEqual(result[4]["detection_config"], DetectionConfig().to_dict())
        self.assertEqual(len(self.app.get("download_button")), 3)
        self.assertTrue(result[1].is_file())
        self.assertTrue(all(path.is_file() for path in result[3].values()))
        self.app.slider[0].set_value(0.60).run()
        self.assertIn("Settings changed", self.app.warning[0].value)
        self.assertEqual(self.app.session_state["analysis_result"][4], result[4])
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)
        self.assertEqual(self.app.session_state["analysis_result"][4]["detection_config"]["road_confidence"], 0.60)
        self.assertNotEqual(self.app.session_state["analysis_result"][1], result[1])
        self.upload.file_id = "second-upload"
        self.app.run()
        self.assertEqual(len(self.app.get("download_button")), 0)
        self.assertEqual(len(self.app.metric), 0)

    def test_model_load_failure_is_actionable_and_clears_previous_result(self):
        self.app.button[0].click().run()
        self.app.slider[0].set_value(0.60).run()
        with patch("src.helmet_detector.TrafficDetector", side_effect=FileNotFoundError("missing weights")):
            self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("missing weights", self.app.error[0].value)
        self.assertTrue(any("models/" in item.value for item in self.app.info))
        self.assertEqual(len(self.app.get("download_button")), 0)

    def test_original_plate_evidence_and_archive_are_available(self):
        class PlateDetector(FakeDetector):
            plate_reader = SimpleNamespace(indian_ocr=None)

            def plate_results(self):
                return ([{"plate_id": 1, "text": "AB1234", "status": "review", "frames_seen": 1,
                          "frames_read": 1, "agreeing_frames": 1, "agreement": 1.0,
                          "mean_ocr_confidence": 0.8, "alternatives": "", "ocr_sources": "general (1)",
                          "best_frame": 0, "best_box": [1, 1, 21, 11]}],
                        {1: np.full((10, 20, 3), 120, np.uint8)})

        self.app.checkbox[0].check().run()
        downloads = {}
        original_download = st.download_button

        def capture_download(label, data, **options):
            downloads[label] = data
            return original_download(label, data, **options)

        with patch("src.helmet_detector.TrafficDetector", PlateDetector), \
                patch("streamlit.download_button", side_effect=capture_download):
            self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("download_button")), 5)
        self.assertIn("Plate track", [widget.label for widget in self.app.selectbox])
        summary = self.app.session_state["analysis_result"][2]
        files = self.app.session_state["analysis_result"][3]
        crop = files["summary_json"].parent / summary["plate_readings"][0]["evidence_crop"]
        self.assertTrue(crop.is_file())
        self.assertEqual(cv2.imread(str(crop)).shape, (10, 20, 3))
        with ZipFile(BytesIO(downloads["Download original plate crops (ZIP)"])) as archive:
            relative = summary["plate_readings"][0]["evidence_crop"]
            self.assertEqual(archive.namelist(), [relative])
            self.assertEqual(archive.read(relative), crop.read_bytes())
        self.assertEqual(downloads["Download processed image"],
                         self.app.session_state["analysis_result"][1].read_bytes())

    def test_corrupt_image_does_not_crash_preview_or_inference(self):
        self.upload = Upload(b"not an image")
        self.upload.file_id = "corrupt-upload"
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn("Could not preview", self.app.warning[0].value)
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("could not open the image", self.app.error[0].value)


if __name__ == "__main__":
    unittest.main()
