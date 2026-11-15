"""User-facing CLI failures must exit cleanly before producing result files."""

from contextlib import redirect_stderr
from io import StringIO
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from run_detection import main


class TestCLI(unittest.TestCase):
    def test_model_loading_error_has_actionable_message_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.jpg"
            source.write_bytes(b"invalid image")
            stderr = StringIO()
            with patch("sys.argv", ["run_detection.py", str(source), "--no-plates"]), \
                    patch("run_detection.TrafficDetector", side_effect=FileNotFoundError("missing weights")), \
                    redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Detection failed: missing weights", stderr.getvalue())
        self.assertIn("models/README.md", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
