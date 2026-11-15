"""
All the settings for the project in one place.

If you want to change a model file, a confidence threshold or a colour,
change it here instead of searching through the other files.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_FOLDER = PROJECT_ROOT / "models"
INPUT_FOLDER = PROJECT_ROOT / "input"
OUTPUT_FOLDER = PROJECT_ROOT / "output"      # annotated videos and images
RESULTS_FOLDER = PROJECT_ROOT / "results"    # JSON / CSV reports

# ---------------------------------------------------------------------------
# Models (both are YOLO11 models loaded with the Ultralytics library)
# See models/README.md for where they come from and what they were trained on.
# ---------------------------------------------------------------------------
ROAD_MODEL_PATH = MODELS_FOLDER / "road_objects_yolo11s.pt"
HELMET_MODEL_PATH = MODELS_FOLDER / "helmet_yolo11.pt"

# Plate models are downloaded into these project-local directories on first use.
PLATE_DETECTOR_MODEL = "yolo-v9-s-608-license-plate-end2end"
PLATE_OCR_MODEL = "cct-s-v2-global-model"
PLATE_DETECTOR_FOLDER = MODELS_FOLDER / "plate_detector"
PLATE_OCR_FOLDER = MODELS_FOLDER / "plate_ocr"
INDIAN_OCR_FOLDER = MODELS_FOLDER / "indian_ocr"
INDIAN_OCR_REPOSITORY = "subash1652007/indian-plate-ocr"
INDIAN_OCR_REVISION = "82232c6220919c8c60d148ad74eb13dbea37e260"
PLATE_DETECTOR_CONFIDENCE = 0.25
PLATE_MAX_VEHICLE_CROPS = 6
PLATE_MAX_OCR_BOXES = 4  # alternate detector boxes / small margins per plate
PLATE_MAX_TRACK_GAP = 8  # processed frames, not seconds
PLATE_MIN_OCR_CONFIDENCE = 0.45
PLATE_MIN_AGREEING_FRAMES = 3
PLATE_MIN_AGREEMENT = 0.67
PLATE_CONSISTENT_OCR_CONFIDENCE = 0.70

# Image size (in pixels) that each model resizes the frame to before detecting.
# Bigger = finds smaller objects, but slower.
ROAD_MODEL_IMAGE_SIZE = 960      # the road model was trained at 960 px
HELMET_MODEL_IMAGE_SIZE = 1920   # preserve more head detail in high-resolution traffic footage

# ---------------------------------------------------------------------------
# Confidence thresholds (0.0 - 1.0). A detection below this score is ignored.
# ---------------------------------------------------------------------------
ROAD_CONFIDENCE_THRESHOLD = 0.35
HELMET_CONFIDENCE_THRESHOLD = 0.45
NO_HELMET_CONFIDENCE_THRESHOLD = 0.50   # stricter: a wrong "no helmet" is worse
NMS_IOU_THRESHOLD = 0.50
MAX_DETECTIONS_PER_MODEL = 1000  # avoid the library's 300-box cap in crowded traffic
TRACKING_LOW_CONFIDENCE = 0.10   # weak observations may maintain, but not report, tracks
HELMET_MIN_AGREEMENT = 0.67     # temporal class agreement, not a calibrated probability

# ---------------------------------------------------------------------------
# Counting unique objects in a video
# ---------------------------------------------------------------------------
# The tracker sometimes creates a new ID for a short moment (for example when
# two bikes overlap). We only count a track ID as a real object if it was seen
# in at least this many processed frames.
MIN_FRAMES_TO_COUNT_TRACK = 3

# ---------------------------------------------------------------------------
# Which road-model classes we keep, and how we group them in the summary.
# The road model knows 15 classes; we only care about the ones below.
# ---------------------------------------------------------------------------
CLASS_TO_CATEGORY = {
    "motorcycle": "motorcycle",
    "rider": "rider",
    "person": "person",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "autorickshaw": "vehicle",
    "bicycle": "vehicle",
    "vehicle": "vehicle",
    "vehicle fallback": "vehicle",  # exact name used by the supplied IDD model
    "caravan": "vehicle",
    "trailer": "vehicle",
    "train": "vehicle",
    "helmet": "helmet",
    "no_helmet": "no_helmet",
}

# Colours are in OpenCV's BGR order (Blue, Green, Red).
CATEGORY_COLOURS = {
    "motorcycle": (255, 140, 0),    # blue-ish orange
    "rider": (255, 255, 0),         # cyan
    "person": (200, 200, 200),      # light grey
    "vehicle": (180, 105, 255),     # pink
    "helmet": (0, 200, 0),          # green
    "no_helmet": (0, 0, 255),       # red
    "helmet_uncertain": (0, 215, 255),  # yellow: tied conflicting class evidence
    "plate": (0, 215, 255),         # yellow
}

# Order in which categories are shown in summaries.
SUMMARY_ORDER = ["motorcycle", "rider", "person", "vehicle", "helmet", "no_helmet", "helmet_uncertain", "plate"]
