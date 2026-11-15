"""
helmet_detector.py - runs the two YOLO models on one frame.

How it works (two-stage detection):
  1. The ROAD model finds motorcycles, riders, people and other vehicles.
  2. The HELMET model finds heads and says "helmet" or "no_helmet".
  3. We then check which heads belong to a rider / motorcycle. A head with
     no helmet that sits on a motorcycle is counted as a helmet violation.

Each result is stored as a simple `Detection` object so the rest of the
program never has to deal with Ultralytics' internal result format.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from threading import Lock

import numpy as np
from ultralytics import YOLO

from src import settings
from src.config import DetectionConfig
from src.head_postprocessing import same_head, select_head_detections


# ByteTrack initializes each tracker by resetting a process-global counter.
# Serialize our tracking calls and restore its high-water mark after a reset so
# another live model cannot subsequently recycle IDs within its own tracks.
_TRACKING_LOCK = Lock()


@dataclass
class Detection:
    """One object found in one frame."""

    label: str            # class name from the model, e.g. "motorcycle", "no_helmet"
    category: str         # our summary group, e.g. "vehicle" for car/bus/truck
    confidence: float     # model score between 0 and 1
    box: tuple            # (x1, y1, x2, y2) pixel corners of the bounding box
    track_id: int = -1    # same number across frames for the same object (-1 = unknown)
    on_motorcycle: bool = False  # only used for helmet / no_helmet heads
    plate_text: str = ""
    plate_status: str = ""
    ocr_confidence: float = None
    plate_ocr_source: str = ""
    vehicle_track_id: int = -1
    rider_track_id: int = -1
    association_source: str = ""  # rider, motorcycle, or empty when unlinked

    @property
    def is_violation(self) -> bool:
        """A rider on a motorcycle without a helmet."""
        return self.label == "no_helmet" and self.on_motorcycle


class TrafficDetector:
    """Loads both YOLO models once and runs them on frames."""

    def __init__(self,
                 road_model_path=settings.ROAD_MODEL_PATH,
                 helmet_model_path=settings.HELMET_MODEL_PATH,
                 enable_plates=True, use_indian_ocr=False, config=None):
        self.config = config if config is not None else DetectionConfig()
        if not isinstance(self.config, DetectionConfig):
            raise TypeError("config must be a DetectionConfig")
        road_model_path, helmet_model_path = Path(road_model_path), Path(helmet_model_path)
        for path in (road_model_path, helmet_model_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {path}\n"
                    "See models/README.md for how to get the model files."
                )
        self.road_model = YOLO(str(road_model_path))
        self.helmet_model = YOLO(str(helmet_model_path))
        road_labels = {label for label in self.road_model.names.values()
                       if settings.CLASS_TO_CATEGORY.get(label) not in (None, "helmet", "no_helmet")}
        head_labels = set(self.helmet_model.names.values()) & {"helmet", "no_helmet"}
        if not road_labels:
            raise ValueError(
                f"Road model {road_model_path} has no supported road classes. "
                "Check the model paths and exact class names in models/README.md."
            )
        if head_labels != {"helmet", "no_helmet"}:
            raise ValueError(
                f"Helmet model {helmet_model_path} must contain the exact class names "
                "'helmet' and 'no_helmet'. Check the model paths and class mapping."
            )
        # Labels found only in the wrong stage are discarded by detect(), so
        # they cannot make an otherwise unused confidence override valid.
        self.config.validate_model_labels(road_labels | head_labels)
        self.model_paths = {"road": str(road_model_path.resolve()), "helmet": str(helmet_model_path.resolve())}
        self.plate_reader = None
        self.tracking_backend = None
        self.road_box_tracker = None
        self.helmet_box_tracker = None
        self.helmet_native_tracker = None
        if enable_plates:
            from src.plate_reader import PlateReader
            self.plate_reader = PlateReader.from_pretrained(use_indian_ocr=use_indian_ocr)

    def reset_tracking(self, use_tracking=True):
        """Forget all track IDs. Call this before starting a new video."""
        # Ultralytics keeps the tracker inside the model's "predictor".
        # Removing the predictor makes Ultralytics build a fresh one (with a
        # fresh tracker) the next time we call track().
        for model in (self.road_model, self.helmet_model):
            model.predictor = None
        self.tracking_backend = None
        self.road_box_tracker = self.helmet_box_tracker = None
        self.helmet_native_tracker = None
        if use_tracking:
            try:
                import lap  # noqa: F401 - Ultralytics' ByteTrack requires this native extension
            except (ImportError, OSError):
                from src.tracking import BoxTracker
                self.tracking_backend = "box_tracker"
                self.road_box_tracker, self.helmet_box_tracker = BoxTracker(), BoxTracker()
                logging.warning("ByteTrack's lap dependency could not load; using the box-tracker fallback.")
            else:
                self.tracking_backend = "bytetrack"
                from src.head_tracker import HeadTracker
                self.helmet_native_tracker = HeadTracker(native=True)
        if self.plate_reader is not None:
            self.plate_reader.reset()

    def detect(self, frame: np.ndarray, use_tracking: bool = False, frame_number: int = 0) -> list:
        """
        Find all objects in one BGR image (an OpenCV frame).

        use_tracking=True gives each object an ID that stays the same between
        video frames, so we can count each motorcycle only once.
        """
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or not frame.size or frame.dtype != np.uint8):
            raise ValueError("Expected a non-empty uint8 BGR image with three channels")
        if isinstance(frame_number, bool) or not isinstance(frame_number, int) or frame_number < 0:
            raise ValueError("frame_number must be a non-negative integer")
        if use_tracking and self.tracking_backend is None:
            self.reset_tracking()
        native_tracking = use_tracking and self.tracking_backend == "bytetrack"
        road_detections = self._run_model(
            self.road_model, frame, native_tracking,
            image_size=self.config.road_image_size,
            min_confidence=self.config.inference_floor(),
            nms_iou=self.config.nms_iou, max_detections=self.config.max_detections,
        )
        head_detections = self._run_model(
            self.helmet_model, frame, False,
            image_size=self.config.helmet_image_size,
            min_confidence=(min(self.config.inference_floor(heads=True), settings.TRACKING_LOW_CONFIDENCE)
                            if native_tracking else self.config.inference_floor(heads=True)),
            nms_iou=self.config.nms_iou, max_detections=self.config.max_detections,
        )

        # Apply each threshold independently even if settings are changed.
        road_detections = [d for d in road_detections
                           if d.category not in ("helmet", "no_helmet")
                           and d.confidence >= self.config.threshold_for(d.label)]
        raw_heads = [d for d in head_detections if d.category in ("helmet", "no_helmet")]
        eligible_heads = [d for d in raw_heads if d.confidence >= self.config.threshold_for(d.label)]
        # Apply class thresholds before cross-class suppression. Otherwise an
        # ineligible no-helmet box can erase an eligible helmet observation.
        head_detections = select_head_detections(eligible_heads, self.config.nms_iou,
                                               include_ambiguous=True)

        if native_tracking:
            # ByteTrack must see one observation per head, after class conflict
            # resolution. Otherwise duplicate classes create competing IDs and
            # class flicker can masquerade as two consistently classified heads.
            # Weak observations can recover a track, but cannot suppress an
            # eligible observation, start a class vote, or resolve a tied head.
            weak_heads = [d for d in raw_heads
                          if d.confidence < self.config.threshold_for(d.label)
                          and not any(same_head(d.box, head.box, self.config.nms_iou)
                                      for head in eligible_heads)]
            tracking_heads = head_detections + select_head_detections(weak_heads, self.config.nms_iou)
            with _TRACKING_LOCK:
                self.helmet_native_tracker.update(tracking_heads, frame)

        if use_tracking and self.tracking_backend == "box_tracker":
            self.road_box_tracker.update(road_detections)
            self.helmet_box_tracker.update(head_detections)

        link_heads_to_riders(head_detections, road_detections)
        plate_detections = []
        if self.plate_reader is not None:
            for plate in self.plate_reader.process_frame(frame, road_detections, frame_number):
                reading = self.plate_reader.tracker.tracks[plate.track_id - 1].reading()
                plate_detections.append(Detection(
                    label="number_plate", category="plate", confidence=plate.confidence,
                    box=plate.box, track_id=plate.track_id,
                    plate_text=reading["text"], plate_status=reading["status"],
                    ocr_confidence=reading["mean_ocr_confidence"],
                    plate_ocr_source=plate.ocr_source,
                    vehicle_track_id=plate.vehicle_id,
                ))
        return road_detections + head_detections + plate_detections

    def plate_results(self):
        return self.plate_reader.tracker.results() if self.plate_reader is not None else ([], {})

    @staticmethod
    def _run_model(model, frame, use_tracking, image_size, min_confidence,
                   nms_iou=settings.NMS_IOU_THRESHOLD, max_detections=settings.MAX_DETECTIONS_PER_MODEL,
                   agnostic_nms=False) -> list:
        """Run one YOLO model and convert its output into Detection objects."""
        kwargs = dict(imgsz=image_size, conf=min_confidence, iou=nms_iou,
                      max_det=max_detections, agnostic_nms=agnostic_nms, verbose=False)
        if use_tracking:
            # ByteTrack's second association stage needs weak detections even
            # when they are below the threshold for a reportable observation.
            kwargs["conf"] = min(min_confidence, settings.TRACKING_LOW_CONFIDENCE)
            # ByteTrack is the tracker that comes with Ultralytics.
            with _TRACKING_LOCK:
                from ultralytics.trackers.basetrack import BaseTrack
                previous_id = BaseTrack._count
                try:
                    results = model.track(frame, persist=True, tracker="bytetrack.yaml", **kwargs)
                finally:
                    BaseTrack._count = max(previous_id, BaseTrack._count)
        else:
            results = model.predict(frame, **kwargs)

        result = results[0]
        detections = []
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        track_ids = (result.boxes.id.cpu().numpy()
                     if result.boxes.id is not None else [-1] * len(boxes))

        for box, score, class_id, track_id in zip(boxes, scores, class_ids, track_ids):
            if not np.isfinite(score) or not min_confidence <= score <= 1 or not np.isfinite(box).all():
                continue
            if not np.isfinite(class_id) or class_id < 0 or float(class_id) != int(class_id):
                continue
            try:
                label = result.names[int(class_id)]
            except (KeyError, IndexError):
                continue
            if not np.isfinite(track_id) or float(track_id) != int(track_id) or track_id < 0:
                track_id = -1
            category = settings.CLASS_TO_CATEGORY.get(label)
            if category is None:
                continue  # a class we do not use (e.g. traffic sign, animal)
            if isinstance(frame, np.ndarray):
                height, width = frame.shape[:2]
                box = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
            corners = tuple(int(v) for v in box)
            if corners[2] <= corners[0] or corners[3] <= corners[1]:
                continue
            detections.append(Detection(
                label=label,
                category=category,
                confidence=float(score),
                box=corners,
                track_id=int(track_id),
            ))
        return detections


def link_heads_to_riders(head_detections: list, road_detections: list) -> None:
    """
    Mark each head as `on_motorcycle` if it belongs to a rider or motorcycle.

    Use the upper part of a rider box first. Motorcycle-only fallback accepts
    heads above the bike, never near its wheels. A detected pedestrian's head
    prevents that fallback; explicit rider evidence takes priority. These are
    geometric candidate associations, not proof of a person's riding status.
    """
    riders = [d for d in road_detections if d.label == "rider"]
    motorcycles = [d for d in road_detections if d.label == "motorcycle"]
    people = [d for d in road_detections if d.label == "person"]
    bicycles = [d for d in road_detections if d.label == "bicycle"]

    def head_in_upper_body(head, body):
        x1, y1, x2, y2 = body.box
        height, width = y2 - y1, x2 - x1
        if height <= 0 or width <= 0:
            return False
        hx = (head.box[0] + head.box[2]) / 2
        hy = (head.box[1] + head.box[3]) / 2
        return (x1 <= hx <= x2 and y1 - 0.15 * height <= hy <= y1 + 0.45 * height
                and 0 < head.box[3] - head.box[1] <= 0.5 * height)

    def head_above_bike(head, bike):
        x1, y1, x2, y2 = bike.box
        bike_height = y2 - y1
        hx, hy = (head.box[0] + head.box[2]) / 2, (head.box[1] + head.box[3]) / 2
        return (bike_height > 0 and x2 > x1 and x1 <= hx <= x2
                and y1 - bike_height <= hy <= y1 + 0.15 * bike_height
                and head.box[3] - head.box[1] <= 0.75 * bike_height)

    for head in head_detections:
        head.on_motorcycle = False
        head.vehicle_track_id = head.rider_track_id = -1
        head.association_source = ""
        if head.box[2] <= head.box[0] or head.box[3] <= head.box[1]:
            continue
        head_x = (head.box[0] + head.box[2]) / 2
        candidates = [rider for rider in riders if head_in_upper_body(head, rider)]
        if candidates:
            # The generic rider class can include cyclists. Visible bicycle
            # evidence alone cannot establish a motorcycle helmet candidate.
            if (any(head_above_bike(head, bicycle) for bicycle in bicycles)
                    and not any(head_above_bike(head, bike) for bike in motorcycles)):
                continue
            # A smaller containing rider box is more specific in crowded views.
            rider = min(candidates, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
            head.on_motorcycle = True
            head.rider_track_id = rider.track_id
            head.association_source = "rider"
            continue
        if any(head_in_upper_body(head, person) for person in people):
            continue
        possible_bikes = [bike for bike in motorcycles if head_above_bike(head, bike)]
        if possible_bikes:
            bike = min(possible_bikes, key=lambda d: abs(head_x - (d.box[0] + d.box[2]) / 2)
                       / max(1, d.box[2] - d.box[0]))
            head.on_motorcycle = True
            head.vehicle_track_id = bike.track_id
            head.association_source = "motorcycle"
