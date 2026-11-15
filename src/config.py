"""Validated, per-run inference settings shared by the CLI, app and reports."""

from dataclasses import dataclass, fields
import math

from src import settings


@dataclass(frozen=True)
class DetectionConfig:
    road_confidence: float = settings.ROAD_CONFIDENCE_THRESHOLD
    helmet_confidence: float = settings.HELMET_CONFIDENCE_THRESHOLD
    no_helmet_confidence: float = settings.NO_HELMET_CONFIDENCE_THRESHOLD
    road_image_size: int = settings.ROAD_MODEL_IMAGE_SIZE
    helmet_image_size: int = settings.HELMET_MODEL_IMAGE_SIZE
    nms_iou: float = settings.NMS_IOU_THRESHOLD
    max_detections: int = settings.MAX_DETECTIONS_PER_MODEL
    class_confidences: tuple = ()  # (model class name, threshold) pairs; immutable snapshot

    def __post_init__(self):
        for name in ("road_confidence", "helmet_confidence", "no_helmet_confidence", "nms_iou"):
            self._check_probability(name, getattr(self, name))
        for name in ("road_image_size", "helmet_image_size", "max_detections"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        pairs = self.class_confidences
        if isinstance(pairs, dict):
            pairs = pairs.items()
        thresholds = {}
        for label, value in pairs:
            if label not in settings.CLASS_TO_CATEGORY:
                raise ValueError(f"Unknown model class for confidence threshold: {label}")
            self._check_probability(f"confidence for {label}", value)
            thresholds[label] = float(value)
        object.__setattr__(self, "class_confidences", tuple(sorted(thresholds.items())))

    @staticmethod
    def _check_probability(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and greater than 0 and at most 1")

    def threshold_for(self, label):
        overrides = dict(self.class_confidences)
        if label in overrides:
            return overrides[label]
        if label == "helmet":
            return self.helmet_confidence
        if label == "no_helmet":
            return self.no_helmet_confidence
        return self.road_confidence

    def inference_floor(self, heads=False):
        labels = ("helmet", "no_helmet") if heads else tuple(
            name for name, category in settings.CLASS_TO_CATEGORY.items()
            if category not in ("helmet", "no_helmet"))
        return min(self.threshold_for(name) for name in labels)

    def validate_model_labels(self, labels):
        unknown = set(dict(self.class_confidences)) - set(labels)
        if unknown:
            raise ValueError(f"Confidence overrides refer to labels absent from the loaded models: {sorted(unknown)}")

    def to_dict(self):
        result = {field.name: getattr(self, field.name) for field in fields(self)}
        result["class_confidences"] = dict(self.class_confidences)
        return result
