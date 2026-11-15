"""
detection_visualizer.py - draws detections on a frame with OpenCV.

For every detection we draw:
  - a coloured rectangle (the bounding box)
  - a label such as "no_helmet 0.82" (class name + confidence score)
Heads without a helmet linked to a rider or motorcycle get a thicker box and
are labelled as candidates for review.

We also draw a small panel in the top-left corner with the counts.
"""

import cv2
import numpy as np

from src import settings

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    """Return a copy of the frame with all detections drawn on it."""
    annotated = frame.copy()

    # Draw big objects first and heads last, so head labels stay on top.
    for detection in sorted(detections, key=lambda d: d.category in ("helmet", "no_helmet", "helmet_uncertain", "plate")):
        colour = settings.CATEGORY_COLOURS.get(detection.category, (255, 255, 255))
        x1, y1, x2, y2 = detection.box

        thickness = 3 if detection.is_violation else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thickness)

        text = f"{detection.label} {detection.confidence:.2f}"
        if detection.category == "plate":
            reading = detection.plate_text or "unreadable"
            text = f"plate {reading} ({detection.plate_status})"
        if detection.track_id >= 0:
            text = f"#{detection.track_id} " + text
        if detection.is_violation:
            text = "CANDIDATE " + text
        draw_label(annotated, text, x1, y1, colour)

    return annotated


def draw_label(image: np.ndarray, text: str, x: int, y: int, colour: tuple) -> None:
    """Draw text on a filled rectangle just above the point (x, y)."""
    font_scale, thickness = 0.5, 1
    (text_width, text_height), baseline = cv2.getTextSize(text, FONT, font_scale, thickness)
    height, width = image.shape[:2]
    # Edge detections, especially plates with text, still need readable labels.
    x = max(0, min(x, width - text_width - 4))
    top = max(0, min(y - text_height - baseline - 4, height - text_height - baseline - 4))
    cv2.rectangle(image, (x, top), (x + text_width + 4, top + text_height + baseline + 4), colour, -1)
    cv2.putText(image, text, (x + 2, top + text_height + 2), FONT, font_scale,
                (0, 0, 0), thickness, cv2.LINE_AA)


def count_by_category(detections: list) -> dict:
    """Count detections per category, e.g. {"motorcycle": 3, "helmet": 2}."""
    counts = {}
    for detection in detections:
        counts[detection.category] = counts.get(detection.category, 0) + 1
    return counts


def draw_count_panel(image: np.ndarray, counts: dict, title: str = "In this frame") -> None:
    """Draw a semi-transparent box with one line per category count."""
    lines = [title] + [f"{name}: {counts.get(name, 0)}" for name in settings.SUMMARY_ORDER]
    line_height = 22
    panel_width, panel_height = 210, line_height * len(lines) + 10

    # Darken the area behind the text so it is readable on any background.
    region = image[0:panel_height, 0:panel_width]
    image[0:panel_height, 0:panel_width] = (region * 0.4).astype(np.uint8)

    for index, line in enumerate(lines):
        category = line.split(":")[0]
        colour = settings.CATEGORY_COLOURS.get(category, (255, 255, 255))
        cv2.putText(image, line, (10, 25 + index * line_height), FONT, 0.6,
                    colour, 1, cv2.LINE_AA)
