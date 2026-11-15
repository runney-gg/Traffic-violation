"""Lightweight box tracker used when the optional native ByteTrack dependency cannot load."""

from dataclasses import dataclass
import math

from src.association import maximum_weight_assignment
from src.plate_reader import box_iou


def _group(category):
    if category in ("vehicle", "motorcycle"):
        return "vehicle"
    if category in ("helmet", "no_helmet", "helmet_uncertain"):
        return "head"
    if category in ("person", "rider"):
        return "person"
    return category


@dataclass
class _Track:
    track_id: int
    group: str
    box: tuple
    step: int
    velocity: tuple = (0.0, 0.0)


class BoxTracker:
    """Associate detections one-to-one using motion and box overlap.

    This keeps video analysis usable when the lap native extension is unavailable.
    It is not ByteTrack and its IDs can differ, especially through occlusions.
    """

    def __init__(self, max_gap=8):
        if isinstance(max_gap, bool) or not isinstance(max_gap, int) or max_gap < 1:
            raise ValueError("max_gap must be a positive integer.")
        self.max_gap = max_gap
        self.step = 0
        self.next_id = 1
        self.tracks = []

    def update(self, detections):
        self.step += 1
        self.tracks = [t for t in self.tracks if self.step - t.step <= self.max_gap]
        valid_detections = set()
        for di, detection in enumerate(detections):
            # A malformed detection must not create an immortal or corrupt ID.
            detection.track_id = -1
            box = detection.box
            if (len(box) == 4 and all(math.isfinite(v) for v in box)
                    and box[2] > box[0] and box[3] > box[1]):
                valid_detections.add(di)
        possible = []
        for ti, track in enumerate(self.tracks):
            gap = self.step - track.step
            dx, dy = track.velocity[0] * gap, track.velocity[1] * gap
            projected = (track.box[0] + dx, track.box[1] + dy,
                         track.box[2] + dx, track.box[3] + dy)
            for di, detection in enumerate(detections):
                if di not in valid_detections or _group(detection.category) != track.group:
                    continue
                box = detection.box
                old_area = (track.box[2] - track.box[0]) * (track.box[3] - track.box[1])
                new_area = (box[2] - box[0]) * (box[3] - box[1])
                # A large containing vehicle must not inherit the ID of a
                # tiny nearby motorcycle simply because their boxes overlap.
                if max(old_area, new_area) > 4 * min(old_area, new_area):
                    continue
                width = max(track.box[2] - track.box[0], box[2] - box[0], 1)
                height = max(track.box[3] - track.box[1], box[3] - box[1], 1)
                dist = (((projected[0] + projected[2] - box[0] - box[2]) / (2 * width)) ** 2 +
                        ((projected[1] + projected[3] - box[1] - box[3]) / (2 * height)) ** 2)
                # Use the predicted position. A box left behind at the old
                # location must not compete as strongly after a crossing.
                overlap = box_iou(projected, box)
                distance_limit = min(1.0, 0.5 + 0.1 * (gap - 1)) ** 2
                if overlap < 0.15 and dist > distance_limit:
                    continue
                score = (2 * overlap + max(0, 1 - dist)) * 0.95 ** (gap - 1)
                possible.append((ti, di, score))
        used_detections = set()
        for ti, di in maximum_weight_assignment(len(self.tracks), len(detections), possible):
            track, detection = self.tracks[ti], detections[di]
            gap = self.step - track.step
            dx = (detection.box[0] + detection.box[2] - track.box[0] - track.box[2]) / (2 * gap)
            dy = (detection.box[1] + detection.box[3] - track.box[1] - track.box[3]) / (2 * gap)
            track.box, track.step, track.velocity = detection.box, self.step, (dx, dy)
            detection.track_id = track.track_id
            used_detections.add(di)
        for di, detection in enumerate(detections):
            if di in valid_detections and di not in used_detections:
                detection.track_id = self.next_id
                self.tracks.append(_Track(self.next_id, _group(detection.category), detection.box, self.step))
                self.next_id += 1
        return detections
