"""Track resolved head observations without letting competing labels create IDs."""

import math

import numpy as np

from src.tracking import BoxTracker


class HeadTracker:
    """Assign IDs after helmet/no-helmet conflicts have been resolved.

    The caller must serialize native updates with other Ultralytics tracking
    calls. Helmet classes and uncertainty share one identity stream, so a changing class
    cannot itself create another head track. Source boxes and scores remain
    detector observations; Kalman estimates are used only for association.
    """

    def __init__(self, native=False):
        self.native = native
        self.tracker = None if native else BoxTracker()

    def update(self, detections, frame):
        """Assign IDs in place and return the original list, including untracked heads."""
        if not self.native:
            return self.tracker.update(detections)

        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.basetrack import BaseTrack

        for detection in detections:
            detection.track_id = -1
        classes = {"helmet": 0, "no_helmet": 1, "helmet_uncertain": 2}
        rows = [(*d.box, d.confidence, classes[d.label]) for d in detections]
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), frame.shape[:2])

        # Older Ultralytics versions reset a process-global ID counter when
        # constructing a tracker. Preserve its high-water mark on both success
        # and failure so another live road/head tracker cannot reuse an ID.
        previous_id = BaseTrack._count
        try:
            if self.tracker is None:
                from ultralytics.trackers.byte_tracker import BYTETracker
                from ultralytics.utils import IterableSimpleNamespace, YAML
                from ultralytics.utils.checks import check_yaml

                args = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
                self.tracker = BYTETracker(args=args)
            tracks = self.tracker.update(boxes, frame)
        finally:
            BaseTrack._count = max(previous_id, BaseTrack._count)

        used_indices, used_ids = set(), set()
        for track in tracks:
            if len(track) != 8:
                continue
            track_id, index = track[4], track[-1]
            if (not math.isfinite(track_id) or not math.isfinite(index)
                    or track_id < 0 or track_id != int(track_id)
                    or index != int(index) or not 0 <= index < len(detections)):
                continue
            index, track_id = int(index), int(track_id)
            if index in used_indices or track_id in used_ids:
                continue
            detections[index].track_id = track_id
            used_indices.add(index)
            used_ids.add(track_id)
        return detections
