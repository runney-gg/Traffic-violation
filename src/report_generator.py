"""
report_generator.py - collects statistics while a video is processed and
saves them as a JSON summary and a CSV list of every detection.

Two kinds of counts are kept, because they answer different questions:

  * detections        - how many boxes were drawn in total over all frames.
                        One motorcycle visible in 100 frames counts 100 times.
  * unique objects    - how many different objects were seen, using the
                        tracker's ID. That motorcycle counts once.
                        A track ID only counts if it appears in at least
                        settings.MIN_FRAMES_TO_COUNT_TRACK frames, to ignore
                        IDs that the tracker created only for a moment.
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2

from src import settings


class DetectionReport:
    """Collects results frame by frame."""

    def __init__(self, source_name: str):
        self.source_name = source_name
        self.frames_processed = 0
        self.detection_counts = defaultdict(int)       # category -> number of boxes
        self.track_frame_counts = defaultdict(lambda: defaultdict(set))  # category -> {track ID: frame numbers}
        self.violation_track_frame_counts = defaultdict(set)             # {track ID: frame numbers as violation}
        self.violation_detections = 0                  # no-helmet-rider boxes (all frames)
        self.untracked_violation_detections = 0
        self.vehicle_track_frames = defaultdict(set)
        self.vehicle_detections = 0
        self.untracked_vehicle_detections = 0
        self.confidences = defaultdict(list)           # category -> list of scores
        self.untracked_detections = defaultdict(int)   # category -> boxes without a track ID
        self.rows_for_csv = []                         # one row per detection
        self.detection_time_seconds = 0.0              # time spent inside the models
        self.start_time = time.perf_counter()
        self.end_time = self.start_time                # updated after every frame
        self.video_info = {}                           # filled in by video_analyzer
        self.plate_readings = []
        self.plate_crops = {}
        self.head_track_observations = defaultdict(dict)  # track -> frame -> strongest head observation

    def set_plate_results(self, readings, crops):
        self.plate_readings, self.plate_crops = readings, crops

    def add_frame(self, frame_number: int, detections: list, detection_seconds: float) -> None:
        """Record the detections of one frame."""
        self.frames_processed += 1
        self.detection_time_seconds += detection_seconds
        self.end_time = time.perf_counter()

        for d in detections:
            if d.category in ("helmet", "no_helmet", "helmet_uncertain") and d.track_id >= 0:
                observations = self.head_track_observations[d.track_id]
                previous = observations.get(frame_number)
                category = "ambiguous" if d.category == "helmet_uncertain" else d.category
                if previous is None or d.confidence > previous[1]:
                    observations[frame_number] = (category, d.confidence, d.on_motorcycle)
                elif d.confidence == previous[1] and category != previous[0]:
                    observations[frame_number] = ("ambiguous", d.confidence, False)
                elif d.confidence == previous[1]:
                    observations[frame_number] = (category, d.confidence, previous[2] and d.on_motorcycle)
            if d.category in ("motorcycle", "vehicle"):
                self.vehicle_detections += 1
                if d.track_id >= 0:
                    self.vehicle_track_frames[d.track_id].add(frame_number)
                else:
                    self.untracked_vehicle_detections += 1
            self.detection_counts[d.category] += 1
            self.confidences[d.category].append(d.confidence)
            if d.track_id >= 0:
                self.track_frame_counts[d.category][d.track_id].add(frame_number)
            else:
                self.untracked_detections[d.category] += 1
            if d.is_violation:
                self.violation_detections += 1
                if d.track_id >= 0:
                    self.violation_track_frame_counts[d.track_id].add(frame_number)
                else:
                    self.untracked_violation_detections += 1

            x1, y1, x2, y2 = d.box
            self.rows_for_csv.append({
                "frame": frame_number,
                "label": d.label,
                "category": d.category,
                "confidence": round(d.confidence, 4),
                "track_id": d.track_id,
                "on_motorcycle": d.on_motorcycle,
                "is_violation": d.is_violation,
                "plate_text": d.plate_text,
                "plate_status": d.plate_status,
                "ocr_confidence": d.ocr_confidence,
                "plate_ocr_source": d.plate_ocr_source,
                "vehicle_track_id": d.vehicle_track_id if d.vehicle_track_id >= 0 else "",
                "rider_track_id": d.rider_track_id if d.rider_track_id >= 0 else "",
                "association_source": d.association_source,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

    def finish(self) -> None:
        """Stop the overall processing timer after output has been written."""
        self.end_time = time.perf_counter()

    @staticmethod
    def count_stable_tracks(frames_per_track: dict) -> int:
        """Number of track IDs meeting the minimum distinct-frame requirement."""
        return sum(1 for frames in frames_per_track.values()
                   if (len(frames) if isinstance(frames, set) else frames) >= settings.MIN_FRAMES_TO_COUNT_TRACK)

    def summary(self) -> dict:
        """Build a dictionary with all the numbers we want to show."""
        total_seconds = self.end_time - self.start_time
        head_assessments = self.head_assessments()
        consistent_ids = {
            category: {row["head_track_id"] for row in head_assessments if row["status"] == f"consistent_{category}"}
            for category in ("helmet", "no_helmet")
        }
        consistent_violations = sum(row["candidate_violation"] for row in head_assessments)
        stable_head_ids = {row["head_track_id"] for row in head_assessments
                           if row["frames_seen"] >= settings.MIN_FRAMES_TO_COUNT_TRACK}
        stable_candidate_tracks = len(stable_head_ids.intersection(self.violation_track_frame_counts))
        categories = {}
        for name in settings.SUMMARY_ORDER:
            scores = self.confidences.get(name, [])
            tracks = self.track_frame_counts.get(name, {})
            # Head stability refers to the lifetime of the head ID, including
            # both classes. A long track with class flicker is conflicting
            # evidence, rather than two short-lived head tracks.
            stable_tracks = (len(stable_head_ids.intersection(tracks)) if name in consistent_ids
                             else self.count_stable_tracks(tracks))
            unique_objects = len(consistent_ids[name]) if name in consistent_ids else stable_tracks
            categories[name] = {
                "detections": self.detection_counts.get(name, 0),
                "unique_objects": unique_objects,
                "short_lived_tracks": len(tracks) - stable_tracks,
                "inconsistent_tracks": stable_tracks - unique_objects,
                "untracked_detections": self.untracked_detections.get(name, 0),
                "average_confidence": round(sum(scores) / len(scores), 3) if scores else None,
                "min_confidence": round(min(scores), 3) if scores else None,
                "max_confidence": round(max(scores), 3) if scores else None,
            }

        return {
            "source": self.source_name,
            "frames_processed": self.frames_processed,
            "video_info": self.video_info,
            "min_frames_to_count_track": settings.MIN_FRAMES_TO_COUNT_TRACK,
            "categories": categories,
            "vehicles_total": {
                "detections": self.vehicle_detections,
                "unique_tracked_objects": self.count_stable_tracks(
                    {track_id: len(frames) for track_id, frames in self.vehicle_track_frames.items()}),
                "untracked_detections": self.untracked_vehicle_detections,
                "short_lived_tracks": len(self.vehicle_track_frames) - self.count_stable_tracks(self.vehicle_track_frames),
            },
            "helmet_violations": {
                "unique_riders_without_helmet": consistent_violations,
                "no_helmet_rider_detections": self.violation_detections,
                "short_lived_tracks": len(self.violation_track_frame_counts) - stable_candidate_tracks,
                "untracked_detections": self.untracked_violation_detections,
                "inconsistent_tracks": stable_candidate_tracks - consistent_violations,
                "min_agreement": settings.HELMET_MIN_AGREEMENT,
                "policy": "At least the minimum distinct frames and agreement share of all head observations must be linked no-helmet observations; all results require review.",
            },
            "head_assessments": head_assessments,
            "plate_readings": self.plate_readings,
            "speed": {
                # FPS inside detector.detect, including association and optional OCR.
                "detection_fps": round(self.frames_processed / self.detection_time_seconds, 2)
                if self.detection_time_seconds > 0 else None,
                # FPS of everything: reading, detecting, drawing and saving.
                "overall_fps": round(self.frames_processed / total_seconds, 2)
                if total_seconds > 0 else None,
                "total_seconds": round(total_seconds, 1),
            },
        }

    def head_assessments(self):
        """Resolve class flicker once per head track, retaining disagreement for review.

        An observation can vote once per frame, even if duplicate or contradictory
        detections have the same ID. This summarizes temporal consistency only.
        """
        rows = []
        for track_id, observations in sorted(self.head_track_observations.items()):
            total = len(observations)
            helmet_frames = sum(value[0] == "helmet" for value in observations.values())
            no_helmet_frames = sum(value[0] == "no_helmet" for value in observations.values())
            linked_no_helmet = sum(value[0] == "no_helmet" and value[2] for value in observations.values())
            leader = "no_helmet" if no_helmet_frames > helmet_frames else "helmet"
            agreeing = max(helmet_frames, no_helmet_frames)
            consistent = (agreeing >= settings.MIN_FRAMES_TO_COUNT_TRACK
                          and agreeing / total >= settings.HELMET_MIN_AGREEMENT)
            candidate = (consistent and leader == "no_helmet"
                         and linked_no_helmet >= settings.MIN_FRAMES_TO_COUNT_TRACK
                         and linked_no_helmet / total >= settings.HELMET_MIN_AGREEMENT)
            rows.append({"head_track_id": track_id, "frames_seen": total,
                         "helmet_frames": helmet_frames, "no_helmet_frames": no_helmet_frames,
                         "ambiguous_frames": total - helmet_frames - no_helmet_frames,
                         "linked_no_helmet_frames": linked_no_helmet,
                         "agreement": round(agreeing / total, 4),
                         "status": f"consistent_{leader}" if consistent else "review",
                         "candidate_violation": candidate,
                         "first_frame": min(observations), "last_frame": max(observations)})
        return rows

    def save(self, results_folder: Path = settings.RESULTS_FOLDER) -> dict:
        """Save summary JSON and detections CSV. Returns the file paths."""
        results_folder.mkdir(parents=True, exist_ok=True)
        base_name = Path(self.source_name).stem

        summary_path = results_folder / f"{base_name}_summary.json"
        plate_folder = results_folder / f"{base_name}_plates"
        for reading in self.plate_readings:
            crop = self.plate_crops.get(reading["plate_id"])
            if crop is not None:
                plate_folder.mkdir(parents=True, exist_ok=True)
                filename = f"plate_{reading['plate_id']}_frame_{reading['best_frame']}.png"
                if not cv2.imwrite(str(plate_folder / filename), crop):
                    raise OSError(f"Could not save plate crop: {plate_folder / filename}")
                reading["evidence_crop"] = f"{plate_folder.name}/{filename}"
        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(self.summary(), file, indent=2)

        csv_path = results_folder / f"{base_name}_detections.csv"
        columns = ["frame", "label", "category", "confidence", "track_id",
                   "on_motorcycle", "is_violation", "plate_text", "plate_status",
                   "ocr_confidence", "plate_ocr_source", "vehicle_track_id", "rider_track_id",
                   "association_source", "x1", "y1", "x2", "y2"]
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows_for_csv)

        plates_path = results_folder / f"{base_name}_plates.csv"
        plate_columns = ["plate_id", "vehicle_track_id", "text", "format_hint", "status", "frames_seen", "frames_read",
                         "agreeing_frames", "agreement", "mean_ocr_confidence", "first_frame", "last_frame",
                         "alternatives", "ocr_sources", "model_agreements", "model_comparisons",
                         "best_frame", "best_box", "evidence_crop"]
        with open(plates_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=plate_columns)
            writer.writeheader()
            writer.writerows(self.plate_readings)

        heads_path = results_folder / f"{base_name}_heads.csv"
        head_columns = ["head_track_id", "frames_seen", "helmet_frames", "no_helmet_frames", "ambiguous_frames",
                        "linked_no_helmet_frames", "agreement", "status", "candidate_violation",
                        "first_frame", "last_frame"]
        with open(heads_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=head_columns)
            writer.writeheader()
            writer.writerows(self.head_assessments())
        return {"summary_json": summary_path, "detections_csv": csv_path,
                "plates_csv": plates_path, "heads_csv": heads_path}


def format_summary_as_text(summary: dict) -> str:
    """Turn the summary dictionary into a readable table for the terminal."""
    is_video = summary.get("video_info", {}).get("input_type") == "video"
    lines = [
        f"Source: {summary['source']}",
        f"Frames processed: {summary['frames_processed']}",
        "",
        f"{'Category':<12}{'Detections':>12}{'Unique':>9}{'Avg conf':>10}",
        "-" * 43,
    ]
    for name, values in summary["categories"].items():
        average = values["average_confidence"]
        unique = values["unique_objects"] if is_video else "-"
        lines.append(f"{name:<12}{values['detections']:>12}{unique:>9}"
                     f"{(f'{average:.2f}' if average is not None else '-'):>10}")
    violations = summary["helmet_violations"]
    speed = summary["speed"]
    lines += [
        "",
        f"Vehicles (tracked estimate): {summary['vehicles_total']['unique_tracked_objects']}" if is_video
        else f"Vehicles in image: {summary['vehicles_total']['detections']}",
        *([f"No-helmet candidate head tracks: {violations['unique_riders_without_helmet']}",
           f"Candidate tracks below the stability threshold: {violations['short_lived_tracks']}",
           f"Candidate tracks with insufficient class/link agreement: {violations['inconsistent_tracks']}",
           f"Candidate detections without a track ID: {violations['untracked_detections']}"] if is_video else []),
        f"No-helmet candidate detections: {violations['no_helmet_rider_detections']}",
        f"Detection speed: {speed['detection_fps']} FPS | overall: {speed['overall_fps']} FPS"
        f" | total time: {speed['total_seconds']} s",
    ]
    if summary.get("video_info", {}).get("plate_recognition_enabled"):
        lines += ["", "Plate readings (all require human review):"]
        for plate in summary.get("plate_readings", []):
            lines.append(f"  #{plate['plate_id']} {plate['text'] or 'unreadable'} "
                         f"[{plate['status']}; {plate['agreeing_frames']}/{plate['frames_read']} "
                         f"read frames agree; evidence frame {plate['best_frame']}]")
        if not summary.get("plate_readings"):
            lines.append("  None detected.")
    if is_video and summary["video_info"].get("tracking_backend") == "box_tracker":
        lines.append("Tracking: box-tracker fallback (ByteTrack dependency unavailable)")
    if is_video:
        lines.append(f"Unique counts exclude tracks seen in fewer than {summary['min_frames_to_count_track']} processed frames and detections without track IDs.")
    return "\n".join(lines)
