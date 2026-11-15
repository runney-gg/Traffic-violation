"""Evaluate saved plate detections against independently labelled video frames.

Truth CSV: frame,x1,y1,x2,y2,text. Include a row with just the frame number
for each labelled frame containing no plates. A blank text means the plate is
visibly unreadable; it is included in detection metrics but not OCR metrics.
Only label frames that were actually processed by the detector.
Metrics count plate instances per labelled frame. Final-track OCR can use
later frames; running OCR is evaluated separately from each detection row.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.plate_reader import box_iou  # noqa: E402


def _text(value):
    return "".join(char for char in value.upper() if char.isascii() and char.isalnum())


def _prediction_text(value, context):
    raw = str(value or "")
    if any(char.isalnum() and not char.isascii() for char in raw):
        raise ValueError(f"{context} has unsupported non-ASCII plate text")
    return _text(raw)


def edit_distance(prediction, truth):
    """Levenshtein distance, counting substitutions, insertions and deletions."""
    previous = list(range(len(truth) + 1))
    for row, predicted_char in enumerate(prediction, 1):
        current = [row]
        for column, true_char in enumerate(truth, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (predicted_char != true_char)))
        previous = current
    return previous[-1]


def _box(row, frame, kind):
    try:
        box = tuple(float(row[name]) for name in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Frame {frame} has an invalid {kind} box") from exc
    if not all(math.isfinite(value) for value in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Frame {frame} has an invalid {kind} box")
    return box


def evaluate(truth_rows, detection_rows, plate_rows, iou_threshold=0.5, summary=None):
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    truth_by_frame, predictions_by_frame = defaultdict(list), defaultdict(list)
    negative_frames = set()
    for row in truth_rows:
        frame = int(row["frame"])
        if frame < 0:
            raise ValueError("Frame numbers must be non-negative")
        truth_by_frame[frame]  # retain an explicitly labelled negative frame
        coords = [row.get(name, "").strip() for name in ("x1", "y1", "x2", "y2")]
        if not any(coords):
            if row.get("text", "").strip() or truth_by_frame[frame] or frame in negative_frames:
                raise ValueError(f"Frame {frame} has conflicting or duplicate negative labels")
            negative_frames.add(frame)
            continue
        if frame in negative_frames:
            raise ValueError(f"Frame {frame} has conflicting negative and positive labels")
        if not all(coords):
            raise ValueError(f"Frame {frame} has an incomplete truth box")
        box = _box(row, frame, "truth")
        raw_text = row.get("text", "").strip()
        # The OCR and its scoring support Latin characters and digits only.
        # Do not silently convert an unsupported label into an unreadable plate.
        if any(char.isalnum() and not char.isascii() for char in raw_text):
            raise ValueError(f"Frame {frame} has unsupported non-ASCII plate text")
        text = _text(raw_text)
        if raw_text and not text:
            raise ValueError(f"Frame {frame} has no readable characters in its plate text")
        truth_by_frame[frame].append((box, text))
    if not truth_by_frame:
        raise ValueError("The truth CSV must contain at least one labelled frame")
    if summary is not None:
        info = summary.get("video_info", {})
        step, count = info.get("frame_step"), summary.get("frames_processed")
        if (info.get("input_type") != "video" or info.get("plate_recognition_enabled") is not True
                or not isinstance(step, int) or isinstance(step, bool) or step < 1
                or not isinstance(count, int) or isinstance(count, bool) or count < 1):
            raise ValueError("Summary must describe a processed video with plate recognition enabled")
        for frame in truth_by_frame:
            if frame % step or frame // step >= count:
                raise ValueError(f"Frame {frame} was not processed according to the summary")
    for row in detection_rows:
        if row.get("category") != "plate":
            continue
        frame = int(row["frame"])
        if frame in truth_by_frame:
            box = _box(row, frame, "detection")
            confidence = float(row["confidence"])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Frame {frame} has an invalid detection confidence")
            running_text = _prediction_text(row.get("plate_text", ""), f"Frame {frame}")
            predictions_by_frame[frame].append((box, confidence, str(row["track_id"]), running_text))
    final_text = {}
    for row in plate_rows:
        plate_id = str(row["plate_id"])
        if not plate_id or plate_id in final_text:
            raise ValueError(f"Missing or duplicate plate ID: {plate_id!r}")
        final_text[plate_id] = _prediction_text(row.get("text", ""), f"Plate {plate_id}")
    tp = fp = fn = matched_readable = exact = readable_truth = 0
    running_exact = final_edits = running_edits = truth_characters = 0
    final_readings = running_readings = 0
    for frame, truths in truth_by_frame.items():
        predictions = sorted(predictions_by_frame[frame], key=lambda item: item[1], reverse=True)
        matched = set()
        readable_truth += sum(bool(text) for _, text in truths)
        for box, _, track_id, running_text in predictions:
            options = [(box_iou(box, truth_box), index) for index, (truth_box, _) in enumerate(truths)
                       if index not in matched]
            overlap, index = max(options, default=(0, -1))
            if overlap < iou_threshold:
                fp += 1
                continue
            tp += 1
            matched.add(index)
            truth_text = truths[index][1]
            if truth_text:
                matched_readable += 1
                final_reading = final_text.get(track_id, "")
                exact += final_reading == truth_text
                running_exact += running_text == truth_text
                final_readings += bool(final_reading)
                running_readings += bool(running_text)
                final_edits += edit_distance(final_reading, truth_text)
                running_edits += edit_distance(running_text, truth_text)
                truth_characters += len(truth_text)
        fn += len(truths) - len(matched)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "labelled_frames": len(truth_by_frame), "iou_threshold": iou_threshold,
        "count_unit": "plate instances per labelled frame, not unique vehicles",
        "final_text_timing": "final-track readings may include observations from later frames",
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "detection_precision": precision, "detection_recall": recall,
        "matched_readable_plates": matched_readable, "readable_ground_truth_plates": readable_truth,
        "exact_text_matches": exact,
        "ocr_exact_accuracy_on_matched_readable": exact / matched_readable if matched_readable else None,
        "end_to_end_exact_recall": exact / readable_truth if readable_truth else None,
        "final_text_coverage_on_matched_readable": final_readings / matched_readable if matched_readable else None,
        "final_text_character_error_rate_on_matched_readable": final_edits / truth_characters if truth_characters else None,
        "running_text_exact_matches": running_exact,
        "running_text_exact_accuracy_on_matched_readable": running_exact / matched_readable if matched_readable else None,
        "running_text_end_to_end_exact_recall": running_exact / readable_truth if readable_truth else None,
        "running_text_coverage_on_matched_readable": running_readings / matched_readable if matched_readable else None,
        "running_text_character_error_rate_on_matched_readable": running_edits / truth_characters if truth_characters else None,
    }


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True, help="independently labelled frame CSV")
    parser.add_argument("--detections", type=Path, required=True, help="generated *_detections.csv")
    parser.add_argument("--plates", type=Path, required=True, help="generated final *_plates.csv")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--summary", type=Path, help="generated *_summary.json; verify labelled frames were processed")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8")) if args.summary else None
    result = evaluate(_read_csv(args.truth), _read_csv(args.detections), _read_csv(args.plates), args.iou, summary)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
