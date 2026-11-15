"""
Evaluate road or helmet models on independently labelled images (ground truth).

Input folder layout (standard YOLO format):
    my_test_set/
        images/  frame_001.jpg, frame_002.jpg, ...
        labels/  frame_001.txt, frame_002.txt, ...
Each line of a label file is:  class_id  x_center  y_center  width  height
(all numbers between 0 and 1). Use the chosen model's exact class IDs;
the supplied helmet model uses 0 = helmet, 1 = no_helmet.
An image with no target objects must have an empty .txt file.

How a prediction is judged:
    1. For each image, compare every predicted box with every true box using
       IoU (Intersection over Union = overlap area / combined area).
    2. For each class, pair boxes of that class greedily, most confident
       prediction first, if IoU >= 0.5. Unmatched predictions are false
       positives and unmatched ground-truth boxes are false negatives.
    3. A separate class-agnostic matching builds the diagnostic confusion
       matrix; its diagonal need not equal the per-class TP counts.
    Precision = TP / (TP + FP)   "of what we found, how much was right"
    Recall    = TP / (TP + FN)   "of what was there, how much did we find"
    F1        = 2 * P * R / (P + R)

Usage:
    python evaluation/evaluate_helmet_model.py path/to/my_test_set
    python evaluation/evaluate_helmet_model.py path/to/road_set --task road

AP50 and AP50:95 use a low inference score floor and 101-point interpolated
precision. The report separates operating P/R/F1 from low-floor AP and
confidence curves. Tune confidence on validation data, then measure on a
separate test set. This evaluates model boxes, not video identity tracking
or the rider-association rule.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "src" can be imported
from ultralytics import YOLO  # noqa: E402

from src import settings  # noqa: E402
from src.head_postprocessing import select_head_detections  # noqa: E402
from evaluation.detection_metrics import summarize_detection_metrics  # noqa: E402

IOU_THRESHOLD = 0.5
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def box_iou(box_a, box_b) -> float:
    """IoU of two boxes given as (x1, y1, x2, y2)."""
    overlap_width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    overlap_height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    overlap = overlap_width * overlap_height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def read_ground_truth(label_path: Path, image_width: int, image_height: int,
                      number_of_classes: int | None = None) -> list:
    """Read validated YOLO labels. An empty file explicitly marks a negative image."""
    if not label_path.is_file():
        raise ValueError(f"Missing label file: {label_path} (use an empty file for a negative image)")
    boxes = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            if len(parts) != 5:
                raise ValueError("expected class_id x_center y_center width height")
            raw_class = float(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
            if not all(math.isfinite(v) for v in (raw_class, cx, cy, w, h)):
                raise ValueError("values must be finite")
            if not raw_class.is_integer() or raw_class < 0:
                raise ValueError("class_id must be a non-negative integer")
            class_id = int(raw_class)
            if number_of_classes is not None and class_id >= number_of_classes:
                raise ValueError(f"class_id must be less than {number_of_classes}")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("coordinates must be normalized; width and height must be positive")
            if cx - w / 2 < -1e-6 or cx + w / 2 > 1 + 1e-6 or cy - h / 2 < -1e-6 or cy + h / 2 > 1 + 1e-6:
                raise ValueError("box extends outside the image")
        except ValueError as exc:
            raise ValueError(f"Invalid label {label_path}:{line_number}: {exc}") from exc
        x1 = (cx - w / 2) * image_width
        y1 = (cy - h / 2) * image_height
        x2 = (cx + w / 2) * image_width
        y2 = (cy + h / 2) * image_height
        boxes.append((class_id, (x1, y1, x2, y2)))
    return boxes


def match_predictions(predictions: list, truths: list, iou_threshold=IOU_THRESHOLD):
    """
    Pair predictions with true boxes.
    predictions: list of (class_id, confidence, box)
    truths     : list of (class_id, box)
    Returns a list of (true_class or None, predicted_class or None) pairs.
    None means "background" (nothing there / nothing predicted).
    """
    pairs = []
    truth_used = [False] * len(truths)

    for pred_class, _confidence, pred_box in sorted(predictions, key=lambda p: -p[1]):
        best_iou, best_index = 0.0, -1
        for index, (_true_class, true_box) in enumerate(truths):
            if truth_used[index]:
                continue
            iou = box_iou(pred_box, true_box)
            if iou > best_iou:
                best_iou, best_index = iou, index
        if best_index >= 0 and best_iou >= iou_threshold:
            truth_used[best_index] = True
            pairs.append((truths[best_index][0], pred_class))   # matched (maybe wrong class)
        else:
            pairs.append((None, pred_class))                    # false positive

    for index, (true_class, _box) in enumerate(truths):
        if not truth_used[index]:
            pairs.append((true_class, None))                    # missed object
    return pairs


def class_detection_counts(predictions: list, truths: list, number_of_classes: int,
                           iou_threshold=IOU_THRESHOLD):
    """Compute class-wise detection metrics without cross-class match interference."""
    counts = []
    for class_id in range(number_of_classes):
        class_predictions = [p for p in predictions if p[0] == class_id]
        class_truths = [t for t in truths if t[0] == class_id]
        pairs = match_predictions(class_predictions, class_truths, iou_threshold)
        counts.append((sum(t is not None and p is not None for t, p in pairs),
                       sum(t is None for t, _ in pairs),
                       sum(p is None for _, p in pairs)))
    return counts


def operating_predictions(predictions, class_names, confidence, class_thresholds,
                          nms_iou=0.5, suppress_head_conflicts=False):
    """Apply class thresholds before resolving competing helmet/head boxes."""
    eligible = [item for item in predictions
                if item[1] >= class_thresholds.get(class_names[item[0]], confidence)]
    if not suppress_head_conflicts:
        return eligible
    heads, other = [], []
    for prediction in eligible:
        if class_names[prediction[0]] not in ("helmet", "no_helmet"):
            other.append(prediction)
        else:
            heads.append(SimpleNamespace(label=class_names[prediction[0]], confidence=prediction[1],
                                         box=prediction[2], prediction=prediction))
    return other + [head.prediction for head in select_head_detections(heads, nms_iou)]


def evaluate(dataset_folder: Path, model_path: Path, confidence: float, image_size: int,
             iou_threshold=IOU_THRESHOLD, inference_confidence=0.001, class_thresholds=None,
             nms_iou=settings.NMS_IOU_THRESHOLD, max_detections=settings.MAX_DETECTIONS_PER_MODEL,
             agnostic_nms=False, suppress_head_conflicts=False) -> dict:
    """Evaluate any YOLO detector; retain low-score predictions for AP and tuning.

    ``confidence`` and optional label-specific ``class_thresholds`` control
    the operating-point P/R/F1 and confusion matrix. AP and confidence curves
    use the separate low ``inference_confidence`` floor.
    """
    for name, value in (("confidence", confidence), ("inference confidence", inference_confidence),
                        ("NMS IoU", nms_iou), ("matching IoU", iou_threshold)):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    if iou_threshold == 0:
        raise ValueError("Matching IoU must be greater than zero")
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size < 1:
        raise ValueError("Image size must be a positive integer")
    if not isinstance(max_detections, int) or isinstance(max_detections, bool) or max_detections < 1:
        raise ValueError("Maximum detections must be a positive integer")
    class_thresholds = dict(class_thresholds or {})
    for value in class_thresholds.values():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Class confidence thresholds must be finite and in [0, 1]")
    inference_confidence = min(inference_confidence, confidence, *class_thresholds.values())
    dataset_folder, model_path = Path(dataset_folder), Path(model_path)
    images_folder = dataset_folder / "images"
    if not images_folder.is_dir():
        raise ValueError(f"Images folder not found: {images_folder}")
    image_paths = sorted(p for p in images_folder.iterdir()
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise ValueError(f"No images found in {images_folder}")
    if len({p.stem.casefold() for p in image_paths}) != len(image_paths):
        raise ValueError("Image filenames must have unique stems so each has its own label file")
    for image_path in image_paths:
        label_path = dataset_folder / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"Missing label file: {label_path} (use an empty file for a negative image)")

    model = YOLO(str(model_path))
    class_names = [model.names[i] for i in sorted(model.names)]
    number_of_classes = len(class_names)
    if set(model.names) != set(range(number_of_classes)):
        raise ValueError("Model class IDs must be contiguous and start at zero")
    unknown = set(class_thresholds) - set(class_names)
    if unknown:
        raise ValueError(f"Class thresholds refer to unknown labels: {sorted(unknown)}")

    # Confusion matrix: rows = true class, columns = predicted class.
    # The last row/column is "background".
    confusion = np.zeros((number_of_classes + 1, number_of_classes + 1), dtype=int)
    detection_counts = np.zeros((number_of_classes, 3), dtype=int)
    background = number_of_classes
    inference_seconds = 0.0
    samples = []
    images_at_detection_limit = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        height, width = image.shape[:2]
        truths = read_ground_truth(dataset_folder / "labels" / f"{image_path.stem}.txt",
                                   width, height, number_of_classes)

        start = time.perf_counter()
        result = model.predict(image, imgsz=image_size, conf=inference_confidence,
                               iou=nms_iou, max_det=max_detections,
                               agnostic_nms=agnostic_nms, verbose=False)[0]
        inference_seconds += time.perf_counter() - start

        all_predictions = [
            (int(c), float(s), tuple(float(v) for v in b))
            for b, s, c in zip(result.boxes.xyxy.cpu().numpy(),
                               result.boxes.conf.cpu().numpy(),
                               result.boxes.cls.cpu().numpy())
        ] if result.boxes is not None else []
        samples.append((all_predictions, truths))
        images_at_detection_limit += len(all_predictions) >= max_detections
        predictions = operating_predictions(all_predictions, class_names, confidence,
                                            class_thresholds, nms_iou, suppress_head_conflicts)
        detection_counts += np.array(class_detection_counts(predictions, truths, number_of_classes, iou_threshold))
        for true_class, pred_class in match_predictions(predictions, truths, iou_threshold):
            row = background if true_class is None else true_class
            column = background if pred_class is None else pred_class
            confusion[row, column] += 1

    per_class = {}
    for class_id, name in enumerate(class_names):
        true_positive, false_positive, false_negative = map(int, detection_counts[class_id])
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"TP": true_positive, "FP": false_positive, "FN": false_negative,
                           "precision": round(precision, 3), "recall": round(recall, 3),
                           "f1": round(f1, 3)}

    return {
        "dataset": str(dataset_folder),
        "model": str(model_path),
        "images": len(image_paths),
        "confidence_threshold": confidence,
        "class_confidence_thresholds": {name: class_thresholds.get(name, confidence) for name in class_names},
        "iou_threshold": iou_threshold,
        "image_size": image_size,
        "inference_confidence_floor": inference_confidence,
        "nms_iou_threshold": nms_iou,
        "class_agnostic_nms": agnostic_nms,
        "suppress_eligible_head_conflicts": suppress_head_conflicts,
        "metric_protocol": {
            "operating_metrics": "class thresholds, then optional helmet/no-helmet overlap suppression",
            "average_precision_and_curves": "all low-floor model predictions after declared native NMS; before operating class thresholds and head conflict suppression",
        },
        "max_detections_per_image": max_detections,
        "images_at_detection_limit": images_at_detection_limit,
        "average_precision": summarize_detection_metrics(samples, class_names, iou_threshold),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": class_names + ["background"],
            "rows_are": "true class",
            "columns_are": "predicted class",
            "matching": "class-agnostic; diagnostic counts may differ from per-class detection metrics",
            "values": confusion.tolist(),
        },
        "inference_fps": round(len(image_paths) / inference_seconds, 2) if inference_seconds else None,
    }


def save_confusion_matrix_image(report: dict, output_path: Path) -> None:
    """Draw the confusion matrix as a PNG with matplotlib."""
    import matplotlib
    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    labels = report["confusion_matrix"]["labels"]
    values = np.array(report["confusion_matrix"]["values"])
    figure, axis = plt.subplots(figsize=(max(5, len(labels) * 0.65), max(4, len(labels) * 0.55)))
    axis.imshow(values, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Detection confusion matrix")
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, values[row, column], ha="center", va="center",
                      color="white" if values[row, column] > values.max() / 2 else "black")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Evaluate road or helmet detections, AP and confidence thresholds on labelled images.")
    parser.add_argument("dataset_folder", type=Path, help="folder containing images/ and labels/")
    parser.add_argument("--task", choices=("helmet", "road"), default="helmet",
                        help="select model, image-size and confidence defaults; labels must use that model's class IDs")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--no-helmet-conf", type=float, default=None,
                        help="helmet task: no-helmet operating threshold (default: project setting)")
    parser.add_argument("--class-conf", action="append", default=[], metavar="NAME=VALUE",
                        help="override one class operating threshold; repeat for more classes (use exact model label)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD, help="matching IoU for P/R/F1 and confidence curves")
    parser.add_argument("--ap-conf", type=float, default=0.001, help="low inference confidence floor for AP and threshold curves")
    parser.add_argument("--nms-iou", type=float, default=settings.NMS_IOU_THRESHOLD)
    parser.add_argument("--max-det", type=int, default=settings.MAX_DETECTIONS_PER_MODEL)
    nms_group = parser.add_mutually_exclusive_group()
    nms_group.add_argument("--agnostic-nms", dest="agnostic_nms", action="store_true",
                           help="native cross-class NMS before class thresholds (default off)")
    nms_group.add_argument("--class-aware-nms", dest="agnostic_nms", action="store_false",
                           help="native class-aware NMS (default); helmet conflicts are resolved after operating thresholds")
    parser.set_defaults(agnostic_nms=False)
    parser.add_argument("--name", default=None, help="name for the result files")
    args = parser.parse_args()

    road = args.task == "road"
    if road and args.no_helmet_conf is not None:
        parser.error("--no-helmet-conf applies only to --task helmet")
    model = args.model or (settings.ROAD_MODEL_PATH if road else settings.HELMET_MODEL_PATH)
    confidence = args.conf if args.conf is not None else (settings.ROAD_CONFIDENCE_THRESHOLD if road else settings.HELMET_CONFIDENCE_THRESHOLD)
    image_size = args.imgsz if args.imgsz is not None else (settings.ROAD_MODEL_IMAGE_SIZE if road else settings.HELMET_MODEL_IMAGE_SIZE)
    # An explicit --conf applies uniformly unless --no-helmet-conf is also set.
    class_thresholds = {}
    if not road and (args.no_helmet_conf is not None or args.conf is None):
        class_thresholds["no_helmet"] = (args.no_helmet_conf if args.no_helmet_conf is not None
                                          else settings.NO_HELMET_CONFIDENCE_THRESHOLD)
    for entry in args.class_conf:
        name, separator, raw_value = entry.rpartition("=")
        if not separator or not name.strip():
            parser.error("--class-conf must be NAME=VALUE")
        try:
            class_thresholds[name.strip()] = float(raw_value)
        except ValueError:
            parser.error("--class-conf value must be a number")
    run_name = args.name or f"{args.dataset_folder.name}_{args.task}"
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        parser.error("Result name must be a filename without a directory")
    report = evaluate(args.dataset_folder, model, confidence, image_size, args.iou,
                      args.ap_conf, class_thresholds, args.nms_iou, args.max_det,
                      args.agnostic_nms, suppress_head_conflicts=not road)
    report["task"] = args.task

    output_folder = settings.RESULTS_FOLDER / "evaluation"
    output_folder.mkdir(parents=True, exist_ok=True)
    json_path = output_folder / f"{run_name}_metrics.json"
    json_path.write_text(json.dumps(report, indent=2))
    save_confusion_matrix_image(report, output_folder / f"{run_name}_confusion_matrix.png")

    print(f"Images evaluated: {report['images']}")
    print(f"{'class':<12}{'TP':>5}{'FP':>5}{'FN':>5}{'Precision':>11}{'Recall':>8}{'F1':>7}")
    for name, m in report["per_class"].items():
        print(f"{name:<12}{m['TP']:>5}{m['FP']:>5}{m['FN']:>5}"
              f"{m['precision']:>11.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}")
    ap = report["average_precision"]
    print(f"mAP50: {ap['mAP50']}; mAP50:95: {ap['mAP50_95']}")
    print(ap["threshold_selection_note"])
    print(f"Inference speed: {report['inference_fps']} images per second")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
