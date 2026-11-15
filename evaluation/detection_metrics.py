"""Detection metrics on cached predictions; no model inference or training.

Each sample is ``(predictions, truths)``. Predictions are
``(class_id, confidence, xyxy_box)`` and truths are ``(class_id, xyxy_box)``.
All matching is within one image and one class, in descending score order.
"""

import math

import numpy as np


def box_iou(a, b):
    intersection = (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
                    max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_matches(predictions, truths, class_id, iou_threshold=0.5):
    """Return (score, is_true_positive) and truth count for one class/image."""
    class_truths = [box for label, box in truths if label == class_id]
    used = set()
    matches = []
    for label, score, box in sorted(predictions, key=lambda item: -item[1]):
        if label != class_id:
            continue
        overlap, index = max(((box_iou(box, truth), index)
                              for index, truth in enumerate(class_truths) if index not in used),
                             default=(0.0, -1), key=lambda item: item[0])
        correct = index >= 0 and overlap >= iou_threshold
        if correct:
            used.add(index)
        matches.append((float(score), bool(correct)))
    return matches, len(class_truths)


def _precision_recall(matches, truth_count):
    ordered = sorted(matches, key=lambda item: -item[0])
    correct = np.array([tp for _, tp in ordered], dtype=float)
    true_positives = np.cumsum(correct)
    precision = true_positives / np.arange(1, len(ordered) + 1)
    recall = true_positives / truth_count if truth_count else np.zeros(len(ordered))
    return ordered, precision, recall


def average_precision(matches, truth_count):
    """101-point interpolated AP; absent ground truth has no defined AP.

    At each recall level 0, .01, ..., 1 use the maximum precision at that
    recall or higher, or zero if that recall is never reached.
    """
    if not truth_count:
        return None
    _, precision, recall = _precision_recall(matches, truth_count)
    if not len(precision):
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.linspace(0.0, 1.0, 101)
    indexes = np.searchsorted(recall, levels, side="left")
    values = np.zeros(101)
    valid = indexes < len(envelope)
    values[valid] = envelope[indexes[valid]]
    return float(values.mean())


def threshold_curve(matches, truth_count, thresholds):
    """Score a fixed grid, including all equal-score detections together."""
    curve = []
    for threshold in thresholds:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Confidence thresholds must be finite and in [0, 1]")
        selected = [tp for score, tp in matches if score >= threshold]
        tp = sum(selected)
        fp = len(selected) - tp
        fn = truth_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / truth_count if truth_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        curve.append({"confidence": round(float(threshold), 6), "TP": tp, "FP": fp, "FN": fn,
                      "precision": round(precision, 6), "recall": round(recall, 6),
                      "f1": round(f1, 6)})
    return curve


def summarize_detection_metrics(samples, class_names, iou_threshold=0.5, thresholds=None):
    """AP across ten localization thresholds and an operating-point sweep.

    AP uses every supplied prediction, so inference should use a low score
    floor. Macro means exclude classes with no labelled instances; false
    positives on such classes are still shown in the threshold curve.
    """
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    samples = list(samples)
    thresholds = list(thresholds) if thresholds is not None else [i / 100 for i in range(5, 100, 5)]
    # Decimal thresholds such as .85 must not become .8500000000000001;
    # otherwise a box whose IoU is exactly .85 incorrectly fails that point.
    ious = [round(0.5 + index * 0.05, 2) for index in range(10)]
    per_class = {}
    for class_id, name in enumerate(class_names):
        truth_count = sum(sum(label == class_id for label, _ in truths) for _, truths in samples)
        ap_values = []
        for iou in ious:
            matches = []
            for predictions, truths in samples:
                matches.extend(class_matches(predictions, truths, class_id, iou)[0])
            ap_values.append(average_precision(matches, truth_count))
        matches = []
        for predictions, truths in samples:
            matches.extend(class_matches(predictions, truths, class_id, iou_threshold)[0])
        curve = threshold_curve(matches, truth_count, thresholds)
        best = max(curve, key=lambda item: (item["f1"], item["confidence"])) if curve and truth_count else None
        per_class[name] = {
            "ground_truth_objects": truth_count,
            "AP50": round(ap_values[0], 6) if truth_count else None,
            "AP50_95": round(sum(ap_values) / len(ap_values), 6) if truth_count else None,
            "AP_by_IoU": {f"{iou:.2f}": round(ap, 6) if ap is not None else None
                          for iou, ap in zip(ious, ap_values)},
            "best_f1_on_evaluated_data": best,
            "confidence_curve": curve,
        }
    supported = [metrics for metrics in per_class.values() if metrics["ground_truth_objects"]]
    return {
        "method": "101-point interpolated precision; score-ordered, class-specific, one-to-one matching",
        "mAP50": round(sum(item["AP50"] for item in supported) / len(supported), 6) if supported else None,
        "mAP50_95": round(sum(item["AP50_95"] for item in supported) / len(supported), 6) if supported else None,
        "classes_with_ground_truth": len(supported),
        "threshold_selection_note": "Best F1 is descriptive of this dataset. Tune on validation data, then measure once on a separate test set.",
        "per_class": per_class,
    }
