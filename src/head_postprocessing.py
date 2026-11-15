"""Resolve duplicate head boxes before tracking or counting helmet evidence."""

from copy import copy
import math


_SCORE_TIE_TOLERANCE = 1e-6


def same_head(box_a, box_b, nms_iou=0.5):
    """Whether boxes overlap enough to represent the same head.

    In addition to ordinary IoU suppression, centered nested boxes count as
    duplicates. Requiring both centers in the other's central half prevents a
    large box from swallowing a separate head near its edge.
    """
    if (len(box_a) != 4 or len(box_b) != 4
            or not all(math.isfinite(v) for v in (*box_a, *box_b))):
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    aw, ah, bw, bh = ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1
    if min(aw, ah, bw, bh) <= 0:
        return False
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    area_a, area_b = aw * ah, bw * bh
    if intersection / (area_a + area_b - intersection) > nms_iou:
        return True
    if intersection / min(area_a, area_b) < 0.9:
        return False
    acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
    bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
    return (bx1 + 0.25 * bw <= acx <= bx2 - 0.25 * bw
            and by1 + 0.25 * bh <= acy <= by2 - 0.25 * bh
            and ax1 + 0.25 * aw <= bcx <= ax2 - 0.25 * aw
            and ay1 + 0.25 * ah <= bcy <= ay2 - 0.25 * ah)


def select_head_detections(detections, nms_iou=0.5, include_ambiguous=False):
    """Return eligible head detections after deterministic class-agnostic NMS.

    Callers apply class confidence thresholds first. A stronger prediction
    wins over a weaker duplicate. Opposite labels tied within floating-point
    tolerance abstain, including weaker duplicates of those ambiguous heads.
    With include_ambiguous=True, each tied head produces one copied observation
    labelled helmet_uncertain, retaining ambiguity in temporal evidence. Other
    objects are returned unchanged, so tracking can assign their IDs later.
    """
    pending = sorted(detections, key=lambda head: (
        -head.confidence, tuple(head.box), head.label, getattr(head, "track_id", -1)))
    kept = []
    while pending:
        strongest = pending[0]

        def tied_conflict(first, second):
            return (first.label != second.label
                    and abs(first.confidence - second.confidence) <= _SCORE_TIE_TOLERANCE
                    and same_head(first.box, second.box, nms_iou))

        tied_indices = {i for i, other in enumerate(pending[1:], start=1)
                        if tied_conflict(strongest, other)}
        if not tied_indices:
            kept.append(strongest)
            pending = [other for other in pending[1:]
                       if not same_head(strongest.box, other.box, nms_iou)]
            continue

        # Discover direct tied conflicts before suppressing any of them, so
        # one ambiguous box cannot hide another head's contradictory evidence.
        tied_indices.add(0)
        frontier = list(tied_indices)
        while frontier:
            current = pending[frontier.pop()]
            for i, other in enumerate(pending):
                if i not in tied_indices and tied_conflict(current, other):
                    tied_indices.add(i)
                    frontier.append(i)
        ambiguous = [head for i, head in enumerate(pending) if i in tied_indices]
        if include_ambiguous:
            representatives = []
            for head in ambiguous:
                # Greedy neighborhoods, rather than connected components,
                # prevent a bridging box from merging distinct nearby heads.
                if any(same_head(head.box, other.box, nms_iou) for other in representatives):
                    continue
                representatives.append(head)
                uncertain = copy(head)
                uncertain.label = uncertain.category = "helmet_uncertain"
                kept.append(uncertain)
        pending = [head for head in pending
                   if not any(same_head(head.box, other.box, nms_iou) for other in ambiguous)]
    return kept
