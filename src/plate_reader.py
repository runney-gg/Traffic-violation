"""Plate detection, OCR and conservative multi-frame aggregation.

The detector and OCR are separate from the road model. Plate tracks are also
separate: a vehicle can have more than one plate in view, and an OCR result
must never be copied to another vehicle just because two boxes are nearby.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math
import re
from types import SimpleNamespace

import cv2
import numpy as np

from src import settings
from src.association import maximum_weight_assignment


@dataclass
class PlateCandidate:
    box: tuple
    confidence: float
    vehicle_id: int = -1
    text: str = ""
    ocr_confidence: float = 0.0
    crop: object = None
    track_id: int = -1
    status: str = "review"
    variants: list = field(default_factory=list)
    ocr_source: str = ""
    secondary_text: str = ""
    frame_hash: bytes = None
    crop_hash: bytes = None
    crop_box: tuple = ()  # original pixels retained for OCR/evidence, possibly with a margin


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def deduplicate(candidates):
    """Combine overlapping results from the full frame, tiles and vehicle crops."""
    ordered = sorted(candidates, key=lambda c: c.confidence, reverse=True)
    parents = list(range(len(ordered)))
    vehicle_ids = [{c.vehicle_id} if c.vehicle_id >= 0 else set() for c in ordered]

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, first in enumerate(ordered):
        a = first.box
        for j in range(i):
            b = ordered[j].box
            intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                            max(0, min(a[3], b[3]) - max(a[1], b[1])))
            smaller_area = min((a[2] - a[0]) * (a[3] - a[1]),
                               (b[2] - b[0]) * (b[3] - b[1]))
            if box_iou(a, b) >= 0.4 or (smaller_area and intersection / smaller_area >= 0.8):
                first_root, second_root = root(i), root(j)
                # An unowned, oversized detection must not bridge two vehicles.
                owners = vehicle_ids[first_root] | vehicle_ids[second_root]
                if len(owners) > 1:
                    continue
                parents[first_root] = second_root
                vehicle_ids[second_root] = owners
    groups = {}
    for i, candidate in enumerate(ordered):
        key = root(i)
        if key not in groups:
            groups[key] = candidate
        else:
            primary = groups[key]
            if candidate.box != primary.box and all(candidate.box != item[0] for item in primary.variants):
                primary.variants.append((candidate.box, candidate.confidence))
    return list(groups.values())


def normalize_reading(result):
    """Use scores for actual characters only, not the OCR model's padding slots."""
    if result is None or not result.text:
        return "", 0.0
    # Only documented Latin/digit plate text and visual separators are supported.
    # Removing an unknown letter or glyph would manufacture a shorter reading.
    if not isinstance(result.text, str) or any(
            not (c.isascii() and (c.isalnum() or c in "_-.")) and not c.isspace()
            for c in result.text):
        return "", 0.0
    raw = result.text.upper()
    # An internal padding symbol indicates that the model could not read a slot.
    # Dropping it would silently invent a shorter registration number.
    if "_" in raw.rstrip("_"):
        return "", 0.0
    chars = [(i, c) for i, c in enumerate(raw) if c.isascii() and c.isalnum()]
    text = "".join(c for _, c in chars)
    if not 4 <= len(text) <= 12:
        return "", 0.0
    scores = result.confidence
    try:
        if isinstance(scores, (list, tuple, np.ndarray)):
            valid = [float(scores[i]) for i, _ in chars if i < len(scores)]
            if len(valid) != len(chars) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in valid):
                return text, 0.0
            confidence = sum(valid) / len(valid)
        else:
            confidence = float(scores or 0.0)
    except (TypeError, ValueError, OverflowError):
        return text, 0.0
    return text, confidence if math.isfinite(confidence) and 0 <= confidence <= 1 else 0.0


def indian_format_hint(text):
    """Describe common shapes only; unusual formats are not treated as invalid."""
    if not text:
        return "unreadable"
    if re.fullmatch(r"[0-9]{2}BH[0-9]{4}[A-Z]{1,2}", text):
        return "BH series shape"
    if re.fullmatch(r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}", text):
        return "state/RTO shape"
    return "other or unknown"


def vehicle_for_plate(box, road_detections):
    """Prefer the smallest tracked vehicle containing most of the plate."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    if not area:
        return -1
    possible = []
    for vehicle in road_detections:
        if vehicle.category not in ("motorcycle", "vehicle") or vehicle.track_id < 0:
            continue
        x1, y1, x2, y2 = vehicle.box
        intersection = (max(0, min(x2, box[2]) - max(x1, box[0])) *
                        max(0, min(y2, box[3]) - max(y1, box[1])))
        if x1 <= x <= x2 and y1 <= y <= y2 and intersection / area >= 0.8:
            possible.append(((x2 - x1) * (y2 - y1), vehicle.track_id))
    return min(possible)[1] if possible else -1


@dataclass
class PlateTrack:
    track_id: int
    box: tuple
    last_step: int
    first_frame: int
    last_frame: int
    vehicle_id: int = -1
    indian_mode: bool = False
    frames_seen: int = 0
    votes: Counter = field(default_factory=Counter)
    confidence_sums: dict = field(default_factory=lambda: defaultdict(float))
    source_counts: Counter = field(default_factory=Counter)
    model_comparisons: int = 0
    model_agreements: int = 0
    recent_frame_hashes: object = field(default_factory=lambda: deque(maxlen=32))
    recent_crop_hashes: object = field(default_factory=lambda: deque(maxlen=32))
    seen_frame_numbers: set = field(default_factory=set)
    velocity: tuple = (0.0, 0.0)
    best_quality: float = -1.0
    best_frame: int = -1
    best_box: tuple = ()
    best_crop: object = None
    reading_evidence: dict = field(default_factory=dict)

    def add(self, candidate, step, frame_number):
        repeated_index = frame_number in self.seen_frame_numbers
        self.seen_frame_numbers.add(frame_number)
        repeated_image = (candidate.frame_hash is not None and
                          candidate.frame_hash in self.recent_frame_hashes)
        repeated_crop = (candidate.crop_hash is not None and
                         candidate.crop_hash in self.recent_crop_hashes)
        if self.frames_seen:
            gap = max(1, step - self.last_step)
            old_x = (self.box[0] + self.box[2]) / 2
            old_y = (self.box[1] + self.box[3]) / 2
            new_x = (candidate.box[0] + candidate.box[2]) / 2
            new_y = (candidate.box[1] + candidate.box[3]) / 2
            self.velocity = ((new_x - old_x) / gap, (new_y - old_y) / gap)
        self.box, self.last_step, self.last_frame = candidate.box, step, frame_number
        if candidate.vehicle_id >= 0:
            self.vehicle_id = candidate.vehicle_id
        if not repeated_index:
            self.frames_seen += 1
        if candidate.frame_hash is not None and not repeated_image:
            self.recent_frame_hashes.append(candidate.frame_hash)
        if candidate.crop_hash is not None and not repeated_crop:
            self.recent_crop_hashes.append(candidate.crop_hash)
        if (not repeated_index and not repeated_image and not repeated_crop and candidate.text and
                candidate.ocr_confidence >= settings.PLATE_MIN_OCR_CONFIDENCE):
            self.votes[candidate.text] += 1
            self.confidence_sums[candidate.text] += candidate.ocr_confidence
            if candidate.ocr_source:
                self.source_counts[candidate.ocr_source] += 1
            if candidate.ocr_source == "indian" and candidate.secondary_text:
                self.model_comparisons += 1
                self.model_agreements += candidate.text == candidate.secondary_text
        # Keep a real, unmodified crop as evidence; never use reconstructed pixels as proof.
        if candidate.crop is not None and candidate.crop.size:
            height, width = candidate.crop.shape[:2]
            quality = width * height * (0.5 + candidate.confidence)
            if quality > self.best_quality:
                self.best_quality = quality
                self.best_frame, self.best_box = frame_number, candidate.crop_box or candidate.box
                self.best_crop = candidate.crop.copy()
            if (candidate.text and candidate.ocr_confidence >= settings.PLATE_MIN_OCR_CONFIDENCE
                    and candidate.text in self.votes):
                previous = self.reading_evidence.get(candidate.text)
                if previous is None or quality > previous[0]:
                    self.reading_evidence[candidate.text] = (quality, frame_number, candidate.crop_box or candidate.box,
                                                            candidate.crop.copy())

    def evidence(self, text):
        if text in self.reading_evidence:
            return self.reading_evidence[text][1:]
        return self.best_frame, self.best_box, self.best_crop

    def reading(self):
        if self.votes:
            text, agreeing = max(self.votes.items(), key=lambda item: (item[1], self.confidence_sums[item[0]]))
            readable = sum(self.votes.values())
            agreement = agreeing / readable
            confidence = self.confidence_sums[text] / agreeing
        else:
            text, agreeing, readable, agreement, confidence = "", 0, 0, 0.0, 0.0
        consistent = (agreeing >= settings.PLATE_MIN_AGREEING_FRAMES and
                      agreement >= settings.PLATE_MIN_AGREEMENT and
                      confidence >= settings.PLATE_CONSISTENT_OCR_CONFIDENCE)
        if (self.model_comparisons and
                self.model_agreements / self.model_comparisons < settings.PLATE_MIN_AGREEMENT):
            consistent = False
        if self.indian_mode and indian_format_hint(text) not in ("BH series shape", "state/RTO shape"):
            consistent = False
        best_frame, best_box, _ = self.evidence(text)
        return {
            "plate_id": self.track_id,
            "vehicle_track_id": self.vehicle_id if self.vehicle_id >= 0 else None,
            "text": text,
            "format_hint": indian_format_hint(text),
            "status": "consistent" if consistent else "review",
            "frames_seen": self.frames_seen,
            "frames_read": readable,
            "agreeing_frames": agreeing,
            "agreement": round(agreement, 3),
            "mean_ocr_confidence": round(confidence, 3) if agreeing else None,
            "alternatives": "; ".join(f"{other} ({count})" for other, count in self.votes.most_common(6)
                                      if other != text),
            "ocr_sources": "; ".join(f"{source} ({count})" for source, count in self.source_counts.items()),
            "model_agreements": self.model_agreements,
            "model_comparisons": self.model_comparisons,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "best_frame": best_frame if best_frame >= 0 else None,
            "best_box": list(best_box) if best_box else None,
        }


class PlateTracker:
    """One-to-one geometric association, with vehicle IDs used as a safety gate."""

    def __init__(self, indian_mode=False):
        self.tracks = []
        self.step = 0
        self.indian_mode = indian_mode

    @staticmethod
    def _match_score(track, candidate, step):
        gap = step - track.last_step
        if gap > settings.PLATE_MAX_TRACK_GAP:
            return None
        if track.vehicle_id >= 0 and candidate.vehicle_id >= 0 and track.vehicle_id != candidate.vehicle_id:
            return None
        old_area = (track.box[2] - track.box[0]) * (track.box[3] - track.box[1])
        new_area = (candidate.box[2] - candidate.box[0]) * (candidate.box[3] - candidate.box[1])
        if min(old_area, new_area) <= 0 or max(old_area, new_area) > 4 * min(old_area, new_area):
            return None
        dx, dy = track.velocity[0] * gap, track.velocity[1] * gap
        predicted = (track.box[0] + dx, track.box[1] + dy,
                     track.box[2] + dx, track.box[3] + dy)
        width = max(track.box[2] - track.box[0], candidate.box[2] - candidate.box[0], 1)
        height = max(track.box[3] - track.box[1], candidate.box[3] - candidate.box[1], 1)
        px, py = (predicted[0] + predicted[2]) / 2, (predicted[1] + predicted[3]) / 2
        cx = (candidate.box[0] + candidate.box[2]) / 2
        cy = (candidate.box[1] + candidate.box[3]) / 2
        distance = ((px - cx) / width) ** 2 + ((py - cy) / height) ** 2
        # A nearby plate at the old position must not outrank the plate moving
        # along this track's estimated trajectory.
        overlap = box_iou(predicted, candidate.box)
        if overlap < 0.1 and distance > 0.8 ** 2:
            return None
        return 2 * overlap + max(0.0, 1.0 - distance)

    def update(self, candidates, frame_number):
        self.step += 1
        pairs = []
        # Retain completed tracks for reporting, but never put their dummy
        # columns into the assignment problem for the current frame.
        active_tracks = [track for track in self.tracks
                         if self.step - track.last_step <= settings.PLATE_MAX_TRACK_GAP]
        for ti, track in enumerate(active_tracks):
            for ci, candidate in enumerate(candidates):
                score = self._match_score(track, candidate, self.step)
                if score is not None:
                    pairs.append((ti, ci, score))
        used_candidates = set()
        for ti, ci in maximum_weight_assignment(len(active_tracks), len(candidates), pairs):
            track, candidate = active_tracks[ti], candidates[ci]
            track.add(candidate, self.step, frame_number)
            candidate.track_id = track.track_id
            candidate.status = track.reading()["status"]
            used_candidates.add(ci)
        for ci, candidate in enumerate(candidates):
            if ci in used_candidates:
                continue
            track = PlateTrack(len(self.tracks) + 1, candidate.box, self.step,
                               frame_number, frame_number, candidate.vehicle_id,
                               indian_mode=self.indian_mode)
            track.add(candidate, self.step, frame_number)
            candidate.track_id = track.track_id
            candidate.status = track.reading()["status"]
            self.tracks.append(track)
        return candidates

    def results(self):
        readings = [track.reading() for track in self.tracks]
        crops = {}
        for track, reading in zip(self.tracks, readings):
            _, _, crop = track.evidence(reading["text"])
            if crop is not None:
                crops[track.track_id] = crop
        return readings, crops


class IndianPlateOCR:
    """India-trained TrOCR model. Its weights are for non-commercial research use."""

    @classmethod
    def from_pretrained(cls):
        try:
            from huggingface_hub import snapshot_download
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:
            raise RuntimeError("Indian OCR dependencies are missing. Run "
                               "`python -m pip install -r requirements.txt`.") from exc
        folder = settings.INDIAN_OCR_FOLDER / "trocr_plate"
        files = ("config.json", "generation_config.json", "model.safetensors", "processor_config.json",
                 "tokenizer.json", "tokenizer_config.json")
        if not all((folder / name).is_file() for name in files):
            try:
                snapshot_download(repo_id=settings.INDIAN_OCR_REPOSITORY,
                                  revision=settings.INDIAN_OCR_REVISION,
                                  allow_patterns=["trocr_plate/*"],
                                  local_dir=settings.INDIAN_OCR_FOLDER)
            except Exception as exc:
                raise RuntimeError("Could not download the Indian OCR model. Connect to the internet "
                                   "and retry, or select the general OCR model.") from exc
        # This model's tokenizer config uses an older representation of special tokens.
        processor = TrOCRProcessor.from_pretrained(folder, local_files_only=True, extra_special_tokens={})
        model = VisionEncoderDecoderModel.from_pretrained(folder, local_files_only=True).eval()
        return cls(processor, model)

    def __init__(self, processor, model):
        self.processor, self.model = processor, model

    def predict(self, crop):
        import math
        import torch
        from PIL import Image

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values
        with torch.inference_mode():
            output = self.model.generate(inputs, max_length=20, num_beams=3,
                                         return_dict_in_generate=True, output_scores=True)
            scores = self.model.compute_transition_scores(output.sequences, output.scores,
                                                          output.beam_indices, normalize_logits=True)[0]
        text = self.processor.batch_decode(output.sequences, skip_special_tokens=True)[0].strip().upper()
        tokens = output.sequences[0, -len(output.scores):].tolist() if output.scores else []
        special = set(self.processor.tokenizer.all_special_ids)
        token_scores = [float(score) for token, score in zip(tokens, scores) if token not in special]
        confidence = math.exp(sum(token_scores) / len(token_scores)) if token_scores else 0.0
        return SimpleNamespace(text=text, confidence=confidence)


class PlateReader:
    def __init__(self, detector, ocr, indian_ocr=None):
        self.detector, self.ocr = detector, ocr
        self.indian_ocr = indian_ocr
        self.reset()

    @classmethod
    def from_pretrained(cls, use_indian_ocr=False):
        try:
            import onnxruntime as ort
            from open_image_models import create_detector
            from open_image_models.detection.core.hub import download_model as download_detector
            from fast_plate_ocr.inference.hub import download_model as download_ocr
            from fast_alpr.default_ocr import DefaultOCR
        except ImportError as exc:
            raise RuntimeError("Plate recognition dependencies are missing. Run "
                               "`python -m pip install -r requirements.txt`.") from exc

        try:
            detector_path = download_detector(settings.PLATE_DETECTOR_MODEL,
                                              settings.PLATE_DETECTOR_FOLDER)
            ocr_path, config_path = download_ocr(settings.PLATE_OCR_MODEL, settings.PLATE_OCR_FOLDER)
        except (OSError, ValueError) as exc:
            raise RuntimeError("Could not download the plate models. Connect to the internet and "
                               "retry; see models/README.md for model locations.") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        detector = create_detector(Path(detector_path), backend="yolo_v9",
                                   class_labels=("License Plate",),
                                   conf_thresh=settings.PLATE_DETECTOR_CONFIDENCE,
                                   sess_options=options)
        ocr = DefaultOCR(model_path=ocr_path, config_path=config_path, sess_options=options)
        indian_ocr = IndianPlateOCR.from_pretrained() if use_indian_ocr else None
        return cls(detector, ocr, indian_ocr)

    def reset(self):
        self.tracker = PlateTracker(indian_mode=self.indian_ocr is not None)

    @staticmethod
    def _regions(frame, roads, step):
        height, width = frame.shape[:2]
        regions = [(0, 0, width, height)]
        # Overlap ensures a plate straddling a tile boundary can be seen whole.
        x_bounds = [(0, int(width * 0.58)), (int(width * 0.42), width)]
        y_bounds = [(0, int(height * 0.58)), (int(height * 0.42), height)]
        regions += [(x1, y1, x2, y2) for y1, y2 in y_bounds for x1, x2 in x_bounds]
        vehicles = [d for d in roads if d.category in ("motorcycle", "vehicle")]
        vehicles.sort(key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), reverse=True)
        if len(vehicles) > settings.PLATE_MAX_VEHICLE_CROPS:
            # Rotate through crowded scenes, so the same few vehicles are not always favoured.
            start = (step * settings.PLATE_MAX_VEHICLE_CROPS) % len(vehicles)
            vehicles = (vehicles + vehicles)[start:start + settings.PLATE_MAX_VEHICLE_CROPS]
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.box
            margin_x, margin_y = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
            region = (max(0, x1 - margin_x), max(0, y1 - margin_y),
                      min(width, x2 + margin_x), min(height, y2 + margin_y))
            if region[2] - region[0] >= 24 and region[3] - region[1] >= 24:
                regions.append(region)
        return regions

    def _recognize(self, crop):
        raw_text, raw_score = normalize_reading(self.ocr.predict(crop))
        # Contrast enhancement is a second independent rendering of the same frame,
        # not another vote. Keep the original unless the alternative is clearly stronger.
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        enhanced_text, enhanced_score = normalize_reading(self.ocr.predict(enhanced))
        if enhanced_text and (not raw_text or enhanced_score > raw_score + 0.10):
            return enhanced_text, enhanced_score
        return raw_text, raw_score

    def process_frame(self, frame, road_detections, frame_number):
        height, width = frame.shape[:2]
        frame_hash = hashlib.blake2b(np.ascontiguousarray(frame), digest_size=8).digest()
        candidates = []
        for x1, y1, x2, y2 in self._regions(frame, road_detections, self.tracker.step):
            region = frame[y1:y2, x1:x2]
            if not region.size:
                continue
            for result in self.detector.predict(region):
                box = result.bounding_box
                coordinates = (box.x1, box.y1, box.x2, box.y2)
                score = float(result.confidence)
                if (not all(math.isfinite(value) for value in coordinates) or
                        not math.isfinite(score) or not settings.PLATE_DETECTOR_CONFIDENCE <= score <= 1):
                    continue
                # A tile did not observe any pixels outside its own boundaries.
                bx1, by1 = max(x1, x1 + math.floor(box.x1)), max(y1, y1 + math.floor(box.y1))
                bx2, by2 = min(x2, x1 + math.ceil(box.x2)), min(y2, y1 + math.ceil(box.y2))
                if bx2 - bx1 < 4 or by2 - by1 < 4:
                    continue
                plate_box = (bx1, by1, bx2, by2)
                candidates.append(PlateCandidate(plate_box, score,
                                                 vehicle_id=vehicle_for_plate(plate_box, road_detections)))
        candidates = deduplicate(candidates)
        for candidate in candidates:
            candidate.frame_hash = frame_hash
            x1, y1, x2, y2 = candidate.box
            original_score = candidate.confidence
            detected_boxes = [(candidate.box, candidate.confidence)] + candidate.variants
            primary_box = candidate.box
            margin_x, margin_y = max(1, round((x2 - x1) * 0.05)), max(1, round((y2 - y1) * 0.05))
            expanded = (max(0, x1 - margin_x), max(0, y1 - margin_y),
                        min(width, x2 + margin_x), min(height, y2 + margin_y))
            boxes = [(candidate.box, candidate.confidence)] + candidate.variants[:settings.PLATE_MAX_OCR_BOXES - 2]
            if all(expanded != box for box, _ in boxes):
                boxes.append((expanded, candidate.confidence))
            attempts = []
            for box, detector_score in boxes:
                bx1, by1, bx2, by2 = box
                crop = frame[by1:by2, bx1:bx2]
                text, score = self._recognize(crop)
                if text and score >= settings.PLATE_MIN_OCR_CONFIDENCE:
                    attempts.append((text, score, box, detector_score, crop))
            if attempts:
                counts = Counter(item[0] for item in attempts)
                totals = defaultdict(float)
                for text, score, _, _, _ in attempts:
                    totals[text] += score
                selected_text = max(counts, key=lambda text: (counts[text], totals[text]))
                selected = max((item for item in attempts if item[0] == selected_text), key=lambda item: item[1])
                candidate.text, candidate.ocr_confidence, candidate.crop_box, candidate.confidence, candidate.crop = selected
                candidate.box = (candidate.crop_box if any(candidate.crop_box == box for box, _ in detected_boxes)
                                 else primary_box)
                candidate.ocr_source = "general"
            else:
                candidate.crop = frame[y1:y2, x1:x2]
                candidate.crop_box = candidate.box
            if self.indian_ocr is not None:
                # Prefer a comparably confident full box to a partial tile-edge
                # detection, which otherwise tends to truncate Indian numbers.
                eligible = [(box, score) for box, score in detected_boxes if score >= original_score - 0.2]
                india_box, india_detection_score = max(
                    eligible, key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
                ix1, iy1, ix2, iy2 = india_box
                india_crop = frame[iy1:iy2, ix1:ix2]
                indian_text, indian_score = normalize_reading(self.indian_ocr.predict(india_crop))
                if not indian_text and candidate.crop_box != india_box:
                    indian_text, indian_score = normalize_reading(self.indian_ocr.predict(candidate.crop))
                    india_box, india_detection_score, india_crop = candidate.crop_box, candidate.confidence, candidate.crop
                if indian_text and indian_score >= settings.PLATE_MIN_OCR_CONFIDENCE:
                    candidate.secondary_text = candidate.text
                    candidate.text, candidate.ocr_confidence = indian_text, indian_score
                    candidate.crop_box, candidate.confidence, candidate.crop = india_box, india_detection_score, india_crop
                    candidate.box = (india_box if any(india_box == box for box, _ in detected_boxes)
                                     else primary_box)
                    candidate.ocr_source = "indian"
            candidate.vehicle_id = vehicle_for_plate(candidate.box, road_detections)
            # The rest of a scene can change while the plate pixels stay identical.
            # Such a crop is not an independent observation of the registration.
            if candidate.crop is not None and candidate.crop.size:
                digest = hashlib.blake2b(digest_size=16)
                digest.update(str(candidate.crop.shape).encode("ascii"))
                digest.update(np.ascontiguousarray(candidate.crop))
                candidate.crop_hash = digest.digest()
        return self.tracker.update(candidates, frame_number)
