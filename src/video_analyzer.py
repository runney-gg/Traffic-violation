"""
video_analyzer.py - the main processing loop.

For a video:
  open video with OpenCV -> for each frame: detect -> draw -> write frame
  -> at the end save the annotated video + JSON/CSV reports.

For an image: the same steps, but only once and without tracking.
"""

import math
import time
from numbers import Real
from pathlib import Path

import cv2

from src import settings
from src.config import DetectionConfig
from src.detection_visualizer import count_by_category, draw_count_panel, draw_detections
from src.helmet_detector import TrafficDetector
from src.report_generator import DetectionReport


def open_video_writer(output_path_without_extension: Path, fps: float, frame_size: tuple):
    """
    Create an OpenCV VideoWriter. Returns (writer, path of the video file, codec name).

    We first try VP8 in a .webm file, because every web browser can play it
    (needed for the preview in the Streamlit app) and the OpenCV pip package
    can write it on Windows. If that fails, we fall back to "mp4v" in an .mp4
    file, which plays in VLC / Windows Media Player but not in browsers.
    """
    output_path_without_extension.parent.mkdir(parents=True, exist_ok=True)
    for codec, extension in (("VP80", ".webm"), ("mp4v", ".mp4")):
        # with_suffix() would discard everything after the last dot in a
        # source stem such as camera.2026_annotated.
        output_path = Path(str(output_path_without_extension) + extension)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, frame_size)
        if writer.isOpened():
            return writer, output_path, codec
        writer.release()
    raise RuntimeError(f"Could not create an output video at {output_path_without_extension}")


def _detector_metadata(detector):
    """Record actual configuration while supporting lightweight test detectors."""
    metadata = {}
    config = getattr(detector, "config", None)
    if isinstance(config, DetectionConfig):
        metadata["detection_config"] = config.to_dict()
    model_paths = getattr(detector, "model_paths", None)
    if isinstance(model_paths, dict):
        metadata["model_paths"] = {str(name): str(path) for name, path in model_paths.items()}
    return metadata


def analyze_video(video_path, detector: TrafficDetector, output_folder=settings.OUTPUT_FOLDER,
                  frame_step: int = 1, max_seconds: float = None, progress_callback=None):
    """
    Detect objects in every `frame_step`-th frame of a video.

    video_path        : path to the input video
    frame_step        : 1 = every frame, 2 = every second frame, ... (faster)
    max_seconds       : only process the first N seconds of the video (None = all)
    progress_callback : optional function(fraction_done) used by the web app

    Returns (path of annotated video, DetectionReport).
    """
    video_path = Path(video_path)
    if not isinstance(frame_step, int) or isinstance(frame_step, bool) or frame_step < 1:
        raise ValueError("frame_step must be a positive integer")
    if max_seconds is not None and (isinstance(max_seconds, bool) or not isinstance(max_seconds, Real)
                                    or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        video.release()
        raise ValueError(f"OpenCV could not open the video: {video_path}")

    writer = None
    try:
        input_fps = video.get(cv2.CAP_PROP_FPS)
        fps_estimated = not math.isfinite(input_fps) or input_fps <= 0
        reported_fps = None if fps_estimated else input_fps
        if fps_estimated:
            input_fps = 25.0
        # Some streams/codecs do not report a frame count. Read until EOF in
        # that case rather than silently producing an empty output.
        reported_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)
        reported_frames = (int(reported_frames) if math.isfinite(reported_frames) and reported_frames >= 1
                           else None)
        frame_limit = None
        if max_seconds is not None:
            frame_limit = max(1, math.ceil(max_seconds * input_fps))
        # Frame-count metadata is an estimate, not an end-of-stream marker. A
        # low estimate must not silently discard the rest of the video.
        total_frames = (min(reported_frames, frame_limit) if reported_frames is not None and frame_limit is not None
                        else reported_frames if frame_limit is None else frame_limit)

        success, first_frame = video.read()
        if not success or first_frame is None or first_frame.size == 0:
            raise ValueError(f"Video contains no readable frames: {video_path}")
        height, width = first_frame.shape[:2]
        # Skipped frames play at a proportionally lower rate.
        writer, output_path, codec = open_video_writer(
            Path(output_folder) / f"{video_path.stem}_annotated", input_fps / frame_step, (width, height))

        detector.reset_tracking()
        report = DetectionReport(video_path.name)
        report.video_info = {"input_type": "video", "input_fps": input_fps, "width": width, "height": height,
                             "reported_input_fps": reported_fps, "input_fps_estimated": fps_estimated,
                             "output_fps": input_fps / frame_step,
                             "reported_frame_count": reported_frames, "frames_in_range": None, "frame_step": frame_step,
                             "output_codec": codec, "plate_recognition_enabled": detector.plate_reader is not None,
                             "tracking_backend": detector.tracking_backend,
                             "plate_ocr": ("indian_and_general" if detector.plate_reader and detector.plate_reader.indian_ocr
                                           else "general" if detector.plate_reader else None)}
        report.video_info.update(_detector_metadata(detector))

        frame_number = 0
        frame = first_frame
        while frame_limit is None or frame_number < frame_limit:
            if frame is None or frame.size == 0:
                raise ValueError(f"Video returned an empty frame at frame {frame_number}: {video_path}")
            if frame.shape[:2] != (height, width):
                raise ValueError(f"Video frame dimensions changed at frame {frame_number}: {video_path}")
            if frame_number % frame_step == 0:
                start = time.perf_counter()
                detections = detector.detect(frame, use_tracking=True, frame_number=frame_number)
                detection_seconds = time.perf_counter() - start

                report.add_frame(frame_number, detections, detection_seconds)

                annotated = draw_detections(frame, detections)
                draw_count_panel(annotated, count_by_category(detections))
                writer.write(annotated)

                if progress_callback is not None and total_frames is not None:
                    # The reported count may be too small, so reserve 100% for EOF.
                    progress_callback(min((frame_number + 1) / total_frames, 0.99))

            frame_number += 1
            if frame_limit is not None and frame_number >= frame_limit:
                break
            success, frame = video.read()
            if not success:
                break
        report.video_info["frames_in_range"] = frame_number
        report.video_info["frames_decoded"] = frame_number
        # The final sampled frame occupies one full output interval, even if
        # fewer than frame_step source frames remained. Expose both durations.
        report.video_info["decoded_duration_seconds"] = frame_number / input_fps
        report.video_info["output_duration_seconds"] = report.frames_processed * frame_step / input_fps
        report.video_info["stop_reason"] = ("max_seconds" if frame_limit is not None and frame_number >= frame_limit
                                            else "end_of_stream")
        report.video_info["ended_before_reported_frame_count"] = (
            report.video_info["stop_reason"] == "end_of_stream" and reported_frames is not None
            and frame_number < reported_frames)
        if progress_callback is not None:
            progress_callback(1.0)
    finally:
        video.release()
        if writer is not None:
            writer.release()
    report.set_plate_results(*detector.plate_results())
    report.finish()
    return output_path, report


def analyze_image(image_path, detector: TrafficDetector, output_folder=settings.OUTPUT_FOLDER):
    """Detect objects in one image. Returns (annotated image path, DetectionReport)."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None or not image.size:
        raise ValueError(f"OpenCV could not open the image: {image_path}")

    detector.reset_tracking(use_tracking=False)
    report = DetectionReport(image_path.name)   # starts the overall timer
    report.video_info = {"input_type": "image", "plate_recognition_enabled": detector.plate_reader is not None,
                         "width": image.shape[1], "height": image.shape[0],
                         "plate_ocr": ("indian_and_general" if detector.plate_reader and detector.plate_reader.indian_ocr
                                       else "general" if detector.plate_reader else None)}
    report.video_info.update(_detector_metadata(detector))
    start = time.perf_counter()
    detections = detector.detect(image, use_tracking=False, frame_number=0)
    detection_seconds = time.perf_counter() - start
    report.add_frame(0, detections, detection_seconds)
    report.set_plate_results(*detector.plate_results())

    annotated = draw_detections(image, detections)
    draw_count_panel(annotated, count_by_category(detections), title="In this image")

    output_path = Path(output_folder) / f"{image_path.stem}_annotated.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated image: {output_path}")
    report.finish()
    return output_path, report
