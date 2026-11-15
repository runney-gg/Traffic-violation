"""
Command-line version of the project (no web interface needed).

Examples (run from the project folder):
    python run_detection.py input/saigon_traffic.webm
    python run_detection.py input/saigon_traffic.webm --frame-step 2 --max-seconds 10
    python run_detection.py input/some_photo.jpg
"""

import argparse
from pathlib import Path
import cv2

from src.config import DetectionConfig
from src import settings
from src.helmet_detector import TrafficDetector
from src.report_generator import format_summary_as_text
from src.video_analyzer import analyze_image, analyze_video

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def class_confidence(value):
    try:
        name, threshold = value.rsplit("=", 1)
        return name.strip(), float(threshold)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected MODEL_CLASS=THRESHOLD, e.g. motorcycle=0.40") from exc


def build_parser():
    parser = argparse.ArgumentParser(description="Detect vehicles, helmets and number plates.")
    parser.add_argument("source", help="path to a video or an image")
    parser.add_argument("--frame-step", type=int, default=1,
                        help="process every Nth frame (default 1 = every frame)")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="only process the first N seconds of the video")
    parser.add_argument("--no-plates", action="store_true",
                        help="disable the slower number-plate detection and OCR")
    ocr = parser.add_mutually_exclusive_group()
    ocr.add_argument("--general-ocr", action="store_true",
                     help="use the general Latin OCR (the default)")
    ocr.add_argument("--indian-ocr", action="store_true",
                     help="use the India-trained research OCR with general fallback for Indian footage")
    defaults = DetectionConfig()
    parser.add_argument("--road-conf", type=float, default=defaults.road_confidence)
    parser.add_argument("--helmet-conf", type=float, default=defaults.helmet_confidence)
    parser.add_argument("--no-helmet-conf", type=float, default=defaults.no_helmet_confidence)
    parser.add_argument("--road-imgsz", type=int, default=defaults.road_image_size)
    parser.add_argument("--helmet-imgsz", type=int, default=defaults.helmet_image_size)
    parser.add_argument("--nms-iou", type=float, default=defaults.nms_iou)
    parser.add_argument("--max-det", type=int, default=defaults.max_detections)
    parser.add_argument("--class-conf", type=class_confidence, action="append", default=[],
                        help="per-class threshold; repeat NAME=VALUE (quote class names containing spaces)")
    parser.add_argument("--output-dir", type=Path, default=settings.OUTPUT_FOLDER,
                        help="folder for annotated media")
    parser.add_argument("--results-dir", type=Path, default=settings.RESULTS_FOLDER,
                        help="folder for JSON/CSV reports and original crops")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = DetectionConfig(road_confidence=args.road_conf, helmet_confidence=args.helmet_conf,
                                 no_helmet_confidence=args.no_helmet_conf,
                                 road_image_size=args.road_imgsz, helmet_image_size=args.helmet_imgsz,
                                 nms_iou=args.nms_iou, max_detections=args.max_det,
                                 class_confidences=args.class_conf)
        if args.frame_step <= 0:
            raise ValueError("--frame-step must be a positive integer")
        if args.max_seconds is not None:
            import math
            if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
                raise ValueError("--max-seconds must be finite and positive")
    except ValueError as error:
        parser.error(str(error))

    source = Path(args.source)
    if not source.is_file():
        raise SystemExit(f"File not found: {source}")

    try:
        _run_detection(args, config, source)
    except (ValueError, RuntimeError, OSError, ImportError, cv2.error) as error:
        parser.exit(1, f"Detection failed: {error}\n"
                    "Check the input file, model locations in models/README.md, and requirements.txt. "
                    "Use --no-plates to check the helmet/vehicle pipeline without OCR.\n")


def _run_detection(args, config, source):
    print("Loading models ...")
    detector = TrafficDetector(enable_plates=not args.no_plates, use_indian_ocr=args.indian_ocr, config=config)

    if source.suffix.lower() in IMAGE_EXTENSIONS:
        output_path, report = analyze_image(source, detector, output_folder=args.output_dir)
    else:
        last_printed = [-10]   # a list so the inner function can change it

        def show_progress(fraction):
            percent = int(fraction * 100)
            if percent >= last_printed[0] + 10:     # print every 10 %
                print(f"Processing ... {percent} %", flush=True)
                last_printed[0] = percent

        output_path, report = analyze_video(source, detector, frame_step=args.frame_step,
                                            max_seconds=args.max_seconds,
                                            output_folder=args.output_dir,
                                            progress_callback=show_progress)

    saved_files = report.save(args.results_dir)
    print()
    print(format_summary_as_text(report.summary()))
    print()
    print(f"Annotated output : {output_path}")
    print(f"Summary (JSON)   : {saved_files['summary_json']}")
    print(f"Detections (CSV) : {saved_files['detections_csv']}")
    print(f"Head assessments : {saved_files['heads_csv']}")
    if not args.no_plates:
        print(f"Plate readings   : {saved_files['plates_csv']}")


if __name__ == "__main__":
    main()
