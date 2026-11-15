"""
extract_frames.py - save evenly spaced frames from a video so they can be
labelled by hand (for example on https://www.makesense.ai, export "YOLO").

Usage:
    python evaluation/extract_frames.py input/saigon_traffic.webm --count 40

Frames are saved to evaluation/test_set/images/. Put the label .txt files you
export from the labelling tool into evaluation/test_set/labels/.
"""

import argparse
from pathlib import Path

import cv2


def extract_frames(video_path: Path, output_folder: Path, count: int) -> int:
    if count <= 0:
        raise ValueError("Frame count must be a positive integer")
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    try:
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError(f"Video does not report a usable frame count: {video_path}")
        output_folder.mkdir(parents=True, exist_ok=True)
        # Sample at the midpoint of each segment; some codecs overstate the last frame.
        number_to_save = min(count, total_frames)
        frame_numbers = [int((i + 0.5) * total_frames / number_to_save)
                         for i in range(number_to_save)]
        saved = 0
        for frame_number in frame_numbers:
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            success, frame = video.read()
            if not success:
                raise ValueError(f"Could not read frame {frame_number} from {video_path}")
            output_path = output_folder / f"{video_path.stem}_{frame_number:05d}.jpg"
            if not cv2.imwrite(str(output_path), frame):
                raise OSError(f"Could not write frame: {output_path}")
            saved += 1
        return saved
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--count", type=int, default=40, help="number of frames to save")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "test_set" / "images")
    args = parser.parse_args()
    number_saved = extract_frames(args.video, args.output, args.count)
    print(f"Saved {number_saved} frames to {args.output}")
