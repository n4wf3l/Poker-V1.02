"""
Extract frames from poker gameplay video for training the vision engine.

Usage:
    python extract_frames.py [video_path]
    python extract_frames.py  # Uses default: assets/2026-03-04 06-13-56.mkv

Output frames are used for:
- Cropping card templates
- Detecting table regions
- Defining OCR areas
- Training recognition models
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
VIDEO_INPUT_DIR = PROJECT_ROOT / "video_input"
TRAINING_FRAMES_DIR = PROJECT_ROOT / "training_frames"

# Frame extraction interval (seconds)
EXTRACT_INTERVAL = 0.5

# Duplicate detection: mean absolute difference threshold (lower = stricter)
DUPLICATE_THRESHOLD = 5.0

# Resize for comparison (faster duplicate check on long videos)
COMPARE_SIZE = (160, 90)


def compute_frame_difference(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """Compute mean absolute difference between two frames (grayscale, resized)."""
    if frame1 is None or frame2 is None:
        return float("inf")
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    small1 = cv2.resize(gray1, COMPARE_SIZE, interpolation=cv2.INTER_AREA)
    small2 = cv2.resize(gray2, COMPARE_SIZE, interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(small1, small2)
    return float(np.mean(diff))


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval_sec: float = EXTRACT_INTERVAL,
    duplicate_threshold: float = DUPLICATE_THRESHOLD,
) -> int:
    """
    Extract frames from video at regular intervals, skipping duplicates.

    Returns:
        Number of frames saved.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    frame_interval = max(1, int(fps * interval_sec))
    saved_count = 0
    prev_frame = None
    frame_index = 0
    last_saved_time = -interval_sec - 0.01

    print(f"Video: {video_path.name}")
    print(f"  FPS: {fps:.1f}, Duration: {duration_sec:.1f}s, Total frames: {total_frames}")
    print(f"  Interval: {interval_sec}s (~{frame_interval} frames)")
    print(f"  Output: {output_dir}")
    print()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_sec = frame_index / fps if fps > 0 else 0

        # Extract at interval
        if timestamp_sec - last_saved_time >= interval_sec:
            is_duplicate = False
            if prev_frame is not None:
                diff = compute_frame_difference(prev_frame, frame)
                is_duplicate = diff < duplicate_threshold

            if not is_duplicate:
                saved_count += 1
                filename = f"frame_{saved_count:04d}.png"
                out_path = output_dir / filename
                cv2.imwrite(str(out_path), frame)
                last_saved_time = timestamp_sec
                prev_frame = frame.copy()
                print(f"  [{timestamp_sec:6.1f}s] Saved {filename} (total: {saved_count})")
            else:
                last_saved_time = timestamp_sec
                prev_frame = frame.copy()

        frame_index += 1
        if frame_index % 500 == 0 and frame_index > 0:
            progress = 100 * frame_index / total_frames if total_frames > 0 else 0
            print(f"  ... progress: {frame_index}/{total_frames} ({progress:.1f}%)")

    cap.release()
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract training frames from poker gameplay video"
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Video file path (default: assets/2026-03-04 06-13-56.mkv)",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=TRAINING_FRAMES_DIR,
        help=f"Output directory (default: {TRAINING_FRAMES_DIR})",
    )
    parser.add_argument(
        "-i", "--interval",
        type=float,
        default=EXTRACT_INTERVAL,
        help=f"Extract frame every N seconds (default: {EXTRACT_INTERVAL})",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=DUPLICATE_THRESHOLD,
        help=f"Duplicate detection threshold (default: {DUPLICATE_THRESHOLD})",
    )
    args = parser.parse_args()

    # Resolve video path
    if args.video:
        video_path = Path(args.video)
        if not video_path.exists():
            video_path = VIDEO_INPUT_DIR / video_path.name
    else:
        # Default: first video in video_input/
        video_path = None
        for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov"):
            for p in VIDEO_INPUT_DIR.glob(ext):
                video_path = p
                break
            if video_path:
                break
        if not video_path or not video_path.exists():
            video_path = PROJECT_ROOT / "assets" / "2026-03-04 06-13-56.mkv"
        if not video_path.exists():
            video_path = VIDEO_INPUT_DIR / "poker_video.mp4"

    if not video_path.exists():
        print(f"Error: Video not found.", file=sys.stderr)
        print(f"  Place your Betclic recording in {VIDEO_INPUT_DIR}/", file=sys.stderr)
        print("  e.g. video_input/betclic_gameplay.mp4", file=sys.stderr)
        print("  Or pass path: python extract_frames.py path/to/video.mp4", file=sys.stderr)
        sys.exit(1)

    try:
        count = extract_frames(
            video_path=video_path,
            output_dir=args.output,
            interval_sec=args.interval,
            duplicate_threshold=args.threshold,
        )
        print()
        print(f"Done. Saved {count} frames to {args.output}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
