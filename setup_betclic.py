#!/usr/bin/env python3
"""
One-command setup for Betclic poker card templates.

Usage:
    python setup_betclic.py [video_path]
    python setup_betclic.py video_input/betclic.mp4
    python setup_betclic.py  # Uses video_input/*.mp4 or video_input/*.mkv

Flow:
1. Extract frames from your Betclic gameplay video
2. Extract card candidates from frames
3. Launch interactive labeling (you type AS, KH, 7D, etc.)
4. Templates saved to assets/cards/ - ready for detection
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VIDEO_INPUT_DIR = PROJECT_ROOT / "video_input"
TRAINING_FRAMES_DIR = PROJECT_ROOT / "training_frames"


def find_video(path: Path | None) -> Path:
    """Resolve video path. Prefer video_input/ if no path given."""
    if path and path.exists():
        return path
    if path:
        alt = VIDEO_INPUT_DIR / path.name
        if alt.exists():
            return alt
    # Default: first video in video_input/
    for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov"):
        for p in VIDEO_INPUT_DIR.glob(ext):
            return p
    raise FileNotFoundError(
        f"No video found. Place your Betclic recording in {VIDEO_INPUT_DIR}\n"
        "  e.g. video_input/betclic_gameplay.mp4"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Setup Betclic card templates from gameplay video"
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help="Video file (default: first file in video_input/)",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip frame extraction (use existing training_frames/)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Extract frame every N seconds (default: 0.5)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit frames to process (0 = all)",
    )
    parser.add_argument(
        "--all-slots",
        action="store_true",
        help="Extract all card slots (ignore empty-slot filter)",
    )
    args = parser.parse_args()

    video_path = None
    if args.video:
        video_path = Path(args.video)

    print("=" * 60)
    print("Betclic Card Template Setup")
    print("=" * 60)

    if not args.skip_extract:
        try:
            video_path = find_video(video_path)
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)

        print(f"\n1. Extracting frames from: {video_path.name}")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "extract_frames.py"),
            str(video_path),
            "-i", str(args.interval),
        ]
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if result.returncode != 0:
            print("Frame extraction failed.", file=sys.stderr)
            sys.exit(1)
    else:
        frame_count = len(list(TRAINING_FRAMES_DIR.glob("*.png"))) + len(list(TRAINING_FRAMES_DIR.glob("*.jpg")))
        if frame_count == 0:
            print(f"No frames in {TRAINING_FRAMES_DIR}. Run without --skip-extract.", file=sys.stderr)
            sys.exit(1)
        print(f"\n1. Using existing frames in {TRAINING_FRAMES_DIR}")

    print("\n2. Extracting and labeling card candidates...")
    print("   When the window opens:")
    print("   - Press any key to see each candidate")
    print("   - Type card name (e.g. AS, KH, 7D, TC) and Enter")
    print("   - Type 's' to skip, 'q' to quit")
    print()

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "generate_card_templates.py"),
    ]
    if args.limit > 0:
        cmd.extend(["--limit", str(args.limit)])
    if args.all_slots:
        cmd.append("--all-slots")

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        sys.exit(1)

    # Sync to card_templates for CardRecognizer
    sync_script = PROJECT_ROOT / "scripts" / "sync_card_templates.py"
    if sync_script.exists():
        subprocess.run([sys.executable, str(sync_script)], cwd=str(PROJECT_ROOT), check=False)

    print("\n3. Done. Templates saved to assets/cards/")
    print("   Test with: python scripts/verify_recognition.py")
    print("   Or: python test_vision_engine.py training_frames/frame_0001.png --debug")


if __name__ == "__main__":
    main()
