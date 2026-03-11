"""
Test script for the vision engine pipeline.

Usage:
    python test_vision_engine.py [frame_path]
    python test_vision_engine.py  # Uses training_frames/frame_0027.png
    python test_vision_engine.py --debug  # Save debug images
"""

import argparse
import sys
from pathlib import Path

import cv2

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.vision_engine import process_frame

TRAINING_FRAMES_DIR = PROJECT_ROOT / "training_frames"


def main() -> None:
    parser = argparse.ArgumentParser(description="Test vision engine on a frame")
    parser.add_argument(
        "frame",
        nargs="?",
        default="frame_0027.png",
        help="Frame filename (default: frame_0027.png)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save debug images to debug/regions and debug/detections",
    )
    args = parser.parse_args()

    frame_path = Path(args.frame)
    if not frame_path.is_absolute() and not frame_path.exists():
        frame_path = TRAINING_FRAMES_DIR / frame_path.name
    if not frame_path.exists():
        print(f"Error: Frame not found: {frame_path}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(str(frame_path))
    if img is None:
        print(f"Error: Cannot load image: {frame_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Processing: {frame_path.name}")
    print("-" * 50)

    results = process_frame(img, debug=args.debug)

    for r in results:
        print(f"\nTable {r['table_id']}:")
        print(f"  State: {r['state']}")
        if r["hole_cards"]:
            print(f"  Hole Cards: {' '.join(r['hole_cards'])}")
        else:
            print(f"  Hole Cards: (none)")
        if r["board"]:
            print(f"  Board: {' '.join(r['board'])}")
        else:
            print(f"  Board: (none)")
        pot = r["pot"]
        print(f"  Pot: {pot if pot is not None else 'N/A'}")
        stack = r["stack"]
        print(f"  Stack: {stack if stack is not None else 'N/A'}")
        bet = r["bet"]
        print(f"  Bet: {bet if bet is not None else 'N/A'}")

    if args.debug:
        print("\nDebug images saved to debug/regions/ and debug/detections/")

    print("\nDone.")


if __name__ == "__main__":
    main()
