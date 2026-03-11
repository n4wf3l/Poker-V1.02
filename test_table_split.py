"""
Split a poker frame into a 3x3 grid of table regions for debugging.

Usage:
    python test_table_split.py [frame_path]
    python test_table_split.py  # Uses training_frames/frame_0027.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_FRAMES_DIR = PROJECT_ROOT / "training_frames"
DEBUG_TABLES_DIR = PROJECT_ROOT / "debug_tables"

FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
GRID_COLS = 3
GRID_ROWS = 3


def get_table_regions(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """
    Get (x, y, w, h) for each of 9 table regions in a 3x3 grid.
    """
    cell_w = width // GRID_COLS
    cell_h = height // GRID_ROWS
    regions = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = col * cell_w
            y = row * cell_h
            regions.append((x, y, cell_w, cell_h))
    return regions


def main() -> None:
    parser = argparse.ArgumentParser(description="Split frame into 3x3 table grid")
    parser.add_argument(
        "frame",
        nargs="?",
        default="frame_0027.png",
        help="Frame filename (default: frame_0027.png)",
    )
    args = parser.parse_args()

    # Resolve frame path
    frame_path = Path(args.frame)
    if not frame_path.is_absolute():
        if not frame_path.exists():
            frame_path = TRAINING_FRAMES_DIR / frame_path.name
    if not frame_path.exists():
        print(f"Error: Frame not found: {frame_path}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(str(frame_path))
    if img is None:
        print(f"Error: Cannot load image: {frame_path}", file=sys.stderr)
        sys.exit(1)

    h, w = img.shape[:2]
    # Use actual dimensions; user said "assume" 1920x1080 but we can resize if needed
    if w != FRAME_WIDTH or h != FRAME_HEIGHT:
        print(f"Note: Frame is {w}x{h}, resizing to {FRAME_WIDTH}x{FRAME_HEIGHT}")
        img = cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT))
        w, h = FRAME_WIDTH, FRAME_HEIGHT

    regions = get_table_regions(w, h)
    DEBUG_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    overlay = img.copy()

    for i, (x, y, cell_w, cell_h) in enumerate(regions, start=1):
        # Crop table
        crop = img[y : y + cell_h, x : x + cell_w]
        out_path = DEBUG_TABLES_DIR / f"table_{i}.png"
        cv2.imwrite(str(out_path), crop)
        print(f"Saved {out_path}")

        # Draw rectangle on overlay
        cv2.rectangle(overlay, (x, y), (x + cell_w, y + cell_h), (0, 255, 0), 2)
        cv2.putText(
            overlay, str(i), (x + 10, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
        )

    overlay_path = DEBUG_TABLES_DIR / "grid_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    print(f"Saved {overlay_path}")

    print("Done.")


if __name__ == "__main__":
    main()
