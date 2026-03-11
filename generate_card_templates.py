"""
Extract card templates from poker gameplay frames for labeling.

Usage:
    python generate_card_templates.py
    python generate_card_templates.py --debug

Flow:
1. Load frames from training_frames/
2. Split each frame into 9 tables, crop community card regions
3. Split community region into 5 card slots
4. Extract top-left (rank+suit) of each card, resize to 40x40
5. Save candidates to debug/card_candidates/
6. Display each candidate for user to label (AS, KH, 7D, TC)
7. Save labeled templates to assets/cards/
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.table_layout import COMMUNITY_CARDS_REGION, crop_region

TRAINING_FRAMES_DIR = PROJECT_ROOT / "training_frames"
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"
CARD_CANDIDATES_DIR = PROJECT_ROOT / "debug" / "card_candidates"
CARD_DETECTION_DEBUG_DIR = PROJECT_ROOT / "debug" / "card_detection"

FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
GRID_COLS = 3
GRID_ROWS = 3
TABLE_WIDTH = 640
TABLE_HEIGHT = 360
CARD_SLOTS = 5
TEMPLATE_SIZE = 40

# Minimum variance to consider a slot as having a card (not blank)
MIN_CARD_VARIANCE = 50


def get_table_images(frame: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Split frame into 9 table images. Returns [(table_id, image), ...]."""
    h, w = frame.shape[:2]
    if w != FRAME_WIDTH or h != FRAME_HEIGHT:
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    cell_w = FRAME_WIDTH // GRID_COLS
    cell_h = FRAME_HEIGHT // GRID_ROWS
    tables = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            tid = row * GRID_COLS + col + 1
            x, y = col * cell_w, row * cell_h
            crop = frame[y : y + cell_h, x : x + cell_w]
            if crop.shape[0] != TABLE_HEIGHT or crop.shape[1] != TABLE_WIDTH:
                crop = cv2.resize(crop, (TABLE_WIDTH, TABLE_HEIGHT))
            tables.append((tid, crop))
    return tables


def get_card_slots(community_region: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Split community cards region into 5 card slots.
    Returns list of (x, y, w, h) relative to community region.
    """
    h, w = community_region.shape[:2]
    slot_w = w // CARD_SLOTS
    slots = []
    for i in range(CARD_SLOTS):
        x = i * slot_w
        slots.append((x, 0, slot_w, h))
    return slots


def has_card_content(region_img: np.ndarray, min_variance: float = MIN_CARD_VARIANCE) -> bool:
    """Heuristic: region has a card if it has sufficient variance (not blank)."""
    if region_img.size == 0:
        return False
    gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY) if len(region_img.shape) == 3 else region_img
    return float(np.var(gray)) >= min_variance


def extract_card_corner(slot_img: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """
    Crop top-left corner (rank + suit area) and resize to fixed size.
    """
    h, w = slot_img.shape[:2]
    # Take top-left square or rectangle, max size x size
    crop_w = min(size, w)
    crop_h = min(size, h)
    corner = slot_img[:crop_h, :crop_w]
    if corner.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    resized = cv2.resize(corner, (size, size), interpolation=cv2.INTER_AREA)
    return resized


def extract_candidates_from_frame(
    frame: np.ndarray,
    frame_name: str,
    debug: bool = False,
    extract_all_slots: bool = False,
) -> list[np.ndarray]:
    """
    Extract card candidates from one frame.
    Returns list of 40x40 grayscale images.
    """
    candidates = []
    tables = get_table_images(frame)

    for table_id, table_img in tables:
        community_img = crop_region(table_img, COMMUNITY_CARDS_REGION)
        slots = get_card_slots(community_img)

        if debug:
            debug_img = table_img.copy()
            cx, cy, cw, ch = COMMUNITY_CARDS_REGION
            cv2.rectangle(debug_img, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)

        for slot_idx, (sx, sy, sw, sh) in enumerate(slots):
            slot_img = community_img[sy : sy + sh, sx : sx + sw]
            if not extract_all_slots and not has_card_content(slot_img):
                continue
            corner = extract_card_corner(slot_img)
            gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if len(corner.shape) == 3 else corner
            candidates.append(gray)

            if debug:
                abs_x = cx + sx
                abs_y = cy + sy
                cv2.rectangle(debug_img, (abs_x, abs_y), (abs_x + sw, abs_y + sh), (0, 255, 255), 1)
                cv2.putText(
                    debug_img, f"slot{slot_idx}",
                    (abs_x, abs_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1,
                )

        if debug:
            CARD_DETECTION_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            out_path = CARD_DETECTION_DEBUG_DIR / f"{frame_name}_table{table_id}_regions.png"
            cv2.imwrite(str(out_path), debug_img)

    return candidates


def normalize_label(label: str) -> str:
    """Normalize label to format: AS, KH, 7D, TC (rank + suit uppercase)."""
    label = label.strip().upper()
    if len(label) >= 2:
        suit = label[-1]
        rank = label[:-1]
        if rank == "10":
            rank = "T"
        return f"{rank}{suit}"
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and label card templates")
    parser.add_argument("--debug", action="store_true", help="Save debug images to debug/card_detection/")
    parser.add_argument("--skip-labeling", action="store_true", help="Only extract candidates, skip interactive labeling")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames to process (0 = all)")
    parser.add_argument("--all-slots", action="store_true", help="Extract all 5 slots per table (ignore variance filter)")
    args = parser.parse_args()

    frame_files = sorted(TRAINING_FRAMES_DIR.glob("*.png")) + sorted(TRAINING_FRAMES_DIR.glob("*.jpg"))
    if args.limit > 0:
        frame_files = frame_files[: args.limit]
    if not frame_files:
        print(f"No frames found in {TRAINING_FRAMES_DIR}", flush=True)
        sys.exit(1)

    print(f"Found {len(frame_files)} frames to process", flush=True)

    CARD_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    CARD_DETECTION_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    all_candidates: list[np.ndarray] = []
    candidate_count = 0

    for frame_path in frame_files:
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        frame_name = frame_path.stem
        print(f"Processing {frame_path.name}", flush=True)
        candidates = extract_candidates_from_frame(
            img, frame_name, debug=args.debug, extract_all_slots=args.all_slots
        )
        for c in candidates:
            candidate_count += 1
            out_path = CARD_CANDIDATES_DIR / f"candidate_{candidate_count:04d}.png"
            cv2.imwrite(str(out_path), c)
            all_candidates.append(c)
        print(f"  Extracted {len(candidates)} card candidates", flush=True)

    print(f"\nTotal: {len(all_candidates)} candidates in {CARD_CANDIDATES_DIR}", flush=True)

    if args.skip_labeling:
        print("Skipping labeling (--skip-labeling)")
        return

    if not all_candidates:
        print("No candidates to label.")
        return

    print("\n--- Labeling ---")
    print("Press any key to label. Type card (e.g. AS, KH, 7D, TC) and Enter.")
    print("Type 's' + Enter to skip. Type 'q' + Enter to quit.")
    print()

    for i, candidate in enumerate(all_candidates):
        path = CARD_CANDIDATES_DIR / f"candidate_{i + 1:04d}.png"
        if not path.exists():
            continue
        # Display enlarged for visibility
        display = cv2.resize(candidate, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Card Candidate - Press key to label", display)
        cv2.waitKey(0)

        try:
            label = input(f"Candidate {i + 1}/{len(all_candidates)}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nQuit.")
            break

        if label.upper() == "Q":
            print("Quit.")
            break
        if label.upper() == "S" or not label:
            continue

        label = normalize_label(label)
        out_path = CARDS_DIR / f"{label}.png"
        if out_path.exists():
            print(f"  Skip (exists): {out_path.name}")
            continue
        cv2.imwrite(str(out_path), candidate)
        print(f"  Saved {out_path.name}")

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
