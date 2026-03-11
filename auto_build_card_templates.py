"""
Automatically extract and deduplicate card templates from poker gameplay frames.

Usage:
    python auto_build_card_templates.py
    python auto_build_card_templates.py --limit 50 --debug

Output: assets/cards/card_001.png, card_002.png, ...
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
TEMPLATE_SIZE = 80  # Large enough to clearly show rank + suit (Q♦, 5♥)

# Rank/suit corner: TOP-LEFT of card only - where Q♦, 5♥ etc. are displayed
# Slot ~40x90; rank+suit is in a small corner. Tune these if your client differs.
CORNER_X_RATIO = 0.03   # Skip card border (~1px)
CORNER_Y_RATIO = 0.04   # Skip card border (~4px)
CORNER_W_RATIO = 0.45   # Left 45% = ~18px (rank + suit width)
CORNER_H_RATIO = 0.35   # Top 35% = ~31px (rank + suit height)

MIN_CARD_VARIANCE = 50
# Mean absolute difference threshold: below this = duplicate (0-1 scale)
DUPLICATE_THRESHOLD = 0.05

# Card presence check: Canny edge sum below this = no cards (animations, waiting, etc.)
MIN_EDGE_SUM = 5000


def get_table_images(frame: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Split frame into 9 table images."""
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
    """Split community cards region into 5 equal slots."""
    h, w = community_region.shape[:2]
    slot_w = w // CARD_SLOTS
    return [(i * slot_w, 0, slot_w, h) for i in range(CARD_SLOTS)]


def community_region_has_cards(community_img: np.ndarray) -> bool:
    """
    Check if community cards region actually contains cards (not animations, waiting, etc.).
    Uses Canny edge detection: low edge count = no cards.
    """
    if community_img.size == 0:
        return False
    gray = cv2.cvtColor(community_img, cv2.COLOR_BGR2GRAY) if len(community_img.shape) == 3 else community_img
    edges = cv2.Canny(gray, 50, 150)
    return int(np.sum(edges)) >= MIN_EDGE_SUM


def has_card_content(region_img: np.ndarray) -> bool:
    """Heuristic: slot has a card if variance is above threshold."""
    if region_img.size == 0:
        return False
    gray = cv2.cvtColor(region_img, cv2.COLOR_BGR2GRAY) if len(region_img.shape) == 3 else region_img
    return float(np.var(gray)) >= MIN_CARD_VARIANCE


def _sharpen(gray: np.ndarray, strength: float = 1.4) -> np.ndarray:
    """Unsharp mask - sharpen rank/suit symbols for readability."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return np.clip(gray * strength - blurred * (strength - 1), 0, 255).astype(np.uint8)


def extract_and_preprocess(slot_img: np.ndarray, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """
    Crop ONLY the top-left rank+suit corner (Q♦, 5♥ area).
    Small focused crop, upscale with INTER_CUBIC, normalize, sharpen.
    """
    h, w = slot_img.shape[:2]
    corner_x = int(w * CORNER_X_RATIO)
    corner_y = int(h * CORNER_Y_RATIO)
    corner_w = max(8, int(w * CORNER_W_RATIO))  # Min 8px
    corner_h = max(8, int(h * CORNER_H_RATIO))  # Min 8px
    corner_w = min(corner_w, w - corner_x)
    corner_h = min(corner_h, h - corner_y)
    if corner_w <= 0 or corner_h <= 0:
        return np.zeros((size, size), dtype=np.uint8)
    corner = slot_img[corner_y : corner_y + corner_h, corner_x : corner_x + corner_w]
    if corner.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if len(corner.shape) == 3 else corner
    # Upscale with INTER_CUBIC for sharper symbols
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)
    # Normalize contrast so rank/suit stand out
    if resized.max() > resized.min():
        resized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
    # CLAHE for local contrast (helps text/symbols)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    resized = clahe.apply(resized)
    # Sharpen
    resized = _sharpen(resized, strength=1.4)
    return resized


def images_similar(img1: np.ndarray, img2: np.ndarray, threshold: float = DUPLICATE_THRESHOLD) -> bool:
    """
    True if images are similar (duplicate).
    Uses mean absolute difference on normalized [0,1] images.
    """
    if img1.shape != img2.shape:
        return False
    a = img1.astype(np.float32) / 255.0
    b = img2.astype(np.float32) / 255.0
    diff = np.mean(np.abs(a - b))
    return diff < threshold


def is_duplicate_of_any(candidate: np.ndarray, unique_list: list[np.ndarray]) -> bool:
    """Check if candidate is similar to any image in unique_list."""
    for u in unique_list:
        if images_similar(candidate, u):
            return True
    return False


def extract_candidates_from_frame(
    frame: np.ndarray,
    frame_name: str,
    debug: bool = False,
    extract_all_slots: bool = False,
) -> tuple[list[np.ndarray], bool]:
    """
    Extract card corner templates from one frame.
    Returns (candidates, frame_skipped). frame_skipped=True if no cards detected in any table.
    """
    candidates = []
    tables = get_table_images(frame)
    any_table_has_cards = False

    for table_id, table_img in tables:
        community_img = crop_region(table_img, COMMUNITY_CARDS_REGION)
        if not community_region_has_cards(community_img):
            continue
        any_table_has_cards = True
        slots = get_card_slots(community_img)

        if debug:
            debug_img = table_img.copy()
            cx, cy, cw, ch = COMMUNITY_CARDS_REGION
            cv2.rectangle(debug_img, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)

        for slot_idx, (sx, sy, sw, sh) in enumerate(slots):
            slot_img = community_img[sy : sy + sh, sx : sx + sw]
            if not extract_all_slots and not has_card_content(slot_img):
                continue
            template = extract_and_preprocess(slot_img)
            candidates.append(template)

            if debug:
                abs_x = cx + sx
                abs_y = cy + sy
                # Slot rectangle
                cv2.rectangle(debug_img, (abs_x, abs_y), (abs_x + sw, abs_y + sh), (0, 255, 255), 1)
                # Rank/suit corner crop box (proportional)
                corner_x_rel = int(sw * CORNER_X_RATIO)
                corner_y_rel = int(sh * CORNER_Y_RATIO)
                corner_w = int(sw * CORNER_W_RATIO)
                corner_h = int(sh * CORNER_H_RATIO)
                crop_x = abs_x + corner_x_rel
                crop_y = abs_y + corner_y_rel
                cv2.rectangle(
                    debug_img,
                    (crop_x, crop_y),
                    (crop_x + corner_w, crop_y + corner_h),
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    debug_img, f"slot{slot_idx}",
                    (abs_x, abs_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1,
                )

        if debug:
            CARD_DETECTION_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            out_path = CARD_DETECTION_DEBUG_DIR / f"{frame_name}_table{table_id}_regions.png"
            cv2.imwrite(str(out_path), debug_img)

    return candidates, not any_table_has_cards


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-extract and deduplicate card templates")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N frames (0 = all)")
    parser.add_argument("--debug", action="store_true", help="Save debug images to debug/card_detection/")
    parser.add_argument("--all-slots", action="store_true", help="Extract all 5 slots per table (ignore variance filter)")
    parser.add_argument("--crop-x", type=float, default=None, help="Override CORNER_X_RATIO (e.g. 0.0)")
    parser.add_argument("--crop-y", type=float, default=None, help="Override CORNER_Y_RATIO (e.g. 0.0)")
    parser.add_argument("--crop-w", type=float, default=None, help="Override CORNER_W_RATIO (e.g. 0.4)")
    parser.add_argument("--crop-h", type=float, default=None, help="Override CORNER_H_RATIO (e.g. 0.3)")
    args = parser.parse_args()

    # Apply crop overrides
    global CORNER_X_RATIO, CORNER_Y_RATIO, CORNER_W_RATIO, CORNER_H_RATIO
    if args.crop_x is not None:
        CORNER_X_RATIO = args.crop_x
    if args.crop_y is not None:
        CORNER_Y_RATIO = args.crop_y
    if args.crop_w is not None:
        CORNER_W_RATIO = args.crop_w
    if args.crop_h is not None:
        CORNER_H_RATIO = args.crop_h

    frame_files = sorted(TRAINING_FRAMES_DIR.glob("*.png")) + sorted(TRAINING_FRAMES_DIR.glob("*.jpg"))
    if args.limit > 0:
        frame_files = frame_files[: args.limit]
    if not frame_files:
        print(f"No frames found in {TRAINING_FRAMES_DIR}", flush=True)
        sys.exit(1)

    CARD_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    # Remove old/bad card templates before generating new ones
    old_files = list(CARDS_DIR.glob("card_*.png"))
    for f in old_files:
        f.unlink()
    if old_files:
        print(f"Removed {len(old_files)} old templates", flush=True)

    all_candidates: list[np.ndarray] = []
    total_extracted = 0

    for frame_path in frame_files:
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        frame_name = frame_path.stem
        candidates, frame_skipped = extract_candidates_from_frame(
            img, frame_name, debug=args.debug, extract_all_slots=args.all_slots
        )
        if frame_skipped:
            print(f"Skipping {frame_path.name} (no cards detected)", flush=True)
            continue
        print(f"Processing {frame_path.name}", flush=True)
        for c in candidates:
            out_path = CARD_CANDIDATES_DIR / f"candidate_{len(all_candidates) + 1:04d}.png"
            cv2.imwrite(str(out_path), c)
            all_candidates.append(c)
        total_extracted += len(candidates)
        print(f"  Extracted {len(candidates)} card templates", flush=True)

    # Deduplicate
    unique: list[np.ndarray] = []
    for c in all_candidates:
        if not is_duplicate_of_any(c, unique):
            unique.append(c)

    # Save unique templates to assets/cards/
    for i, template in enumerate(unique, start=1):
        out_path = CARDS_DIR / f"card_{i:03d}.png"
        cv2.imwrite(str(out_path), template)

    print(f"\nSaved {len(unique)} unique card templates to {CARDS_DIR}.", flush=True)


if __name__ == "__main__":
    main()
