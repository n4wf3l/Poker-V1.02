"""
Test end-to-end: detect ALL cards on each of the 9 tables from a real screenshot.
- Community cards (board): full template matching (COLOR)
- Hero cards (player's hand): half-template matching (handles overlap)
"""

import cv2
import numpy as np
from pathlib import Path

from src.card_recognition import CardRecognizer
from src.hero_card_detector import HeroCardDetector

SCREENSHOT = Path("assets/tablings/9_tabling.png")
DEBUG_DIR = Path("debug/9tabling_test")

# Suit display (ASCII safe for Windows console)
SUIT_DISPLAY = {"hearts": "R", "diamonds": "BL", "clubs": "G", "spades": "B"}


def split_into_tables(image: np.ndarray, rows: int = 3, cols: int = 3) -> list[np.ndarray]:
    h, w = image.shape[:2]
    table_h, table_w = h // rows, w // cols
    tables = []
    for r in range(rows):
        for c in range(cols):
            tables.append(image[r * table_h : (r + 1) * table_h,
                                c * table_w : (c + 1) * table_w].copy())
    return tables


def main():
    img = cv2.imread(str(SCREENSHOT))
    if img is None:
        print(f"Cannot load {SCREENSHOT}")
        return

    print(f"Screenshot: {img.shape[1]}x{img.shape[0]}")
    tables = split_into_tables(img)

    # Init detectors
    board_recognizer = CardRecognizer(confidence_threshold=0.72)
    hero_detector = HeroCardDetector(confidence_threshold=0.72)

    print(f"Board templates: {len(board_recognizer._templates)}")
    print(f"Hero half-templates: {len(hero_detector._half_templates)}")
    print()

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    for i, table_img in enumerate(tables):
        table_num = i + 1
        h, w = table_img.shape[:2]

        # --- Board cards (upper 65% of table — excludes hero zone at bottom) ---
        board_zone = table_img[:int(h * 0.62), :]
        board_cards = board_recognizer.recognize_cards(board_zone, max_cards=5)

        # --- Hero cards (bottom region, half-template) ---
        hero_cards = hero_detector.detect_hero_cards(table_img)

        # Format output
        board_str = ", ".join(
            f"{c.rank}{SUIT_DISPLAY.get(c.suit, '?')}({c.confidence:.2f})"
            for c in board_cards
        ) or "---"

        hero_str = ", ".join(
            f"{c['rank']}{c['color']}({c['confidence']:.2f})"
            for c in hero_cards
        ) or "---"

        print(f"TABLE {table_num}:")
        print(f"  Board:  {board_str}")
        print(f"  Hero:   {hero_str}")
        print()

        # Save debug image
        debug_img = table_img.copy()

        # Draw board detections (green)
        for card in board_cards:
            x, y, bw, bh = card.bbox
            cv2.rectangle(debug_img, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            label = f"{card.rank}{SUIT_DISPLAY.get(card.suit, '?')}"
            cv2.putText(debug_img, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw hero detections (red)
        for card in hero_cards:
            x, y, bw, bh = card["bbox"]
            cv2.rectangle(debug_img, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            label = f"{card['rank']}{card['color']}"
            cv2.putText(debug_img, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cv2.imwrite(str(DEBUG_DIR / f"table_{table_num}_full.png"), debug_img)

    print(f"Debug images saved to {DEBUG_DIR}/")


if __name__ == "__main__":
    main()
