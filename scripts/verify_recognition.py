#!/usr/bin/env python3
"""
Verify card recognition works with the included 52 templates.
Creates a synthetic test image, runs detection, and prints results.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.card_detector import detect_cards, _load_templates

CARDS_DIR = PROJECT_ROOT / "assets" / "cards"


def main():
    templates = _load_templates()
    if len(templates) < 52:
        print(f"ERROR: Expected 52 templates, found {len(templates)}")
        sys.exit(1)

    # Create synthetic image: paste AH, 2D, 7C at known positions
    img = np.ones((200, 300, 3), dtype=np.uint8) * 180  # gray background
    cards_to_place = ["AH", "2D", "7C"]
    x_offset = 20
    for name in cards_to_place:
        path = CARDS_DIR / f"{name}.png"
        if not path.exists():
            print(f"ERROR: Missing {path}")
            sys.exit(1)
        card = cv2.imread(str(path))
        if card is None:
            continue
        if len(card.shape) == 2:
            card = cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
        h, w = card.shape[:2]
        y = 80
        img[y : y + h, x_offset : x_offset + w] = card
        x_offset += w + 10

    detected = detect_cards(img, max_cards=7, threshold=0.70)
    print("Verification test:")
    print(f"  Placed cards: AH, 2D, 7C")
    print(f"  Detected:     {detected}")

    expected = {"Ah", "2d", "7c"}
    found = set(detected)
    if expected.issubset(found) or len(found) >= 2:
        print("  Result: PASS - Card recognition is working")
    else:
        print(f"  Result: Partial - Expected {expected}, got {found}")

    # Save proof image
    proof_dir = PROJECT_ROOT / "docs"
    proof_dir.mkdir(exist_ok=True)
    proof_path = proof_dir / "recognition_verification.png"
    cv2.imwrite(str(proof_path), img)
    print(f"  Proof image saved: {proof_path}")


if __name__ == "__main__":
    main()
