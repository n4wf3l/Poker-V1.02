"""
Utility script to help extract card templates from a poker table screenshot.

Usage:
    python scripts/extract_cards.py path/to/screenshot.png

Place the output in assets/card_templates/
"""

import argparse
import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np


def detect_card_regions(image: np.ndarray, min_area: int = 2000) -> list[tuple[int, int, int, int]]:
    """Detect potential card regions using contour detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cards = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / h if h > 0 else 0
        if 0.6 <= aspect <= 0.9:  # Card-like aspect ratio
            cards.append((x, y, w, h))
    return cards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str, help="Path to poker table screenshot")
    parser.add_argument("-o", "--output", type=str, default="assets/card_templates", help="Output directory")
    parser.add_argument("--preview", action="store_true", help="Show preview of detected cards")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: Could not load image {args.image}")
        sys.exit(1)

    regions = detect_card_regions(img)
    print(f"Detected {len(regions)} potential card regions")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (x, y, w, h) in enumerate(regions):
        crop = img[y:y+h, x:x+w]
        out_path = out_dir / f"card_{i:02d}.png"
        cv2.imwrite(str(out_path), crop)
        print(f"  Saved {out_path}")

    if args.preview and regions:
        preview = img.copy()
        for x, y, w, h in regions:
            cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.imshow("Detected cards", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
