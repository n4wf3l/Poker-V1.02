#!/usr/bin/env python3
"""
Fetch full 52-card deck from ntkhang03/poker-cards (CC0/public domain).
Downloads, renames to AH.png/2D.png/etc., resizes to 40x40 for card_detector.
"""
import re
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
    import requests
except ImportError:
    print("Install: pip install opencv-python requests")
    sys.exit(1)

CARDS_DIR = Path(__file__).resolve().parent.parent / "assets" / "cards"
BASE_URL = "https://raw.githubusercontent.com/ntkhang03/poker-cards/main/cards"
SIZE = 40

# Map repo filenames -> our format (AH.png, 2D.png, TC.png, etc.)
RANK_MAP = {
    "ace": "A", "2": "2", "3": "3", "4": "4", "5": "5", "6": "6",
    "7": "7", "8": "8", "9": "9", "10": "T", "jack": "J", "queen": "Q", "king": "K",
}
SUIT_MAP = {"clubs": "C", "diamonds": "D", "hearts": "H", "spades": "S"}


def parse_filename(name: str) -> str | None:
    """e.g. 'ace_of_hearts.png' -> 'AH', '10_of_clubs.png' -> 'TC'"""
    m = re.match(r"(.+)_of_(.+)\.png", name, re.I)
    if not m:
        return None
    rank_str, suit_str = m.group(1).lower(), m.group(2).lower()
    rank = RANK_MAP.get(rank_str)
    suit = SUIT_MAP.get(suit_str)
    if rank and suit:
        return f"{rank}{suit}"
    return None


def main():
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    r = requests.get("https://api.github.com/repos/ntkhang03/poker-cards/contents/cards", timeout=30)
    r.raise_for_status()
    files = r.json()
    count = 0
    for item in files:
        if item.get("type") != "file" or not item.get("name", "").endswith(".png"):
            continue
        our_name = parse_filename(item["name"])
        if not our_name:
            continue
        url = item.get("download_url")
        if not url:
            continue
        out_path = CARDS_DIR / f"{our_name}.png"
        try:
            img_r = requests.get(url, timeout=30)
            img_r.raise_for_status()
            arr = np.frombuffer(img_r.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_path), resized)
            count += 1
            print(f"  {item['name']} -> {our_name}.png")
        except Exception as e:
            print(f"  Skip {item['name']}: {e}")
    print(f"Fetched {count} new cards. Total in {CARDS_DIR}: {len(list(CARDS_DIR.glob('*.png')))}")


if __name__ == "__main__":
    main()
