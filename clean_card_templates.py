"""
Remove automatically generated card templates (card_*.png) that are not properly labeled.
Keeps only valid poker card names: AS.png, KH.png, 7D.png, TC.png, etc.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"

# Valid poker card names (52 cards)
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
VALID_CARDS = {f"{r}{s}" for r in RANKS for s in SUITS}


def is_valid_card_filename(name: str) -> bool:
    """Check if filename is a valid poker card (e.g. AS.png, KH.png)."""
    stem = Path(name).stem.upper()
    return stem in VALID_CARDS


def main() -> None:
    if not CARDS_DIR.exists():
        print(f"Directory not found: {CARDS_DIR}")
        return

    deleted = 0
    for path in CARDS_DIR.glob("card_*.png"):
        path.unlink()
        deleted += 1

    print(f"Deleted {deleted} invalid templates from {CARDS_DIR}.")


if __name__ == "__main__":
    main()
