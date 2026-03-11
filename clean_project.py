"""
Clean poker vision project: remove unused debug data and invalid card templates.
"""

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEBUG_CANDIDATES_DIR = PROJECT_ROOT / "debug" / "card_candidates"
DEBUG_DETECTION_DIR = PROJECT_ROOT / "debug" / "card_detection"
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"


def main() -> None:
    removed_templates = 0
    removed_folders = False

    # Delete card_*.png from assets/cards/
    if CARDS_DIR.exists():
        for f in CARDS_DIR.glob("card_*.png"):
            f.unlink()
            removed_templates += 1

    # Delete debug/card_candidates/
    if DEBUG_CANDIDATES_DIR.exists():
        shutil.rmtree(DEBUG_CANDIDATES_DIR)
        removed_folders = True

    # Delete debug/card_detection/
    if DEBUG_DETECTION_DIR.exists():
        shutil.rmtree(DEBUG_DETECTION_DIR)
        removed_folders = True

    if removed_templates > 0:
        print(f"Removed {removed_templates} invalid card templates")
    if removed_folders:
        print("Removed debug card candidate folders")
    print("Project cleanup complete.")


if __name__ == "__main__":
    main()
