#!/usr/bin/env python3
"""
Sync assets/cards/ to assets/card_templates/ for CardRecognizer.
Copies all card images and adds 10c, 10d, 10h, 10s aliases (T -> 10).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"
TEMPLATES_DIR = PROJECT_ROOT / "assets" / "card_templates"

T_TO_10 = {"TC": "10C", "TD": "10D", "TH": "10H", "TS": "10S"}


def main() -> None:
    import shutil

    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in CARDS_DIR.glob("*.png"):
        dest = TEMPLATES_DIR / p.name
        shutil.copy2(p, dest)
        count += 1
    # Add 10x aliases for CardRecognizer (expects 10 not T)
    for t_name, ten_name in T_TO_10.items():
        src = CARDS_DIR / f"{t_name}.png"
        if src.exists():
            dest = TEMPLATES_DIR / f"{ten_name}.png"
            shutil.copy2(src, dest)
            count += 1
    print(f"Synced {count} templates to {TEMPLATES_DIR}")


if __name__ == "__main__":
    main()
