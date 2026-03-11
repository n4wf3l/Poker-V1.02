"""
Import cropped card images into assets/cards/, rename per poker conventions, resize to 40x40.
"""

from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"

# Source directory - Cursor workspace assets
SOURCE_DIR = Path(r"C:\Users\DELL\.cursor\projects\c-Users-DELL-Desktop-poker-app-client\assets")

# Source filename suffix (files are *images_image-XXX.png) -> target name
CARD_MAPPING = [
    ("image-ccd201ef-cffa-442d-9fce-b91793996a79.png", "AH.png"),   # Ace Hearts
    ("image-3837a99f-cea8-4501-bd9b-ff1d9bd89a34.png", "5H.png"),   # Five Hearts
    ("image-6b602601-5e66-4142-9329-8d321c3b2527.png", "2D.png"),   # Two Diamonds
    ("image-ea17b6ff-ce67-4f0c-b51f-5116cd17f3ec.png", "5D.png"),   # Five Diamonds
    ("image-fc7c5eb6-401a-4e5a-84a9-86b45385c687.png", "TD.png"),   # Ten Diamonds
]

SIZE = 40


def find_source_file(suffix: str) -> Path | None:
    """Find source file by suffix (e.g. image-xxx.png)."""
    for p in SOURCE_DIR.rglob("*"):
        if p.name.endswith(suffix) or suffix in p.name:
            return p
    return None


def main() -> None:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    for src_suffix, dest_name in CARD_MAPPING:
        src_path = find_source_file(src_suffix)
        if src_path is None:
            # Try direct path
            for p in SOURCE_DIR.glob(f"*{src_suffix}"):
                src_path = p
                break
        if src_path is None or not src_path.exists():
            print(f"  Skip (not found): {src_suffix}")
            continue
        img = cv2.imread(str(src_path))
        if img is None:
            print(f"  Skip (cannot read): {src_path.name}")
            continue
        resized = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        dest_path = CARDS_DIR / dest_name
        cv2.imwrite(str(dest_path), resized)
        print(f"  Saved {dest_name}")

    print("\nTemplates in assets/cards/:")
    for f in sorted(CARDS_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
