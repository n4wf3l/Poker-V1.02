"""
Fixed region definitions for a single table image (640x360).
All regions are (x, y, width, height).
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Table dimensions
TABLE_WIDTH = 640
TABLE_HEIGHT = 360

# Region definitions (x, y, width, height)
# Layout assumes typical poker table: community cards center, hole cards bottom, pot center

COMMUNITY_CARDS_REGION = (180, 120, 300, 120)   # Board cards - larger to capture rank+suit corners
HOLE_CARDS_REGION = (260, 240, 120, 80)        # Bottom center (player's cards)
POT_REGION = (270, 60, 120, 50)                # Center-top (pot display)
STACK_REGION = (280, 300, 120, 40)             # Above hole cards (player stack)
BET_REGION = (260, 200, 140, 60)               # Between pot and hole cards (current bet)

# All regions for iteration
ALL_REGIONS: dict[str, tuple[int, int, int, int]] = {
    "community_cards": COMMUNITY_CARDS_REGION,
    "hole_cards": HOLE_CARDS_REGION,
    "pot": POT_REGION,
    "stack": STACK_REGION,
    "bet": BET_REGION,
}

# Debug output directory
DEBUG_REGIONS_DIR = Path(__file__).resolve().parent.parent / "debug" / "regions"


def get_region(name: str) -> tuple[int, int, int, int]:
    """Get region by name."""
    return ALL_REGIONS.get(name, (0, 0, 0, 0))


def crop_region(image: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    """Crop image to region (x, y, width, height)."""
    x, y, w, h = region
    h_img, w_img = image.shape[:2]
    # Clamp to image bounds
    x1 = max(0, min(x, w_img - 1))
    y1 = max(0, min(y, h_img - 1))
    x2 = max(x1 + 1, min(x + w, w_img))
    y2 = max(y1 + 1, min(y + h, h_img))
    return image[y1:y2, x1:x2].copy()


def draw_debug_regions(image: np.ndarray, output_name: str = "table_regions.png") -> np.ndarray:
    """
    Draw rectangles around all regions and save to debug/regions/.
    Returns the overlay image.
    """
    overlay = image.copy()
    colors = {
        "community_cards": (0, 255, 0),    # Green
        "hole_cards": (255, 0, 0),         # Blue
        "pot": (0, 255, 255),              # Yellow
        "stack": (255, 0, 255),            # Magenta
        "bet": (255, 255, 0),              # Cyan
    }
    for name, region in ALL_REGIONS.items():
        x, y, w, h = region
        color = colors.get(name, (128, 128, 128))
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            overlay, name.replace("_", " "), (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )
    DEBUG_REGIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEBUG_REGIONS_DIR / output_name
    cv2.imwrite(str(out_path), overlay)
    return overlay
