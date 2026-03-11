"""
Table analyzer - crops regions from a single table image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.table_layout import (
    COMMUNITY_CARDS_REGION,
    HOLE_CARDS_REGION,
    POT_REGION,
    STACK_REGION,
    BET_REGION,
    crop_region,
    draw_debug_regions,
    DEBUG_REGIONS_DIR,
)


def analyze_table(
    table_image: np.ndarray,
    debug: bool = False,
    debug_prefix: str = "table",
) -> dict[str, np.ndarray]:
    """
    Crop all regions from a table image.

    Returns:
        dict with keys: community_cards_img, hole_cards_img, pot_img, stack_img, bet_img
    """
    result = {
        "community_cards_img": crop_region(table_image, COMMUNITY_CARDS_REGION),
        "hole_cards_img": crop_region(table_image, HOLE_CARDS_REGION),
        "pot_img": crop_region(table_image, POT_REGION),
        "stack_img": crop_region(table_image, STACK_REGION),
        "bet_img": crop_region(table_image, BET_REGION),
    }

    if debug:
        DEBUG_REGIONS_DIR.mkdir(parents=True, exist_ok=True)
        draw_debug_regions(table_image, f"{debug_prefix}_regions.png")
        for name, img in result.items():
            name_clean = name.replace("_img", "")
            out_path = DEBUG_REGIONS_DIR / f"{debug_prefix}_{name_clean}.png"
            cv2.imwrite(str(out_path), img)

    return result
