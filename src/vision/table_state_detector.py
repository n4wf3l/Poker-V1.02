"""
Table state detector - determines current table state from visual cues.
States: WAITING, SPINNING, CARDS_VISIBLE, RESULT
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# Import table analyzer for region cropping
from .table_analyzer import analyze_table
from .card_detector import detect_community_cards


def _detect_spinning_wheel(image: np.ndarray) -> bool:
    """
    Simple spinning wheel detection: look for circular motion blur or
    high-frequency edges in center region.
    """
    h, w = image.shape[:2]
    center = image[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    if center.size == 0:
        return False
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY) if len(center.shape) == 3 else center
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.mean(edges) / 255.0
    # Spinning wheel often has high edge density
    return edge_density > 0.15


def _has_cards_in_region(image: np.ndarray, threshold: float = 0.6) -> bool:
    """
    Heuristic: community cards region has cards if we detect 1+ cards.
    """
    cards = detect_community_cards(image, threshold=threshold)
    return len(cards) > 0


def detect_table_state(
    table_image: np.ndarray,
    use_card_detection: bool = True,
) -> str:
    """
    Detect table state from image.

    Logic:
    - If community cards region contains cards -> CARDS_VISIBLE
    - If spinning wheel detected -> SPINNING
    - Otherwise -> WAITING

    RESULT could be added later (e.g., showdown screen).
    """
    regions = analyze_table(table_image, debug=False)
    community_img = regions["community_cards_img"]

    if _detect_spinning_wheel(table_image):
        return "SPINNING"

    if use_card_detection and _has_cards_in_region(community_img):
        return "CARDS_VISIBLE"

    return "WAITING"
