"""
Card detector using OpenCV template matching.
Templates loaded from assets/cards/ in COLOR (BGR).

Template naming convention (Unibet Spin & Rush):
  R  = Red    (Hearts ♥)
  B  = Black  (Spades ♠)
  BL = Blue   (Diamonds ♦)
  G  = Green  (Clubs ♣)
  Files: AR.png, 2G.png, 10BL.png, KB.png, etc.

Ranks: A K Q J 10 9 8 7 6 5 4 3 2
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"

# Ranks and color-based suits
RANKS = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
COLORS = ["R", "B", "BL", "G"]
VALID_CARDS = {f"{r}{c}" for r in RANKS for c in COLORS}

# Color code → suit symbol for output
COLOR_TO_SUIT = {"R": "h", "B": "s", "BL": "d", "G": "c"}

# Cached templates (BGR color)
_templates: Optional[dict[str, np.ndarray]] = None


def _load_templates(threshold: float = 0.0) -> dict[str, np.ndarray]:
    """Load card templates from assets/cards/ in COLOR (BGR)."""
    global _templates
    if _templates is not None:
        return _templates
    _templates = {}
    if not CARDS_DIR.exists():
        return _templates
    for name in VALID_CARDS:
        for ext in (".png", ".jpg"):
            path = CARDS_DIR / f"{name}{ext}"
            if path.exists():
                img = cv2.imread(str(path))
                if img is not None:
                    # Keep BGR color — suit background colors are the key discriminator
                    _templates[name] = img
                break
    if _templates:
        logger.info("Loaded %d card templates (color)", len(_templates))
    else:
        logger.warning("No valid card templates found in %s", CARDS_DIR)
    return _templates


def _template_match(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Find template matches above threshold. Returns [(x, y, conf), ...]"""
    if image.size == 0 or template.size == 0:
        return []
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return []
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    locs = np.where(result >= threshold)
    matches = []
    for pt in zip(*locs[::-1]):
        conf = float(result[pt[1], pt[0]])
        matches.append((pt[0], pt[1], conf))
    # NMS: keep best match per card-sized area
    matches.sort(key=lambda m: m[2], reverse=True)
    kept = []
    card_w, card_h = template.shape[1], template.shape[0]
    for mx, my, mconf in matches:
        overlap = False
        for kx, ky, _ in kept:
            if abs(mx - kx) < card_w * 0.8 and abs(my - ky) < card_h * 0.8:
                overlap = True
                break
        if not overlap:
            kept.append((mx, my, mconf))
    return kept


def _card_name_to_output(name: str) -> str:
    """Convert template name to standard output: AR→Ah, KB→Ks, 10BL→10d, 2G→2c"""
    for rank in RANKS:
        if name.startswith(rank):
            color_code = name[len(rank):]
            suit_char = COLOR_TO_SUIT.get(color_code, "?")
            return f"{rank}{suit_char}"
    return name


DEFAULT_MATCH_THRESHOLD = 0.75  # Allow detection when crop doesn't perfectly align


def detect_cards(
    image: np.ndarray,
    max_cards: int = 7,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    debug_output_path: Optional[Path] = None,
) -> list[str]:
    """
    Detect cards in image using template matching.
    Returns list like ["Ah", "Ks", "7d", "Tc"].
    """
    templates = _load_templates()
    if not templates:
        return []
    # Use BGR color for matching — suit background colors are the key discriminator
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    all_matches = []
    for name, template in templates.items():
        for x, y, conf in _template_match(image, template, threshold):
            all_matches.append((y, x, conf, name))
    all_matches.sort(key=lambda m: (m[0], m[1]))
    result = []
    seen = set()
    kept_matches = []
    for my, mx, conf, name in all_matches[: max_cards * 2]:
        out = _card_name_to_output(name)
        if out not in seen:
            seen.add(out)
            result.append(out)
            tpl = templates.get(name)
            th, tw = (tpl.shape[0], tpl.shape[1]) if tpl is not None else (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE)
            kept_matches.append((mx, my, name, (th, tw)))
        if len(result) >= max_cards:
            break
    # Debug: draw rectangles around detected card slots, save to debug/detections/
    if debug_output_path is not None:
        overlay = image.copy()
        for mx, my, name, (th, tw) in kept_matches:
            cv2.rectangle(overlay, (mx, my), (mx + tw, my + th), (0, 255, 0), 2)
            cv2.putText(overlay, name, (mx, my - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        debug_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_output_path), overlay)
    return result


def detect_hole_cards(
    image: np.ndarray,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    debug_output_path: Optional[Path] = None,
) -> list[str]:
    """Detect hole cards (max 2)."""
    return detect_cards(image, max_cards=2, threshold=threshold, debug_output_path=debug_output_path)


def detect_community_cards(
    image: np.ndarray,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    debug_output_path: Optional[Path] = None,
) -> list[str]:
    """Detect community/board cards (max 5)."""
    return detect_cards(image, max_cards=5, threshold=threshold, debug_output_path=debug_output_path)
