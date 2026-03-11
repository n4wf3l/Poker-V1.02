"""
Card detector using OpenCV template matching.
Templates loaded ONLY from assets/cards/.
Valid format: Rank + Suit (e.g. AH.png, 5H.png, 2D.png, TD.png)
Ranks: A K Q J T 9 8 7 6 5 4 3 2
Suits: H D C S
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CARDS_DIR = PROJECT_ROOT / "assets" / "cards"

# Valid poker card names
RANKS = ["A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2"]
SUITS = ["H", "D", "C", "S"]
VALID_CARDS = {f"{r}{s}" for r in RANKS for s in SUITS}

SUIT_MAP = {"S": "s", "H": "h", "D": "d", "C": "c"}

# Cached templates
_templates: Optional[dict[str, np.ndarray]] = None

MATCH_TEMPLATE_SIZE = 40


def _load_templates(threshold: float = 0.0) -> dict[str, np.ndarray]:
    """Load card templates from assets/cards/ only. Valid format: AH.png, 5H.png, etc."""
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
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if gray.shape[0] != MATCH_TEMPLATE_SIZE or gray.shape[1] != MATCH_TEMPLATE_SIZE:
                        gray = cv2.resize(gray, (MATCH_TEMPLATE_SIZE, MATCH_TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
                    _templates[name] = gray
                break
    if _templates:
        print("Loaded card templates:")
        for name in sorted(_templates.keys()):
            print(f"  {name}.png")
    else:
        print("No valid card templates found in assets/cards/")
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
    """Convert AS -> Ah, KH -> Kh, TC -> Tc"""
    if len(name) < 2:
        return name
    rank = name[0]
    suit = SUIT_MAP.get(name[1].upper(), name[1].lower())
    return f"{rank}{suit}"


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
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    all_matches = []
    for name, template in templates.items():
        for x, y, conf in _template_match(gray, template, threshold):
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
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(gray.shape) == 2 else image.copy()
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
