"""
Hero card detector using half-template matching.

Hero cards overlap each other, so full template matching fails.
Solution: match only the TOP HALF of each template (rank + partial suit area),
which is always visible even when cards overlap.

Then use spatial NMS to keep only the best match per position → gives us
both the rank and the suit/color in one step.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUIT_SYMBOLS = {"hearts": "H", "diamonds": "D", "clubs": "C", "spades": "S"}
COLOR_TO_SUIT = {"R": "hearts", "G": "clubs", "BL": "diamonds", "B": "spades"}
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
COLORS = ["R", "B", "BL", "G"]


def _parse_card_name(name: str) -> tuple[Optional[str], Optional[str]]:
    """Parse 'AR' -> ('A', 'R'), '10BL' -> ('10', 'BL')."""
    for rank in RANKS:
        if name.startswith(rank):
            color = name[len(rank):]
            if color in COLOR_TO_SUIT:
                return rank, color
    return None, None


class HeroCardDetector:
    """Detects hero's hole cards using half-template matching."""

    def __init__(
        self,
        cards_dir: Optional[Path] = None,
        hero_region_pct: tuple[float, float, float, float] = (0.25, 0.55, 0.52, 0.38),
        confidence_threshold: float = 0.72,
        scale_factors: Optional[list[float]] = None,
        top_fraction: float = 0.55,
        nms_distance: int = 20,
    ):
        """
        Args:
            cards_dir: Path to card template images.
            hero_region_pct: (x%, y%, w%, h%) of hero zone relative to table.
            confidence_threshold: Min match score to accept.
            scale_factors: Scales to try for matching.
            top_fraction: Fraction of card template to use (top portion).
            nms_distance: Min pixel distance between two detections.
        """
        if cards_dir is None:
            cards_dir = Path(__file__).resolve().parent.parent / "assets" / "cards"

        self.hero_region_pct = hero_region_pct
        self.confidence_threshold = confidence_threshold
        self.scale_factors = scale_factors or [0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0]
        self.top_fraction = top_fraction
        self.nms_distance = nms_distance

        # Load half-templates (top portion of each card)
        self._half_templates: dict[str, np.ndarray] = {}
        self._load_half_templates(cards_dir)

    def _load_half_templates(self, cards_dir: Path) -> None:
        """Load top-half of each card template (BGR color)."""
        if not cards_dir.exists():
            logger.warning("Cards directory not found: %s", cards_dir)
            return

        import os

        for f in sorted(os.listdir(cards_dir)):
            if not f.endswith(".png"):
                continue
            name = f.replace(".png", "")
            rank, color = _parse_card_name(name)
            if rank is None:
                continue

            img = cv2.imread(str(cards_dir / f))
            if img is None:
                continue

            h = img.shape[0]
            top = img[: int(h * self.top_fraction), :]
            self._half_templates[name] = top

        logger.info("Loaded %d half-templates for hero detection", len(self._half_templates))

    def _get_hero_zone(self, table_image: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Crop the hero card zone from a table image."""
        h, w = table_image.shape[:2]
        xp, yp, wp, hp = self.hero_region_pct
        rx = int(w * xp)
        ry = int(h * yp)
        rw = int(w * wp)
        rh = int(h * hp)
        return table_image[ry : ry + rh, rx : rx + rw], rx, ry

    def detect_hero_cards(self, table_image: np.ndarray) -> list[dict]:
        """
        Detect hero's 2 hole cards from a table image.

        Returns list of up to 2 dicts:
        [{'rank': '10', 'suit': 'spades', 'color': 'B', 'display': '10S',
          'confidence': 0.77, 'bbox': (x, y, w, h)}, ...]
        """
        if not self._half_templates:
            return []

        hero_zone, off_x, off_y = self._get_hero_zone(table_image)
        if hero_zone.size == 0:
            return []

        # Match all half-templates at all scales
        all_matches: list[tuple[str, float, tuple[int, int, int, int]]] = []

        for tname, tpl in self._half_templates.items():
            best_score = 0.0
            best_bbox = None

            for scale in self.scale_factors:
                tw = max(5, int(tpl.shape[1] * scale))
                th = max(5, int(tpl.shape[0] * scale))
                if tw >= hero_zone.shape[1] or th >= hero_zone.shape[0]:
                    continue

                scaled = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                result = cv2.matchTemplate(hero_zone, scaled, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)

                if max_val > best_score:
                    best_score = max_val
                    best_bbox = (max_loc[0], max_loc[1], tw, th)

            if best_score >= self.confidence_threshold and best_bbox is not None:
                all_matches.append((tname, best_score, best_bbox))

        if not all_matches:
            return []

        # Sort by confidence descending
        all_matches.sort(key=lambda m: -m[1])

        # Spatial NMS: keep the best match per position
        kept: list[tuple[str, float, tuple[int, int, int, int]]] = []
        for tname, score, bbox in all_matches:
            cx = bbox[0] + bbox[2] // 2
            cy = bbox[1] + bbox[3] // 2

            too_close = False
            for _, _, kbbox in kept:
                kcx = kbbox[0] + kbbox[2] // 2
                kcy = kbbox[1] + kbbox[3] // 2
                dist = np.sqrt((cx - kcx) ** 2 + (cy - kcy) ** 2)
                if dist < self.nms_distance:
                    too_close = True
                    break

            if not too_close:
                kept.append((tname, score, bbox))
                if len(kept) >= 2:
                    break

        # Sort by x position (left card first)
        kept.sort(key=lambda m: m[2][0])

        # Build results
        results = []
        for tname, score, bbox in kept:
            rank, color = _parse_card_name(tname)
            suit = COLOR_TO_SUIT.get(color, "unknown")
            suit_sym = SUIT_SYMBOLS.get(suit, "?")

            results.append(
                {
                    "rank": rank,
                    "suit": suit,
                    "color": color,
                    "display": f"{rank}{suit_sym}",
                    "confidence": round(score, 3),
                    "bbox": (off_x + bbox[0], off_y + bbox[1], bbox[2], bbox[3]),
                }
            )

        return results
