"""
Card recognition engine using template matching.
Detects card rank and suit with scaling normalization for different resolutions.

Template naming convention (Unibet Spin & Rush):
  R  = Red    (Hearts ♥)
  B  = Black  (Spades ♠)
  BL = Blue   (Diamonds ♦)
  G  = Green  (Clubs ♣)
  Files: AR.png, 2G.png, 10BL.png, KB.png, etc.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Standard playing card ranks
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

# Color-based suit mapping (Unibet client)
# Template file suffix → suit name
COLOR_TO_SUIT = {"R": "hearts", "B": "spades", "BL": "diamonds", "G": "clubs"}
SUIT_TO_COLOR = {v: k for k, v in COLOR_TO_SUIT.items()}
COLORS = list(COLOR_TO_SUIT.keys())  # ["R", "B", "BL", "G"]

SUIT_SYMBOLS = {"hearts": "♥", "diamonds": "♦", "clubs": "♣", "spades": "♠"}


@dataclass
class Card:
    """Recognized card with rank and suit."""

    rank: str
    suit: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h

    def __str__(self) -> str:
        return f"{self.rank}{SUIT_SYMBOLS.get(self.suit, self.suit)}"

    @property
    def display_name(self) -> str:
        return f"{self.rank}{SUIT_SYMBOLS.get(self.suit, self.suit)}"


def _non_max_suppression(
    boxes: list[tuple[int, int, int, int]],
    scores: list[float],
    distance_threshold: int,
) -> list[int]:
    """Apply Non-Maximum Suppression to remove overlapping detections."""
    if not boxes:
        return []

    boxes = np.array(boxes)
    scores = np.array(scores)
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores.tolist(),
        score_threshold=0.0,
        nms_threshold=0.3,
    )

    if len(indices) == 0:
        return list(range(len(boxes)))

    # Additional distance-based NMS for template matching
    indices = indices.flatten() if hasattr(indices, "flatten") else indices
    keep = []
    for i in indices:
        if i >= len(boxes):
            continue
        discard = False
        cx_i = boxes[i][0] + boxes[i][2] / 2
        cy_i = boxes[i][1] + boxes[i][3] / 2
        for j in keep:
            cx_j = boxes[j][0] + boxes[j][2] / 2
            cy_j = boxes[j][1] + boxes[j][3] / 2
            dist = np.sqrt((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2)
            if dist < distance_threshold and scores[i] <= scores[j]:
                discard = True
                break
        if not discard:
            keep.append(i)

    return keep


class CardRecognizer:
    """
    Recognizes playing cards using template matching.
    Supports multi-scale matching for different resolutions.
    """

    def __init__(
        self,
        templates_dir: Optional[Path] = None,
        confidence_threshold: float = 0.75,
        nms_distance: int = 30,
        scale_factors: Optional[list[float]] = None,
        match_method: int = cv2.TM_CCOEFF_NORMED,
    ):
        self.confidence_threshold = confidence_threshold
        self.nms_distance = nms_distance
        # Wide range: 1.0x = 9-tabling (small screen), up to 4.0x for large screens
        self.scale_factors = scale_factors or [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        self.match_method = match_method
        self._templates: dict[str, np.ndarray] = {}
        self._load_templates(templates_dir)

    def _get_templates_dir(self) -> Path:
        """Get default templates directory path."""
        return Path(__file__).resolve().parent.parent / "assets" / "cards"

    def _load_templates(self, templates_dir: Optional[Path]) -> None:
        """Load card templates from directory (COLOR, not grayscale)."""
        if templates_dir is None:
            templates_dir = self._get_templates_dir()

        templates_dir = Path(templates_dir)
        if not templates_dir.exists():
            logger.warning(
                "Card templates directory not found: %s. "
                "Add card images (e.g., AR.png, 2G.png, 10BL.png).",
                templates_dir,
            )
            self._templates = {}
            return

        for rank in RANKS:
            for color in COLORS:
                # Naming: AR.png (Ace Red/Hearts), 2G.png (2 Green/Clubs), 10BL.png, etc.
                name = f"{rank}{color}"
                for ext in (".png", ".jpg", ".jpeg"):
                    path = templates_dir / f"{name}{ext}"
                    if path.exists():
                        img = cv2.imread(str(path))
                        if img is not None:
                            # Keep BGR (color) — suit colors are the main discriminator
                            self._templates[name] = img
                        break

        logger.info("Loaded %d card templates", len(self._templates))

    def _match_template(
        self,
        image: np.ndarray,
        template: np.ndarray,
        scale: float = 1.0,
    ) -> tuple[Optional[tuple[int, int, int, int]], float]:
        """
        Match template against image at given scale.
        Returns (bbox, confidence) or (None, 0).
        """
        if image.size == 0 or template.size == 0:
            return None, 0.0

        # Scale template
        if scale != 1.0:
            w, h = int(template.shape[1] * scale), int(template.shape[0] * scale)
            if w < 5 or h < 5:
                return None, 0.0
            template_scaled = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
        else:
            template_scaled = template

        if template_scaled.shape[0] > image.shape[0] or template_scaled.shape[1] > image.shape[1]:
            return None, 0.0

        result = cv2.matchTemplate(image, template_scaled, self.match_method)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

        if self.match_method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
            confidence = 1 - min_val
            top_left = min_loc
        else:
            confidence = max_val
            top_left = max_loc

        if confidence < self.confidence_threshold:
            return None, confidence

        h, w = template_scaled.shape[:2]
        bbox = (top_left[0], top_left[1], w, h)
        return bbox, float(confidence)

    def recognize_cards(
        self,
        image: np.ndarray,
        card_regions: Optional[list[tuple[int, int, int, int]]] = None,
        max_cards: int = 7,
    ) -> list[Card]:
        """
        Recognize cards in image or within specified regions.

        Args:
            image: BGR image (table region or full frame)
            card_regions: Optional list of (x, y, w, h) regions where cards may be
            max_cards: Maximum number of cards to return (e.g., 7 for board + hole)

        Returns:
            List of recognized cards with confidence
        """
        if not self._templates:
            logger.warning("No templates loaded. Card recognition disabled.")
            return []

        # Use BGR (color) for matching — suit background colors are the key discriminator
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if card_regions is None:
            card_regions = [(0, 0, image.shape[1], image.shape[0])]

        all_detections: list[tuple[Card, float]] = []

        for region in card_regions:
            x, y, rw, rh = region
            roi = image[y : y + rh, x : x + rw] if (rw > 0 and rh > 0) else image

            for template_name, template in self._templates.items():
                rank, color_code = self._parse_template_name(template_name)
                if rank is None:
                    continue

                best_bbox = None
                best_conf = 0.0

                for scale in self.scale_factors:
                    bbox, conf = self._match_template(roi, template, scale)
                    if bbox is not None and conf > best_conf:
                        best_conf = conf
                        bx, by, bw, bh = bbox
                        best_bbox = (x + bx, y + by, bw, bh)

                if best_bbox is not None and best_conf >= self.confidence_threshold:
                    suit = COLOR_TO_SUIT.get(color_code, "unknown")
                    card = Card(
                        rank=rank,
                        suit=suit,
                        confidence=best_conf,
                        bbox=best_bbox,
                    )
                    all_detections.append((card, best_conf))

        if not all_detections:
            return []

        # NMS
        boxes = [c.bbox for c, _ in all_detections]
        scores = [s for _, s in all_detections]
        keep_indices = _non_max_suppression(boxes, scores, self.nms_distance)

        result = [all_detections[i][0] for i in keep_indices if i < len(all_detections)]
        result.sort(key=lambda c: c.confidence, reverse=True)
        return result[:max_cards]

    def _parse_template_name(self, name: str) -> tuple[Optional[str], Optional[str]]:
        """Parse template filename to (rank, color_code).

        Examples: 'AR' → ('A','R'), '10BL' → ('10','BL'), 'KG' → ('K','G')
        """
        for rank in RANKS:
            if name.startswith(rank):
                color_code = name[len(rank):]
                if color_code in COLOR_TO_SUIT:
                    return rank, color_code
        return None, None

    def set_templates_dir(self, path: Path) -> None:
        """Reload templates from new directory."""
        self._load_templates(path)
