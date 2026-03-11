"""
OCR engine for extracting game elements: pot size, stacks, bets, player status.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GameElements:
    """Extracted game information from OCR."""

    pot_size: Optional[float] = None
    player_stacks: dict[int, float] = field(default_factory=dict)
    bet_amounts: dict[int, float] = field(default_factory=dict)
    player_status: dict[int, str] = field(default_factory=dict)  # fold, check, bet, etc.
    raw_text: list[str] = field(default_factory=list)


def _preprocess_for_ocr(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """Preprocess image for better OCR accuracy."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if method == "grayscale":
        return gray

    if method == "binary":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        return binary

    # Default: enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _parse_currency(text: str) -> Optional[float]:
    """Parse currency string to float (e.g., '$1,234.56' -> 1234.56)."""
    if not text or not text.strip():
        return None
    # Remove currency symbols and commas
    cleaned = re.sub(r"[$€£,\s]", "", text)
    # Handle K/M suffixes
    multiplier = 1.0
    if cleaned.upper().endswith("K"):
        multiplier = 1000
        cleaned = cleaned[:-1]
    elif cleaned.upper().endswith("M"):
        multiplier = 1000000
        cleaned = cleaned[:-1]
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


class OCREngine:
    """
    OCR engine for poker game elements.
    Uses EasyOCR by default; can be extended for Tesseract.
    """

    def __init__(
        self,
        languages: Optional[list[str]] = None,
        gpu: bool = True,
        confidence_threshold: float = 0.6,
        preprocess: str = "adaptive",
    ):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.confidence_threshold = confidence_threshold
        self.preprocess = preprocess
        self._reader = None

    def _init_reader(self) -> None:
        """Lazy initialization of OCR reader."""
        if self._reader is not None:
            return
        try:
            import easyocr
            self._reader = easyocr.Reader(
                self.languages,
                gpu=self.gpu,
                verbose=False,
            )
            logger.info("EasyOCR initialized (gpu=%s)", self.gpu)
        except Exception as e:
            logger.warning(
                "EasyOCR not available (%s). OCR will return empty results. "
                "Install: pip install easyocr",
                e,
            )
            self._reader = False  # Mark as failed, don't retry

    def extract_text(
        self,
        image: np.ndarray,
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> list[tuple[str, float]]:
        """
        Extract text from image region with confidence scores.

        Args:
            image: BGR image
            region: Optional (x, y, w, h) to crop

        Returns:
            List of (text, confidence) tuples
        """
        self._init_reader()
        if self._reader is False:
            return []

        if region is not None:
            x, y, w, h = region
            image = image[y : y + h, x : x + w]

        processed = _preprocess_for_ocr(image, self.preprocess)

        try:
            results = self._reader.readtext(processed)
            return [
                (text, float(conf))
                for (bbox, text, conf) in results
                if conf >= self.confidence_threshold
            ]
        except Exception as e:
            logger.warning("OCR extraction failed: %s", e)
            return []

    def extract_game_elements(
        self,
        image: np.ndarray,
        pot_region: Optional[tuple[int, int, int, int]] = None,
        stack_regions: Optional[dict[int, tuple[int, int, int, int]]] = None,
        bet_regions: Optional[dict[int, tuple[int, int, int, int]]] = None,
    ) -> GameElements:
        """
        Extract structured game elements from table image.

        Args:
            image: Full table image
            pot_region: Region where pot size is displayed
            stack_regions: Dict of player_index -> region for stack sizes
            bet_regions: Dict of player_index -> region for bet amounts

        Returns:
            GameElements with extracted values
        """
        elements = GameElements()

        # Pot size
        if pot_region is not None:
            texts = self.extract_text(image, pot_region)
            for text, _ in texts:
                val = _parse_currency(text)
                if val is not None and (elements.pot_size is None or val > elements.pot_size):
                    elements.pot_size = val
                elements.raw_text.append(text)

        # Player stacks
        if stack_regions:
            for idx, region in stack_regions.items():
                texts = self.extract_text(image, region)
                for text, _ in texts:
                    val = _parse_currency(text)
                    if val is not None:
                        elements.player_stacks[idx] = val
                        break

        # Bet amounts
        if bet_regions:
            for idx, region in bet_regions.items():
                texts = self.extract_text(image, region)
                for text, _ in texts:
                    val = _parse_currency(text)
                    if val is not None:
                        elements.bet_amounts[idx] = val
                        break

        return elements

    def detect_player_action(self, text: str) -> Optional[str]:
        """
        Classify player action from OCR text.

        Returns: 'fold', 'check', 'bet', 'call', 'raise', 'allin', or None
        """
        text_lower = text.lower().strip()
        if "fold" in text_lower or "fld" in text_lower:
            return "fold"
        if "check" in text_lower or "chk" in text_lower:
            return "check"
        if "bet" in text_lower:
            return "bet"
        if "call" in text_lower:
            return "call"
        if "raise" in text_lower or "rais" in text_lower:
            return "raise"
        if "all" in text_lower or "allin" in text_lower:
            return "allin"
        return None
