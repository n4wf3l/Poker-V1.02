"""
OCR reader for pot, stack, and bet regions.
Uses EasyOCR with grayscale and thresholding optimization.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Project root for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Lazy-loaded OCR reader (load once)
_reader = None


def _get_reader():
    """Load EasyOCR reader once."""
    global _reader
    if _reader is not None and _reader is not False:
        return _reader
    try:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
        return _reader
    except Exception:
        _reader = False
        return None


def _preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale and apply adaptive thresholding."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    # Upscale small images for better OCR
    h, w = gray.shape[:2]
    if max(h, w) < 100:
        scale = 200 // max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Adaptive threshold for better number detection
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return binary


def _parse_currency(text: str) -> Optional[float]:
    """Parse currency string to float."""
    if not text or not text.strip():
        return None
    cleaned = re.sub(r"[$€£,\s]", "", text)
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


def _read_numbers(image: np.ndarray, min_confidence: float = 0.3) -> Optional[float]:
    """Run OCR and return first valid number found."""
    reader = _get_reader()
    if reader is None:
        return None
    processed = _preprocess_for_ocr(image)
    try:
        results = reader.readtext(processed)
        for (_, text, conf) in results:
            if conf >= min_confidence:
                val = _parse_currency(text)
                if val is not None and val >= 0:
                    return val
    except Exception:
        pass
    return None


def read_pot(image: np.ndarray) -> Optional[float]:
    """Extract pot amount from pot region image."""
    return _read_numbers(image)


def read_stack(image: np.ndarray) -> Optional[float]:
    """Extract stack amount from stack region image."""
    return _read_numbers(image)


def read_bet(image: np.ndarray) -> Optional[float]:
    """Extract bet amount from bet region image."""
    return _read_numbers(image)


def read_all(
    pot_img: np.ndarray,
    stack_img: np.ndarray,
    bet_img: np.ndarray,
) -> dict[str, Optional[float]]:
    """Read pot, stack, and bet in one call."""
    return {
        "pot": read_pot(pot_img),
        "stack": read_stack(stack_img),
        "bet": read_bet(bet_img),
    }
