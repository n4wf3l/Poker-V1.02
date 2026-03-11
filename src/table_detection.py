"""
Dynamic table region detection for poker tables.
Handles various resolutions, scaling, and multiple table layouts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .screen_capture import CaptureRegion

logger = logging.getLogger(__name__)


@dataclass
class TableRegion:
    """Detected poker table region with metadata."""

    region: CaptureRegion
    confidence: float
    table_id: int = 0

    @property
    def x(self) -> int:
        return self.region.x

    @property
    def y(self) -> int:
        return self.region.y

    @property
    def width(self) -> int:
        return self.region.width

    @property
    def height(self) -> int:
        return self.region.height


class TableDetector:
    """
    Detects poker table regions in screen captures.
    Uses color-based detection (green felt) and contour analysis.
    """

    def __init__(
        self,
        min_table_area: int = 50000,
        aspect_ratio_min: float = 1.2,
        aspect_ratio_max: float = 2.0,
        felt_hue_range: tuple[int, int] = (35, 85),
        felt_sat_range: tuple[int, int] = (30, 255),
        felt_val_range: tuple[int, int] = (40, 255),
    ):
        self.min_table_area = min_table_area
        self.aspect_ratio_min = aspect_ratio_min
        self.aspect_ratio_max = aspect_ratio_max
        self.felt_hue_range = felt_hue_range
        self.felt_sat_range = felt_sat_range
        self.felt_val_range = felt_val_range

    def detect_tables(self, image: np.ndarray) -> list[TableRegion]:
        """
        Detect poker table regions in an image.

        Args:
            image: BGR image from screen capture

        Returns:
            List of detected table regions, sorted by area (largest first)
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Create mask for green felt (poker table color)
        lower_green = np.array([
            self.felt_hue_range[0],
            self.felt_sat_range[0],
            self.felt_val_range[0],
        ])
        upper_green = np.array([
            self.felt_hue_range[1],
            self.felt_sat_range[1],
            self.felt_val_range[1],
        ])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        tables: list[TableRegion] = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < self.min_table_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0

            if not (self.aspect_ratio_min <= aspect_ratio <= self.aspect_ratio_max):
                continue

            # Confidence based on contour solidity
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            confidence = min(1.0, solidity * 1.2)

            region = CaptureRegion(x=x, y=y, width=w, height=h)
            tables.append(TableRegion(region=region, confidence=confidence, table_id=i))

        # Sort by area descending
        tables.sort(key=lambda t: t.width * t.height, reverse=True)

        # Limit to 9 tables
        tables = tables[:9]

        logger.debug("Detected %d table regions", len(tables))
        return tables

    def detect_single_table(
        self,
        image: np.ndarray,
        fallback_full: bool = True,
    ) -> Optional[TableRegion]:
        """
        Detect a single table (e.g., when table region is known to be one).

        Args:
            image: BGR image
            fallback_full: If True, return full image as table when no table detected

        Returns:
            TableRegion or None
        """
        tables = self.detect_tables(image)
        if tables:
            return tables[0]
        if fallback_full:
            h, w = image.shape[:2]
            return TableRegion(
                region=CaptureRegion(0, 0, w, h),
                confidence=0.5,
                table_id=0,
            )
        return None
