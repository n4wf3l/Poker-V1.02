"""
Screen capture module with multi-monitor and DPI scaling support.
Handles game window or region capture across different resolutions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import mss
import mss.tools
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class CaptureRegion:
    """Defines a screen region to capture."""

    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict:
        return {"left": self.x, "top": self.y, "width": self.width, "height": self.height}


class ScreenCapture:
    """
    Captures screen regions with support for:
    - Multi-monitor setups
    - DPI scaling (Windows)
    - Dynamic region selection
    - Full screen or specific regions
    """

    def __init__(
        self,
        monitor_index: int = 0,
        region: Optional[CaptureRegion] = None,
        dpi_aware: bool = True,
    ):
        self.monitor_index = monitor_index
        self.region = region
        self.dpi_aware = dpi_aware
        self._sct = None  # Lazy init — mss is not thread-safe on Windows
        self._setup_dpi()

    def _setup_dpi(self) -> None:
        """Configure DPI awareness on Windows for correct scaling."""
        if not self.dpi_aware:
            return
        try:
            import ctypes
            if hasattr(ctypes.windll, "user32"):  # Windows
                # Process DPI awareness for correct scaling
                try:
                    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
                except (AttributeError, OSError):
                    try:
                        ctypes.windll.user32.SetProcessDPIAware()
                    except (AttributeError, OSError):
                        pass
        except Exception as e:
            logger.warning("Could not set DPI awareness: %s", e)

    def _get_sct(self) -> mss.mss:
        """Get or create mss instance (lazy, created in calling thread)."""
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def get_monitors(self) -> list[dict]:
        """Return list of available monitors."""
        return self._get_sct().monitors

    def get_screen_bounds(self) -> tuple[int, int, int, int]:
        """Get bounds of the selected monitor (x, y, width, height)."""
        monitors = self._get_sct().monitors
        if self.monitor_index >= len(monitors):
            self.monitor_index = 0
        mon = monitors[self.monitor_index]
        return mon["left"], mon["top"], mon["width"], mon["height"]

    def capture(
        self,
        region: Optional[CaptureRegion] = None,
        output_format: str = "numpy",
    ) -> np.ndarray | Image.Image:
        """
        Capture screen region.

        Args:
            region: Override capture region. Uses instance region or full monitor if None.
            output_format: 'numpy' (BGR for OpenCV) or 'pil'

        Returns:
            Captured image as numpy array (BGR) or PIL Image
        """
        if region is None:
            region = self.region

        if region is not None:
            capture_region = region.to_dict()
        else:
            x, y, w, h = self.get_screen_bounds()
            capture_region = {"left": x, "top": y, "width": w, "height": h}

        screenshot = self._get_sct().grab(capture_region)

        if output_format == "numpy":
            # Convert to BGR numpy array for OpenCV
            img = np.array(screenshot)
            img = np.flip(img[:, :, :3], 2)  # BGRA -> BGR
            return img
        else:
            return Image.frombytes(
                "RGB",
                (screenshot.width, screenshot.height),
                screenshot.bgra,
                "raw",
                "BGRX",
            )

    def capture_region(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Capture a specific rectangular region."""
        region = CaptureRegion(x=x, y=y, width=width, height=height)
        return self.capture(region=region, output_format="numpy")

    def set_region(self, region: CaptureRegion) -> None:
        """Set default capture region."""
        self.region = region

    def clear_region(self) -> None:
        """Clear region override to capture full monitor."""
        self.region = None

    def __enter__(self) -> ScreenCapture:
        return self

    def __exit__(self, *args) -> None:
        if self._sct is not None:
            self._sct.close()
