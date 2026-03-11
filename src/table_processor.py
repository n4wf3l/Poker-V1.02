"""
Single table processor - handles recognition for one table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .card_recognition import Card, CardRecognizer
from .false_positive_filter import CardStabilityFilter, TemporalSmoother
from .ocr_engine import GameElements, OCREngine
from .table_detection import TableRegion

logger = logging.getLogger(__name__)


@dataclass
class TableState:
    """Current state of a single table."""

    table_id: int
    cards: list[Card] = field(default_factory=list)
    game_elements: GameElements = field(default_factory=GameElements)
    frame_count: int = 0
    last_update_ts: float = 0.0


class TableProcessor:
    """
    Processes a single table: card recognition + OCR.
    Designed to run in a thread.
    """

    def __init__(
        self,
        table_region: TableRegion,
        card_recognizer: CardRecognizer,
        ocr_engine: OCREngine,
        use_stability_filter: bool = True,
        stability_frames: int = 2,
    ):
        self.table_region = table_region
        self.card_recognizer = card_recognizer
        self.ocr_engine = ocr_engine
        self.use_stability_filter = use_stability_filter
        self.stability_frames = stability_frames
        self.state = TableState(table_id=table_region.table_id)
        self._card_filter = CardStabilityFilter(stability_frames=stability_frames)
        self._smoother = TemporalSmoother(
            stability_frames=stability_frames,
            smoothing_window=3,
        )

    def process_frame(self, image: np.ndarray) -> TableState:
        """
        Process a single frame for this table.

        Args:
            image: Cropped table image (region already applied)

        Returns:
            Updated TableState
        """
        import time
        self.state.frame_count += 1
        self.state.last_update_ts = time.time()

        # Card recognition
        cards = self.card_recognizer.recognize_cards(image, max_cards=7)
        if self.use_stability_filter:
            cards = self._card_filter.filter_cards(cards)
        self.state.cards = cards

        # OCR for game elements
        # Use center region for pot (typical layout)
        h, w = image.shape[:2]
        pot_region = (int(w * 0.35), int(h * 0.35), int(w * 0.3), int(h * 0.15))
        self.state.game_elements = self.ocr_engine.extract_game_elements(
            image, pot_region=pot_region
        )

        # Temporal smoothing for pot
        if self.state.game_elements.pot_size is not None:
            smoothed = self._smoother.update(
                "pot", self.state.game_elements.pot_size, 0.9
            )
            if smoothed is not None:
                self.state.game_elements.pot_size = smoothed

        return self.state

    def reset(self) -> None:
        """Reset filters and state."""
        self._card_filter.reset()
        self._smoother.reset()
        self.state = TableState(table_id=self.table_region.table_id)
