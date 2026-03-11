"""
False positive filtering and temporal smoothing for stable recognition.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class SmoothedValue(Generic[T]):
    """Temporally smoothed value with configurable window."""

    value: T
    confidence: float = 1.0


class TemporalSmoother:
    """
    Applies temporal smoothing to reduce flickering and false positives.
    Values must appear in N consecutive frames to be accepted.
    """

    def __init__(
        self,
        stability_frames: int = 2,
        smoothing_window: int = 3,
        max_change_rate: float = 0.5,
    ):
        self.stability_frames = stability_frames
        self.smoothing_window = smoothing_window
        self.max_change_rate = max_change_rate
        self._history: dict[str, deque[tuple[Any, float]]] = {}

    def update(self, key: str, value: Any, confidence: float = 1.0) -> Optional[Any]:
        """
        Update value and return smoothed result if stable.

        Args:
            key: Unique identifier for this value (e.g., 'pot_size', 'card_0')
            value: New detected value
            confidence: Detection confidence 0-1

        Returns:
            Smoothed value if stable, else None
        """
        if key not in self._history:
            self._history[key] = deque(maxlen=self.smoothing_window)

        history = self._history[key]
        history.append((value, confidence))

        if len(history) < self.stability_frames:
            return None

        # Check consistency
        recent = list(history)[-self.stability_frames:]
        if not self._values_consistent(recent):
            return None

        return self._smooth(recent)

    def _values_consistent(self, recent: list[tuple[Any, float]]) -> bool:
        """Check if recent values are consistent (same or within change rate)."""
        if not recent:
            return False
        values = [r[0] for r in recent]
        if all(v == values[0] for v in values):
            return True
        # For numeric values, check change rate
        try:
            nums = [float(v) for v in values]
            max_val = max(nums)
            min_val = min(nums)
            if max_val == 0:
                return True
            change_rate = (max_val - min_val) / max_val
            return change_rate <= self.max_change_rate
        except (TypeError, ValueError):
            return all(v == values[0] for v in values)

    def _smooth(self, recent: list[tuple[Any, float]]) -> Any:
        """Compute smoothed value from recent history."""
        values = [r[0] for r in recent]
        weights = [r[1] for r in recent]
        try:
            # Weighted average for numbers
            total = sum(v * w for v, w in zip(values, weights))
            weight_sum = sum(weights)
            return total / weight_sum if weight_sum > 0 else values[-1]
        except TypeError:
            # For non-numeric, return most common
            return max(set(values), key=values.count)

    def reset(self, key: Optional[str] = None) -> None:
        """Reset history for key or all keys."""
        if key is None:
            self._history.clear()
        elif key in self._history:
            del self._history[key]


class CardStabilityFilter:
    """Filter for card recognition stability."""

    def __init__(self, stability_frames: int = 2):
        self.stability_frames = stability_frames
        self._card_history: dict[str, deque[str]] = {}  # position -> card strings

    def filter_cards(
        self,
        cards: list[Any],
        position_key_fn: Optional[Callable[[Any, int], str]] = None,
    ) -> list[Any]:
        """
        Filter cards to only return those stable across frames.

        Args:
            cards: List of Card objects
            position_key_fn: Optional fn(card, idx) -> str for position key

        Returns:
            Filtered list of stable cards
        """
        if position_key_fn is None:
            position_key_fn = lambda c, i: f"{c.rank}{c.suit}_{i}"

        stable = []
        for i, card in enumerate(cards):
            key = position_key_fn(card, i)
            card_str = f"{card.rank}{card.suit}"
            if key not in self._card_history:
                self._card_history[key] = deque(maxlen=self.stability_frames)
            self._card_history[key].append(card_str)
            if len(self._card_history[key]) >= self.stability_frames:
                if all(v == card_str for v in self._card_history[key]):
                    stable.append(card)
        return stable

    def reset(self) -> None:
        self._card_history.clear()
