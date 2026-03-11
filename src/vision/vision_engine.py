"""
Main vision engine - processes full frame through the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .table_analyzer import analyze_table
from .card_detector import detect_hole_cards, detect_community_cards, _load_templates
from .ocr_reader import read_pot, read_stack, read_bet
from .table_state_detector import detect_table_state

# Grid constants (from test_table_split)
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
GRID_COLS = 3
GRID_ROWS = 3
TABLE_WIDTH = 640
TABLE_HEIGHT = 360

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEBUG_DETECTIONS_DIR = PROJECT_ROOT / "debug" / "detections"


def _get_table_regions(frame: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Split frame into 9 table images. Returns [(table_id, image), ...]."""
    h, w = frame.shape[:2]
    if w != FRAME_WIDTH or h != FRAME_HEIGHT:
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    cell_w = FRAME_WIDTH // GRID_COLS
    cell_h = FRAME_HEIGHT // GRID_ROWS
    tables = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            tid = row * GRID_COLS + col + 1
            x, y = col * cell_w, row * cell_h
            crop = frame[y : y + cell_h, x : x + cell_w]
            if crop.shape[0] != TABLE_HEIGHT or crop.shape[1] != TABLE_WIDTH:
                crop = cv2.resize(crop, (TABLE_WIDTH, TABLE_HEIGHT))
            tables.append((tid, crop))
    return tables


def process_frame(
    frame: np.ndarray,
    debug: bool = False,
    card_threshold: float = 0.75,
) -> list[dict]:
    """
    Process full screenshot frame through vision pipeline.

    Returns list of table results:
    [
        {
            "table_id": 1,
            "state": "CARDS_VISIBLE",
            "hole_cards": ["Ah", "Ks"],
            "board": ["7d", "Tc", "2h"],
            "pot": 0.80,
            "stack": 23.50,
            "bet": 0.40
        },
        ...
    ]
    """
    # Ensure card templates are loaded (prints on first load)
    _load_templates()

    tables = _get_table_regions(frame)
    results = []

    for table_id, table_img in tables:
        state = detect_table_state(table_img)

        result = {
            "table_id": table_id,
            "state": state,
            "hole_cards": [],
            "board": [],
            "pot": None,
            "stack": None,
            "bet": None,
        }

        if state == "CARDS_VISIBLE":
            regions = analyze_table(table_img, debug=debug, debug_prefix=f"table_{table_id}")
            DEBUG_DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
            hole_debug = DEBUG_DETECTIONS_DIR / f"table_{table_id}_hole_cards_slots.png" if debug else None
            board_debug = DEBUG_DETECTIONS_DIR / f"table_{table_id}_board_cards_slots.png" if debug else None
            result["hole_cards"] = detect_hole_cards(
                regions["hole_cards_img"], threshold=card_threshold, debug_output_path=hole_debug
            )
            result["board"] = detect_community_cards(
                regions["community_cards_img"], threshold=card_threshold, debug_output_path=board_debug
            )
            result["pot"] = read_pot(regions["pot_img"])
            result["stack"] = read_stack(regions["stack_img"])
            result["bet"] = read_bet(regions["bet_img"])

        results.append(result)

        if debug:
            overlay = table_img.copy()
            cv2.putText(
                overlay, f"Table {table_id}: {state}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
            if result["hole_cards"]:
                cv2.putText(
                    overlay, f"Hole: {' '.join(result['hole_cards'])}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
                )
            if result["board"]:
                cv2.putText(
                    overlay, f"Board: {' '.join(result['board'])}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
                )
            out_path = DEBUG_DETECTIONS_DIR / f"table_{table_id}_overlay.png"
            cv2.imwrite(str(out_path), overlay)

    return results
