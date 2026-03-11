"""
Poker Vision Engine - Main Entry Point

Run with: python main.py

Supports:
- Real-time capture from game window
- Up to 9 simultaneous tables
- Card recognition, OCR (pot, stacks, bets)
- Multi-threaded processing
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.multi_table_engine import MultiTableVisionEngine, VisionResult


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def on_vision_result(result: VisionResult) -> None:
    """Callback for vision results - customize for your app."""
    for table_id, state in result.tables.items():
        cards_str = ", ".join(str(c) for c in state.cards) or "None"
        pot = state.game_elements.pot_size
        pot_str = f"${pot:,.2f}" if pot is not None else "N/A"
        logging.info(
            "Table %d | Cards: %s | Pot: %s | FPS: %.1f",
            table_id,
            cards_str,
            pot_str,
            result.fps,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Poker Vision Engine")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML",
    )
    parser.add_argument(
        "--single-frame",
        action="store_true",
        help="Process single frame and exit (for testing)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)

    engine = MultiTableVisionEngine(
        config_path=args.config,
        on_result=on_vision_result,
    )

    if args.single_frame:
        print("Processing single frame...")
        result = engine.process_single_frame()
        print(f"Tables: {len(result.tables)}, FPS: {result.fps:.1f}")
        for tid, state in result.tables.items():
            print(f"  Table {tid}: {len(state.cards)} cards, pot={state.game_elements.pot_size}")
        return

    try:
        engine.start()
        print("Vision engine running. Press Ctrl+C to stop.")
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
