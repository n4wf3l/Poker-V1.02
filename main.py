"""
Poker Vision Engine - Main Entry Point

Run with: python main.py
Options:
  --display        Show live OCR results on second monitor
  --monitor N      Display monitor index (default: 1 = second monitor)
  --single-frame   Process one frame and exit (testing)
  -v / --verbose   Debug logging
"""

import argparse
import logging
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.multi_table_engine import MultiTableVisionEngine, VisionResult


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Poker Vision Engine")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--display", action="store_true", help="Show live display on second monitor")
    parser.add_argument("--monitor", type=int, default=2, help="Monitor index for display (0=all, 1=primary, 2=secondary)")
    parser.add_argument("--single-frame", action="store_true", help="Process single frame and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)

    # --- Display mode ---
    if args.display:
        from src.display import LiveDisplay

        engine = MultiTableVisionEngine(config_path=args.config)

        def start_engine():
            threading.Thread(target=engine.start, daemon=True).start()

        def stop_engine():
            threading.Thread(target=engine.stop, daemon=True).start()

        display = LiveDisplay(
            max_tables=9,
            monitor_index=args.monitor,
            on_start=start_engine,
            on_stop=stop_engine,
        )

        def on_result_display(result: VisionResult) -> None:
            display.update(result)

        engine.on_result = on_result_display

        print(f"Display opening on monitor {args.monitor}.")
        print("Click START when your poker client is visible on the main screen.")

        try:
            display.start()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            engine.stop()
            display.stop()
        return

    # --- Console mode (no display) ---
    def on_vision_result(result: VisionResult) -> None:
        for table_id, state in result.tables.items():
            board = ", ".join(str(c) for c in state.cards) or "---"
            hero = ", ".join(
                c.get("display", "?") for c in getattr(state, "hero_cards", [])
            ) or "---"
            pot = state.game_elements.pot_size
            pot_str = f"{pot:.2f}" if pot is not None else "N/A"
            logging.info(
                "Table %d | Hero: %s | Board: %s | Pot: %s | FPS: %.1f",
                table_id, hero, board, pot_str, result.fps,
            )

    engine = MultiTableVisionEngine(
        config_path=args.config,
        on_result=on_vision_result,
    )

    if args.single_frame:
        print("Processing single frame...")
        result = engine.process_single_frame()
        print(f"Tables detected: {len(result.tables)}")
        for tid, state in result.tables.items():
            board = ", ".join(str(c) for c in state.cards) or "---"
            hero = ", ".join(
                c.get("display", "?") for c in getattr(state, "hero_cards", [])
            ) or "---"
            print(f"  Table {tid}: Hero={hero} | Board={board}")
        return

    try:
        engine.start()
        print("Vision engine running (console mode). Press Ctrl+C to stop.")
        print("Tip: use --display to show results on your second monitor.")
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
