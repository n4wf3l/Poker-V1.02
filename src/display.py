"""
Live display for poker OCR results on a second monitor.

Shows a 3x3 grid of table panels, each displaying:
  - Table number
  - Hero cards (your hand)
  - Board cards (community)
  - Pot size (when available)

START/STOP button to control scanning — gives you time to switch
to the poker client on the main screen before scanning begins.

Uses tkinter (built-in, no extra install needed).
Thread-safe: results pushed via queue from the vision engine thread.
"""

from __future__ import annotations

import logging
import queue
import tkinter as tk
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Suit display
SUIT_SYMBOLS = {
    "hearts": "\u2665",      # ♥
    "diamonds": "\u2666",    # ♦
    "clubs": "\u2663",       # ♣
    "spades": "\u2660",      # ♠
}

# UI Colors
BG_COLOR = "#1a1a2e"
PANEL_BG = "#16213e"
PANEL_BORDER = "#0f3460"
TEXT_COLOR = "#e0e0e0"
HERO_BG = "#2a2a4a"
BOARD_BG = "#1a3a2a"
FPS_COLOR = "#888888"
BTN_START_BG = "#2e7d32"
BTN_STOP_BG = "#c62828"
STATUS_WAITING = "#ff9800"
STATUS_RUNNING = "#4caf50"


class TablePanel:
    """One panel in the 3x3 grid, representing one poker table."""

    def __init__(self, parent: tk.Frame, table_id: int):
        self.table_id = table_id

        self.frame = tk.Frame(
            parent, bg=PANEL_BG, highlightbackground=PANEL_BORDER,
            highlightthickness=1, padx=8, pady=6,
        )

        # Table header
        self.header = tk.Label(
            self.frame, text=f"TABLE {table_id}",
            bg=PANEL_BG, fg="#aaaaaa", font=("Consolas", 10, "bold"),
        )
        self.header.pack(anchor="w")

        # Hero cards section
        hero_frame = tk.Frame(self.frame, bg=HERO_BG, padx=4, pady=3)
        hero_frame.pack(fill="x", pady=(4, 2))

        tk.Label(
            hero_frame, text="HERO", bg=HERO_BG, fg="#888888",
            font=("Consolas", 8),
        ).pack(anchor="w")

        self.hero_label = tk.Label(
            hero_frame, text="---", bg=HERO_BG, fg=TEXT_COLOR,
            font=("Consolas", 16, "bold"), anchor="w",
        )
        self.hero_label.pack(anchor="w")

        # Board cards section
        board_frame = tk.Frame(self.frame, bg=BOARD_BG, padx=4, pady=3)
        board_frame.pack(fill="x", pady=(2, 2))

        tk.Label(
            board_frame, text="BOARD", bg=BOARD_BG, fg="#888888",
            font=("Consolas", 8),
        ).pack(anchor="w")

        self.board_label = tk.Label(
            board_frame, text="---", bg=BOARD_BG, fg=TEXT_COLOR,
            font=("Consolas", 14, "bold"), anchor="w",
        )
        self.board_label.pack(anchor="w")

        # Pot / info
        self.info_label = tk.Label(
            self.frame, text="", bg=PANEL_BG, fg="#999999",
            font=("Consolas", 9), anchor="w",
        )
        self.info_label.pack(anchor="w", pady=(2, 0))

    def update(
        self,
        hero_cards: list[dict],
        board_cards: list,
        pot: Optional[float] = None,
    ) -> None:
        """Update panel with new detection results."""
        if hero_cards:
            parts = []
            for c in hero_cards:
                rank = c.get("rank", "?")
                suit = c.get("suit", "unknown")
                symbol = SUIT_SYMBOLS.get(suit, "?")
                parts.append(f"{rank}{symbol}")
            self.hero_label.config(text="  ".join(parts), fg="white")
        else:
            self.hero_label.config(text="---", fg="#555555")

        if board_cards:
            parts = []
            for c in board_cards:
                rank = c.rank if hasattr(c, "rank") else c.get("rank", "?")
                suit = c.suit if hasattr(c, "suit") else c.get("suit", "unknown")
                symbol = SUIT_SYMBOLS.get(suit, "?")
                parts.append(f"{rank}{symbol}")
            self.board_label.config(text="  ".join(parts), fg="white")
        else:
            self.board_label.config(text="---", fg="#555555")

        if pot is not None:
            self.info_label.config(text=f"Pot: {pot:.2f}")
        else:
            self.info_label.config(text="")

    def clear(self) -> None:
        self.hero_label.config(text="---", fg="#555555")
        self.board_label.config(text="---", fg="#555555")
        self.info_label.config(text="")


class LiveDisplay:
    """
    Live OCR display window for a second monitor.

    Features a START/STOP button so you can:
    1. Launch the app (display opens on second monitor)
    2. Switch to your poker client on the main screen
    3. Click START on the second monitor when ready
    """

    def __init__(
        self,
        max_tables: int = 9,
        monitor_index: int = 2,
        on_start: Optional[Callable] = None,
        on_stop: Optional[Callable] = None,
    ):
        self.max_tables = max_tables
        self.monitor_index = monitor_index
        self._on_start_cb = on_start
        self._on_stop_cb = on_stop
        self._queue: queue.Queue = queue.Queue(maxsize=5)
        self._root: Optional[tk.Tk] = None
        self._panels: dict[int, TablePanel] = {}
        self._fps_label: Optional[tk.Label] = None
        self._status_label: Optional[tk.Label] = None
        self._start_btn: Optional[tk.Button] = None
        self._running = False
        self._scanning = False

    def start(self) -> None:
        """Start the display window (runs tkinter mainloop — call from main thread)."""
        self._running = True
        self._root = tk.Tk()
        self._root.title("Poker Vision OCR")
        self._root.configure(bg=BG_COLOR)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._position_on_monitor()

        # --- Top control bar ---
        control_frame = tk.Frame(self._root, bg=BG_COLOR, pady=8)
        control_frame.pack(fill="x", padx=10)

        self._start_btn = tk.Button(
            control_frame,
            text="  START SCANNING  ",
            bg=BTN_START_BG, fg="white",
            font=("Consolas", 14, "bold"),
            activebackground="#388e3c", activeforeground="white",
            relief="flat", cursor="hand2",
            command=self._toggle_scanning,
        )
        self._start_btn.pack(side="left", padx=(0, 15))

        self._status_label = tk.Label(
            control_frame,
            text="WAITING — Switch to your poker client, then click START",
            bg=BG_COLOR, fg=STATUS_WAITING,
            font=("Consolas", 11),
        )
        self._status_label.pack(side="left", fill="x")

        self._fps_label = tk.Label(
            control_frame, text="", bg=BG_COLOR, fg=FPS_COLOR,
            font=("Consolas", 9),
        )
        self._fps_label.pack(side="right")

        # --- 3x3 grid ---
        cols = 3
        rows = (self.max_tables + cols - 1) // cols

        grid_frame = tk.Frame(self._root, bg=BG_COLOR, padx=10, pady=5)
        grid_frame.pack(fill="both", expand=True)

        for i in range(self.max_tables):
            r, c = divmod(i, cols)
            table_id = i + 1
            panel = TablePanel(grid_frame, table_id)
            panel.frame.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")
            self._panels[table_id] = panel

        for c in range(cols):
            grid_frame.columnconfigure(c, weight=1)
        for r in range(rows):
            grid_frame.rowconfigure(r, weight=1)

        # Schedule periodic UI updates
        self._root.after(100, self._poll_queue)

        logger.info("Live display started")
        self._root.mainloop()

    def stop(self) -> None:
        self._running = False
        self._scanning = False
        if self._root:
            try:
                self._root.quit()
            except Exception:
                pass

    def update(self, vision_result) -> None:
        """Push a VisionResult to the display (thread-safe, non-blocking)."""
        if not self._scanning:
            return
        try:
            self._queue.put_nowait(vision_result)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(vision_result)
            except queue.Full:
                pass

    def _toggle_scanning(self) -> None:
        """Toggle scanning on/off."""
        if self._scanning:
            # STOP
            self._scanning = False
            self._start_btn.config(
                text="  START SCANNING  ", bg=BTN_START_BG,
                activebackground="#388e3c",
            )
            self._status_label.config(
                text="PAUSED — Click START to resume",
                fg=STATUS_WAITING,
            )
            if self._on_stop_cb:
                self._on_stop_cb()
            # Clear all panels
            for panel in self._panels.values():
                panel.clear()
        else:
            # START
            self._scanning = True
            self._start_btn.config(
                text="  STOP SCANNING  ", bg=BTN_STOP_BG,
                activebackground="#d32f2f",
            )
            self._status_label.config(
                text="SCANNING — Reading your poker tables...",
                fg=STATUS_RUNNING,
            )
            if self._on_start_cb:
                self._on_start_cb()

    def _poll_queue(self) -> None:
        if not self._running:
            return
        try:
            while True:
                result = self._queue.get_nowait()
                self._apply_result(result)
        except queue.Empty:
            pass
        if self._root:
            self._root.after(100, self._poll_queue)

    def _apply_result(self, result) -> None:
        if self._fps_label:
            self._fps_label.config(text=f"FPS: {result.fps:.1f}")

        updated = set()
        for table_id, state in result.tables.items():
            # Map table_id to panel (table_ids from detector may not start at 1)
            panel = self._panels.get(table_id)
            if panel is None:
                # Try mapping by order
                panel_list = list(self._panels.values())
                idx = list(result.tables.keys()).index(table_id)
                if idx < len(panel_list):
                    panel = panel_list[idx]

            if panel is None:
                continue

            hero_cards = getattr(state, "hero_cards", [])
            board_cards = state.cards
            pot = state.game_elements.pot_size

            panel.update(hero_cards, board_cards, pot)
            updated.add(panel.table_id)

        for tid, panel in self._panels.items():
            if tid not in updated:
                panel.clear()

    def _position_on_monitor(self) -> None:
        try:
            import mss
            with mss.mss() as sct:
                monitors = sct.monitors
                if self.monitor_index < len(monitors):
                    mon = monitors[self.monitor_index]
                    x, y = mon["left"], mon["top"]
                    w, h = mon["width"], mon["height"]
                    self._root.geometry(f"{w}x{h}+{x}+{y}")
                    self._root.state("zoomed")
                    logger.info(
                        "Display positioned on monitor %d: %dx%d at (%d,%d)",
                        self.monitor_index, w, h, x, y,
                    )
                else:
                    logger.warning(
                        "Monitor %d not found (%d available).",
                        self.monitor_index, len(monitors),
                    )
                    self._root.state("zoomed")
        except Exception as e:
            logger.warning("Could not position on monitor: %s", e)
            self._root.state("zoomed")

    def _on_close(self) -> None:
        self._scanning = False
        self._running = False
        if self._on_stop_cb:
            self._on_stop_cb()
        self._root.quit()
