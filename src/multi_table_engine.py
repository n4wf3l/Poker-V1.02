"""
Multi-table vision engine - orchestrates up to 9 tables with parallel processing.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Callable, Optional

import numpy as np

from .card_recognition import CardRecognizer
from .config import load_config, get_nested
from .ocr_engine import OCREngine
from .screen_capture import CaptureRegion, ScreenCapture
from .table_detection import TableDetector, TableRegion
from .table_processor import TableProcessor, TableState

logger = logging.getLogger(__name__)


@dataclass
class VisionResult:
    """Aggregated result from vision engine."""

    tables: dict[int, TableState] = field(default_factory=dict)
    fps: float = 0.0
    frame_timestamp: float = 0.0


class MultiTableVisionEngine:
    """
    Real-time poker vision engine supporting up to 9 simultaneous tables.
    Uses multi-threading for parallel table processing.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        on_result: Optional[Callable[[VisionResult], None]] = None,
    ):
        self.config = load_config(config_path)
        self.on_result = on_result
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_times: list[float] = []
        self._max_fps_history = 30

        # Initialize components
        self._screen = ScreenCapture(
            monitor_index=get_nested(self.config, "screen_capture.monitor_index", 0),
            dpi_aware=get_nested(self.config, "screen_capture.dpi_aware", True),
        )
        self._table_detector = TableDetector(
            min_table_area=get_nested(self.config, "table_detection.min_table_area", 50000),
            aspect_ratio_min=get_nested(self.config, "table_detection.aspect_ratio_min", 1.2),
            aspect_ratio_max=get_nested(self.config, "table_detection.aspect_ratio_max", 2.0),
        )
        self._card_recognizer = CardRecognizer(
            confidence_threshold=get_nested(
                self.config, "card_recognition.confidence_threshold", 0.75
            ),
            nms_distance=get_nested(self.config, "card_recognition.nms_distance", 30),
            scale_factors=get_nested(
                self.config, "card_recognition.scale_factors",
                [0.8, 0.9, 1.0, 1.1, 1.2],
            ),
        )
        self._ocr_engine = OCREngine(
            languages=get_nested(self.config, "ocr.languages", ["en"]),
            gpu=get_nested(self.config, "ocr.gpu", True),
            confidence_threshold=get_nested(
                self.config, "ocr.confidence_threshold", 0.6
            ),
        )

        self._table_processors: dict[int, TableProcessor] = {}
        self._table_regions: dict[int, TableRegion] = {}
        self._worker_threads = get_nested(self.config, "performance.worker_threads", 9)
        self._target_fps = get_nested(self.config, "vision.target_fps", 10)
        self._max_tables = get_nested(self.config, "vision.max_tables", 9)
        self._frame_skip = get_nested(self.config, "vision.frame_skip", 0)
        self._executor: Optional[ThreadPoolExecutor] = None

    def start(self) -> None:
        """Start the vision engine loop."""
        if self._running:
            logger.warning("Engine already running")
            return
        self._running = True
        self._executor = ThreadPoolExecutor(max_workers=self._worker_threads)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Vision engine started (target FPS: %d)", self._target_fps)

    def stop(self) -> None:
        """Stop the vision engine."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        logger.info("Vision engine stopped")

    def _run_loop(self) -> None:
        """Main processing loop."""
        frame_idx = 0
        while self._running:
            loop_start = time.perf_counter()
            try:
                result = self._process_frame()
                if result is not None:
                    frame_idx += 1
                    if (self._frame_skip == 0 or frame_idx % (self._frame_skip + 1) == 0):
                        if self.on_result is not None:
                            self.on_result(result)
                    self._update_fps(loop_start)
            except Exception as e:
                logger.exception("Frame processing error: %s", e)

            # Frame rate control
            elapsed = time.perf_counter() - loop_start
            sleep_time = (1.0 / self._target_fps) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _process_frame(self) -> Optional[VisionResult]:
        """Process one frame: capture, detect tables, process each."""
        # Capture screen
        full_frame = self._screen.capture(output_format="numpy")

        # Detect or use cached table regions
        if not self._table_regions:
            tables = self._table_detector.detect_tables(full_frame)
            if not tables:
                # Fallback: use full screen as single table
                h, w = full_frame.shape[:2]
                tables = [
                    TableRegion(
                        region=CaptureRegion(0, 0, w, h),
                        confidence=0.5,
                        table_id=0,
                    )
                ]
            for t in tables[: self._max_tables]:
                self._table_regions[t.table_id] = t
                if t.table_id not in self._table_processors:
                    self._table_processors[t.table_id] = TableProcessor(
                        table_region=t,
                        card_recognizer=self._card_recognizer,
                        ocr_engine=self._ocr_engine,
                        use_stability_filter=True,
                        stability_frames=get_nested(
                            self.config, "false_positive_filter.stability_frames", 2
                        ),
                    )

        # Process each table (parallel if executor exists, else sequential)
        results: dict[int, TableState] = {}
        if self._executor is not None:
            futures = {}
            for tid, region in self._table_regions.items():
                x, y = region.x, region.y
                w, h = region.width, region.height
                crop = full_frame[y : y + h, x : x + w]
                proc = self._table_processors[tid]
                futures[self._executor.submit(proc.process_frame, crop)] = tid
            for future in as_completed(futures):
                tid = futures[future]
                try:
                    state = future.result()
                    results[tid] = state
                except Exception as e:
                    logger.warning("Table %d processing failed: %s", tid, e)
        else:
            for tid, region in self._table_regions.items():
                x, y = region.x, region.y
                w, h = region.width, region.height
                crop = full_frame[y : y + h, x : x + w]
                proc = self._table_processors[tid]
                try:
                    state = proc.process_frame(crop)
                    results[tid] = state
                except Exception as e:
                    logger.warning("Table %d processing failed: %s", tid, e)

        fps = self._get_current_fps()
        return VisionResult(
            tables=results,
            fps=fps,
            frame_timestamp=time.time(),
        )

    def _update_fps(self, frame_start: float) -> None:
        elapsed = time.perf_counter() - frame_start
        self._frame_times.append(1.0 / elapsed if elapsed > 0 else 0)
        if len(self._frame_times) > self._max_fps_history:
            self._frame_times.pop(0)

    def _get_current_fps(self) -> float:
        if not self._frame_times:
            return 0.0
        return sum(self._frame_times) / len(self._frame_times)

    def set_table_regions(self, regions: list[TableRegion]) -> None:
        """Manually set table regions (skip auto-detection)."""
        self._table_regions.clear()
        self._table_processors.clear()
        for r in regions[: self._max_tables]:
            self._table_regions[r.table_id] = r
            self._table_processors[r.table_id] = TableProcessor(
                table_region=r,
                card_recognizer=self._card_recognizer,
                ocr_engine=self._ocr_engine,
            )

    def reset_table_detection(self) -> None:
        """Force re-detection of tables on next frame."""
        self._table_regions.clear()
        self._table_processors.clear()

    def process_single_frame(self) -> VisionResult:
        """
        Process a single frame (synchronous, for testing).
        Does not use the background loop.
        """
        result = self._process_frame()
        return result or VisionResult()
