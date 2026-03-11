"""
Configuration loader for the poker vision engine.
"""

import os
from pathlib import Path
from typing import Any, Optional

import yaml


def load_config(config_path: Optional[str] = None) -> dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        base_dir = Path(__file__).resolve().parent.parent
        config_path = base_dir / "config" / "vision_config.yaml"

    config_path = Path(config_path)
    if not config_path.exists():
        return _default_config()

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config or _default_config()


def _default_config() -> dict[str, Any]:
    """Return default configuration."""
    return {
        "vision": {
            "max_tables": 9,
            "target_fps": 10,
            "frame_skip": 0,
        },
        "screen_capture": {
            "monitor_index": 0,
            "dpi_aware": True,
            "region_override": None,
        },
        "table_detection": {
            "min_table_area": 50000,
            "aspect_ratio_min": 1.2,
            "aspect_ratio_max": 2.0,
        },
        "card_recognition": {
            "confidence_threshold": 0.75,
            "nms_distance": 30,
            "scale_factors": [0.8, 0.9, 1.0, 1.1, 1.2],
        },
        "ocr": {
            "engine": "easyocr",
            "languages": ["en"],
            "gpu": True,
            "confidence_threshold": 0.6,
        },
        "false_positive_filter": {
            "stability_frames": 2,
            "smoothing_window": 3,
        },
        "performance": {
            "worker_threads": 9,
            "frame_queue_size": 2,
        },
    }


def get_nested(config: dict, key_path: str, default: Any = None) -> Any:
    """Get nested config value by dot-separated path."""
    keys = key_path.split(".")
    value = config
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
        if value is None:
            return default
    return value
