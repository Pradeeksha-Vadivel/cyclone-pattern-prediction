"""Shared utility helpers for logging, file I/O, and cyclone scale mapping."""

import json
import logging
from pathlib import Path
from typing import Any

from src.config import (
    CYCLONE_CATEGORIES,
    LOGS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)


def ensure_directories() -> None:
    """Create all expected project data, model, and output directories."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        LOGS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Return a configured logger writing to console and optionally a file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOGS_DIR / log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_json(data: dict[str, Any], path: Path) -> None:
    """Serialize a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def wind_speed_to_category(wind_knots: float) -> str:
    """Map maximum sustained wind speed (knots) to a cyclone category label."""
    thresholds = [
        (34, CYCLONE_CATEGORIES[0]),
        (64, CYCLONE_CATEGORIES[1]),
        (83, CYCLONE_CATEGORIES[2]),
        (96, CYCLONE_CATEGORIES[3]),
        (113, CYCLONE_CATEGORIES[4]),
        (137, CYCLONE_CATEGORIES[5]),
    ]
    for upper_bound, label in thresholds:
        if wind_knots < upper_bound:
            return label
    return CYCLONE_CATEGORIES[6]
