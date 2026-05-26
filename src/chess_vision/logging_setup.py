"""Logging setup for chess_vision.

Centralizes logging configuration so the main loop stays clean.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

_LOGGER_NAME = "chess_vision"
_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def setup_logging(level: Optional[str], log_file: Optional[str]) -> logging.Logger:
    """Configure and return the app logger.

    Expects settings to come from config/config.yml.
    """
    if level is None:
        level = "INFO"

    level_upper = level.strip().upper()
    if level_upper not in _VALID_LEVELS:
        raise ValueError(f"Invalid log_level: {level!r}. Use one of: {sorted(_VALID_LEVELS)}")

    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging._nameToLevel[level_upper])
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_file = (log_file or "").strip()
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
