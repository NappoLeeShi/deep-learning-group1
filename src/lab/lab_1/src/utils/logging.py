
"""Application logging utilities for Lab 1."""

import logging
from datetime import datetime
from pathlib import Path


def setup_logger(
    name: str = "lab1",
    log_dir: str | Path = "logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a logger that writes to a timestamped log file."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
    file_path = log_path / f"{timestamp}-run.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Avoid adding duplicate handlers when setup_logger is called again.
    if not logger.handlers:
        handler = logging.FileHandler(file_path, encoding="utf-8")
        handler.setLevel(level)

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)

        logger.addHandler(handler)

    return logger
