"""Application logging utilities for Lab 1."""

import logging
from datetime import datetime
from pathlib import Path

# Every Lab 1 training run log is written to src/lab/lab_1/logs.
LAB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = LAB_ROOT / "logs"


def setup_logger(
    name: str = "lab1",
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a logger that writes to a timestamped file in ``src/lab/lab_1/logs``.

    ``log_dir`` is accepted for backward compatibility but ignored so that all
    training logs are centralized in ``DEFAULT_LOG_DIR``.
    """
    log_path = DEFAULT_LOG_DIR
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
