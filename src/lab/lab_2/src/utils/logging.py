"""Run-scoped logging, JSONL metrics, run IDs, and TensorBoard logging for Lab 2.

Layout per run (D-8):
    <output_root>/logs/<run_id>/train.log
    <output_root>/logs/<run_id>/metrics.jsonl
    <output_root>/logs/<run_id>/tensorboard/
"""

import json
import logging
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

_EXPERIMENT_ID_PATTERN = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")
_RUN_ID_PATTERN = re.compile(r"^\d{8}_\d{6}_[a-z0-9]+(_[a-z0-9]+)*$")


def is_valid_run_id(run_id: str) -> bool:
    """Return True if run_id follows YYYYMMDD_HHMMSS_<experiment_id>."""
    return isinstance(run_id, str) and bool(_RUN_ID_PATTERN.match(run_id))


def generate_run_id(
    experiment_id: str,
    check_dirs: Iterable[str | Path] = (),
) -> str:
    """Create a run_id ``YYYYMMDD_HHMMSS_<experiment_id>`` avoiding directory collisions."""
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_PATTERN.match(experiment_id):
        raise ValueError(
            "experiment_id must be a non-empty snake_case string (lowercase letters, digits, underscores), "
            f"got {experiment_id!r}"
        )
    base = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{experiment_id}"
    directories = [Path(d) for d in check_dirs]
    candidate = base
    counter = 1
    while any((directory / candidate).exists() for directory in directories):
        candidate = f"{base}_{counter:02d}"
        counter += 1
    return candidate


def setup_logger(
    run_id: str,
    log_dir: str | Path,
    log_level: int = logging.INFO,
) -> logging.Logger:
    """Create or return the run-scoped logger writing to ``<log_dir>/train.log``.

    Repeated calls for the same run do not add duplicate file or console handlers.
    Each run_id gets its own logger namespace with propagate=False.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    run_log_dir = Path(log_dir)
    run_log_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_log_dir / "train.log").resolve()

    logger_name = f"lab2.run.{run_id}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(log_level)
    logger.propagate = False

    target_file_handler = None
    has_console_handler = False

    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            if Path(handler.baseFilename).resolve() == log_file:
                target_file_handler = handler
            else:
                # Close stale file handlers for this run-scoped logger only.
                logger.removeHandler(handler)
                handler.close()
        elif isinstance(handler, logging.StreamHandler):
            if getattr(handler, "_lab2_console_handler", False):
                has_console_handler = True

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if target_file_handler is None:
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler._lab2_console_handler = True  # type: ignore[attr-defined]
        console_handler.setFormatter(formatter)
        console_handler.setLevel(log_level)
        logger.addHandler(console_handler)

    return logger


def close_logger(logger: logging.Logger) -> None:
    """Flush, close, and remove all handlers from a logger so nothing leaks or re-opens."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
        finally:
            handler.close()
            logger.removeHandler(handler)


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one JSON line to metrics.jsonl and flush immediately."""
    jsonl_path = Path(path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a dictionary to pretty-printed JSON (used for meta.json)."""
    json_path = Path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, ensure_ascii=False)
    return json_path


class TensorBoardLogger:
    """Thin wrapper around torch.utils.tensorboard.SummaryWriter for per-epoch scalars."""

    def __init__(self, log_dir: str | Path) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise ImportError(
                "TensorBoard logging requires the 'tensorboard' package. "
                "Install Lab 2 dependencies from requirements.txt in the Lab 2 venv."
            ) from exc

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self._closed = False

    def log_epoch(self, metrics: Any) -> None:
        """Log train/val loss & accuracy, val precision/recall/macro-F1, and LR for an epoch."""
        data = metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)
        step = int(data["epoch"])
        self.writer.add_scalar("Loss/train", float(data["train_loss"]), step)
        self.writer.add_scalar("Loss/val", float(data["val_loss"]), step)
        self.writer.add_scalar("Accuracy/train", float(data["train_accuracy"]), step)
        self.writer.add_scalar("Accuracy/val", float(data["val_accuracy"]), step)
        self.writer.add_scalar("Precision/val", float(data["val_precision"]), step)
        self.writer.add_scalar("Recall/val", float(data["val_recall"]), step)
        self.writer.add_scalar("MacroF1/val", float(data["val_macro_f1"]), step)
        self.writer.add_scalar("LearningRate", float(data["learning_rate"]), step)
        self.writer.flush()

    def log_run_info(self, text: str, tag: str = "run/config") -> None:
        """Log a short text summary of the run configuration."""
        if not self._closed:
            self.writer.add_text(tag, text, global_step=0)
            self.writer.flush()

    def close(self) -> None:
        """Flush and close the underlying SummaryWriter (idempotent)."""
        if not self._closed:
            self.writer.flush()
            self.writer.close()
            self._closed = True

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
