
"""Structured JSONL logging for model training."""

import json
from pathlib import Path
from typing import Any, Mapping


class JsonlEpochLogger:
    """Write training metrics to a JSON Lines file."""

    def __init__(
        self,
        log_path: Path,
        *,
        log_every_n_epochs: int = 1,
    ) -> None:
        if log_every_n_epochs <= 0:
            raise ValueError(
                "log_every_n_epochs must be positive"
            )

        self.log_path = Path(log_path)
        self.log_every_n_epochs = log_every_n_epochs

        # Create parent directories automatically.
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def log(
        self,
        metrics: Mapping[str, Any],
        *,
        epoch: int,
        force: bool = False,
    ) -> None:
        """Write metrics when the configured interval is reached."""

        if epoch <= 0:
            raise ValueError("epoch must be positive")

        should_log = (
            epoch == 1
            or epoch % self.log_every_n_epochs == 0
            or force
        )

        if not should_log:
            return

        record = dict(metrics)
        record["epoch"] = epoch

        # Reject NaN and Infinity to keep JSON standards-compliant.
        serialized = json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
        )

        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(serialized + "\n")
