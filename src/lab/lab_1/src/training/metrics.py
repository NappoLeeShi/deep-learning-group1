
"""Metrics and training history utilities."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics recorded after one training epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float | None
    val_accuracy: float | None
    learning_rate: float
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if self.epoch <= 0:
            raise ValueError("epoch must be positive")

        if self.train_loss < 0:
            raise ValueError("train_loss cannot be negative")

        if not 0 <= self.train_accuracy <= 1:
            raise ValueError("train_accuracy must be between 0 and 1")

        if self.val_loss is not None and self.val_loss < 0:
            raise ValueError("val_loss cannot be negative")

        if self.val_accuracy is not None:
            if not 0 <= self.val_accuracy <= 1:
                raise ValueError(
                    "val_accuracy must be between 0 and 1"
                )

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to a serializable dictionary."""
        return asdict(self)


@dataclass
class TrainingHistory:
    """Store metrics from all completed training epochs."""

    records: list[EpochMetrics]
    best_epoch: int | None = None
    best_metric: float | None = None

    def append(self, metrics: EpochMetrics) -> None:
        """Append metrics while preserving epoch order."""

        if self.records:
            last_epoch = self.records[-1].epoch

            if metrics.epoch <= last_epoch:
                raise ValueError(
                    "Epoch numbers must be strictly increasing"
                )

        self.records.append(metrics)

    def to_records(self) -> list[dict[str, Any]]:
        """Convert all records into serializable dictionaries."""
        return [
            record.to_dict()
            for record in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def train_losses(self) -> list[float]:
        return [
            record.train_loss
            for record in self.records
        ]

    @property
    def val_losses(self) -> list[float | None]:
        return [
            record.val_loss
            for record in self.records
        ]

    @property
    def train_accuracies(self) -> list[float]:
        return [
            record.train_accuracy
            for record in self.records
        ]

    @property
    def val_accuracies(self) -> list[float | None]:
        return [
            record.val_accuracy
            for record in self.records
        ]
