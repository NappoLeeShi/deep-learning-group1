"""Epoch metrics, training history, and macro-averaged validation metrics (D-7)."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics recorded after one epoch (train loss/acc, val loss/acc/prec/rec/macro-F1)."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_macro_f1: float
    learning_rate: float
    elapsed_seconds: float

    def __post_init__(self) -> None:
        if self.epoch <= 0:
            raise ValueError("epoch must be positive")
        if self.train_loss < 0 or self.val_loss < 0:
            raise ValueError("loss values cannot be negative")
        for name in ("train_accuracy", "val_accuracy", "val_precision", "val_recall", "val_macro_f1"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class TrainingHistory:
    """Ordered metrics from completed training epochs plus best-checkpoint tracking."""

    records: list[EpochMetrics]
    best_epoch: int | None = None
    best_metric: float | None = None

    def append(self, metrics: EpochMetrics) -> None:
        """Append metrics while preserving strictly increasing epoch numbers."""
        if self.records and metrics.epoch <= self.records[-1].epoch:
            raise ValueError("Epoch numbers must be strictly increasing")
        self.records.append(metrics)

    def to_records(self) -> list[dict[str, Any]]:
        """Convert all epoch records to serializable dictionaries."""
        return [record.to_dict() for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def train_losses(self) -> list[float]:
        return [r.train_loss for r in self.records]

    @property
    def val_losses(self) -> list[float]:
        return [r.val_loss for r in self.records]

    @property
    def train_accuracies(self) -> list[float]:
        return [r.train_accuracy for r in self.records]

    @property
    def val_accuracies(self) -> list[float]:
        return [r.val_accuracy for r in self.records]

    @property
    def val_macro_f1s(self) -> list[float]:
        return [r.val_macro_f1 for r in self.records]


def compute_macro_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int = 6,
) -> dict[str, float]:
    """Compute accuracy, macro precision, macro recall, and macro F1 over all classes.

    Uses ``labels=range(num_classes)`` and ``zero_division=0`` so classes missing from
    a tiny validation subset are still included in the macro average consistently.
    """
    true_arr = np.asarray(y_true)
    pred_arr = np.asarray(y_pred)
    if true_arr.size == 0 or true_arr.shape != pred_arr.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of matching shape")

    labels = list(range(num_classes))
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        true_arr,
        pred_arr,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    accuracy = float(np.mean(true_arr == pred_arr))
    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(macro_f1),
    }
