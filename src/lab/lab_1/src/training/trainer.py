
"""Training and evaluation utilities for the FashionMNIST MLP."""

from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.lab.lab_1.src.configs.training_config import TrainingConfig
from src.lab.lab_1.src.utils.logging import setup_logger
from .metrics import EpochMetrics, TrainingHistory


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    *,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch.

    Returns:
        Average loss and accuracy for the epoch.
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        # Reset gradients from the previous batch.
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation.
        logits = model(images)

        # Cross-Entropy Loss.
        loss = criterion(logits, labels)

        # Backpropagation using PyTorch Autograd.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Training dataloader is empty")

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model without updating its parameters."""
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size

    if total == 0:
        raise ValueError("Evaluation dataloader is empty")

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


class Trainer:
    """Manage the complete MLP training process."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        *,
        output_dir: str | Path,
    ) -> None:
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)

        if config.device == "auto":
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
        elif config.device == "cuda" and not torch.cuda.is_available():
            device_type = "cpu"
        else:
            device_type = config.device

        self.device = torch.device(device_type)
        self.model = model.to(self.device)

        # CrossEntropyLoss expects raw logits, not Softmax probabilities.
        self.criterion = nn.CrossEntropyLoss()

        if config.optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
        elif config.optimizer_name == "sgd":
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer: {config.optimizer_name}"
            )

        self.history = TrainingHistory(records=[])

        self.logger = setup_logger(
            name=f"lab1.trainer.{id(self)}",
            log_dir=self.output_dir / "logs",
        )
        self.logger.info(
            "Initialized Trainer | device=%s | epochs=%d | optimizer=%s | lr=%s | output_dir=%s",
            self.device,
            self.config.epochs,
            self.config.optimizer_name,
            self.config.learning_rate,
            self.output_dir,
        )

    def _get_checkpoint_metric(self, metrics: EpochMetrics) -> float:
        """Get the validation metric used to select the best checkpoint."""
        if self.config.checkpoint_metric == "val_loss":
            if metrics.val_loss is None:
                raise ValueError("Validation loss is required")
            return metrics.val_loss

        if self.config.checkpoint_metric == "val_accuracy":
            if metrics.val_accuracy is None:
                raise ValueError("Validation accuracy is required")
            return metrics.val_accuracy

        raise ValueError(
            f"Unsupported checkpoint metric: "
            f"{self.config.checkpoint_metric}"
        )

    def _is_improved(self, current: float, best: float | None) -> bool:
        if best is None:
            return True

        if self.config.checkpoint_mode == "min":
            return current < best

        return current > best

    def fit(self) -> TrainingHistory:
        """Run training for the configured number of epochs."""
        # Imported here because checkpoint.py is implemented separately.
        from .checkpoint import save_checkpoint

        best_metric = None
        best_epoch = None

        for epoch in range(1, self.config.epochs + 1):
            start_time = time.perf_counter()

            train_loss, train_accuracy = train_one_epoch(
                self.model,
                self.train_loader,
                self.criterion,
                self.optimizer,
                device=self.device,
            )

            val_loss, val_accuracy = evaluate(
                self.model,
                self.val_loader,
                self.criterion,
                device=self.device,
            )

            elapsed = time.perf_counter() - start_time
            learning_rate = self.optimizer.param_groups[0]["lr"]

            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                learning_rate=learning_rate,
                elapsed_seconds=elapsed,
            )

            self.history.append(metrics)

            current_metric = self._get_checkpoint_metric(metrics)
            improved = self._is_improved(current_metric, best_metric)

            if improved:
                best_metric = current_metric
                best_epoch = epoch
                self.history.best_metric = best_metric
                self.history.best_epoch = best_epoch

            # Log sau một khoảng nhất định, và luôn trả về log đầu tiên hoặc epoch cuối
            should_log = (
                epoch == 1
                or epoch % self.config.log_every_n_epochs == 0
                or improved
                or epoch == self.config.epochs
            )
            if should_log:
                self.logger.info(
                    "Epoch [%d/%d] | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f | lr=%.6g | elapsed=%.2fs%s",
                    epoch,
                    self.config.epochs,
                    train_loss,
                    train_accuracy,
                    val_loss,
                    val_accuracy,
                    learning_rate,
                    elapsed,
                    " | best=True" if improved else "",
                )

            # Save the latest model after every epoch.
            save_checkpoint(
                self.output_dir / "checkpoints" / "last.pt",
                model=self.model,
                optimizer=self.optimizer,
                config=self.config,
                epoch=epoch,
                history=self.history.to_records(),
                best_metric=best_metric,
                best_epoch=best_epoch,
            )

            # Save the best model only when the validation metric improves.
            if improved:
                save_checkpoint(
                    self.output_dir / "checkpoints" / "best.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    config=self.config,
                    epoch=epoch,
                    history=self.history.to_records(),
                    best_metric=best_metric,
                    best_epoch=best_epoch,
                )

            print(
                f"Epoch [{epoch}/{self.config.epochs}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy:.4f}"
            )

        self.logger.info(
            "Training completed | best_epoch=%s | best_metric=%s",
            best_epoch,
            f"{best_metric:.4f}" if best_metric is not None else "None",
        )

        return self.history
