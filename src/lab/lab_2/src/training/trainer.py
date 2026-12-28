"""Training and validation loops with early stopping, TensorBoard, and checkpoints.

Scope (D-7/D-8): Trainer only receives train and validation loaders; it never
accepts or touches a test loader and never writes test metrics.
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.lab.lab_2.src.configs.training_config import TrainingConfig
from src.lab.lab_2.src.data.splitting import CLASS_NAMES
from src.lab.lab_2.src.models.model import build_model
from src.lab.lab_2.src.models.strategies import apply_batchnorm_policy
from src.lab.lab_2.src.training.checkpoint import load_checkpoint, save_checkpoint
from src.lab.lab_2.src.training.metrics import (
    EpochMetrics,
    TrainingHistory,
    compute_macro_classification_metrics,
)
from src.lab.lab_2.src.utils.device import resolve_device
from src.lab.lab_2.src.utils.logging import (
    TensorBoardLogger,
    append_jsonl,
    close_logger,
    generate_run_id,
    is_valid_run_id,
    setup_logger,
    write_json,
)
from src.lab.lab_2.src.utils.seed import set_seed

LAB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = LAB_ROOT / "outputs"


def build_optimizer(model: nn.Module, config: TrainingConfig) -> Optimizer:
    """Build AdamW strictly on parameters with ``requires_grad=True`` (D-6)."""
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found. Apply a training strategy before building the optimizer.")
    if config.optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {config.optimizer_name!r} (only 'adamw' is approved)")
    return torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    *,
    device: str | torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Train for one epoch and return ``(average_loss, accuracy)``.

    Enforces D-5 after ``model.train()`` by keeping frozen-parameter BatchNorm
    modules in eval mode so frozen running statistics never update.
    """
    device = resolve_device(device)
    model.train()
    apply_batchnorm_policy(model, training=True)

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device=device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_n = labels.size(0)
        total_loss += loss.item() * batch_n
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_n

    if total == 0:
        raise ValueError("Training dataloader is empty")

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    *,
    device: str | torch.device,
    num_classes: int = 6,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate on a validation loader under no_grad and eval mode.

    Returns ``{"loss", "accuracy", "precision", "recall", "macro_f1"}`` where
    precision/recall/macro-F1 use macro averaging across ``num_classes`` (D-7).
    Restores the model's previous training mode afterwards.
    """
    device = resolve_device(device)
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    try:
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                images = images.to(device)
                labels = labels.to(device=device, dtype=torch.long)
                logits = model(images)
                loss = criterion(logits, labels)

                batch_n = labels.size(0)
                total_loss += loss.item() * batch_n
                total += batch_n
                all_preds.append(logits.argmax(dim=1).cpu())
                all_targets.append(labels.cpu())
    finally:
        if was_training:
            model.train()
            apply_batchnorm_policy(model, training=True)

    if total == 0:
        raise ValueError("Evaluation dataloader is empty")

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    cls_metrics = compute_macro_classification_metrics(targets, preds, num_classes=num_classes)

    return {
        "loss": total_loss / total,
        "accuracy": cls_metrics["accuracy"],
        "precision": cls_metrics["precision"],
        "recall": cls_metrics["recall"],
        "macro_f1": cls_metrics["macro_f1"],
    }


class Trainer:
    """Manage one Lab 2 training run with early stopping and run-scoped artifacts."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        *,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        if not isinstance(config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig")

        self.config = config
        self.model_name = config.model_name
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)

        log_root = self.output_dir / "logs"
        ckpt_root = self.output_dir / "checkpoints"
        if run_id is not None:
            if not is_valid_run_id(run_id):
                raise ValueError(
                    f"run_id must follow YYYYMMDD_HHMMSS_<experiment_id>, got {run_id!r}"
                )
            self.run_id = run_id
        else:
            exp_id = experiment_id if experiment_id is not None else f"{config.model_name}_{config.strategy}"
            self.run_id = generate_run_id(exp_id, check_dirs=(log_root, ckpt_root))

        self.log_dir = log_root / self.run_id
        self.tensorboard_dir = self.log_dir / "tensorboard"
        self.checkpoint_dir = ckpt_root / self.run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.log_file_path = self.log_dir / "train.log"
        self.metrics_jsonl_path = self.log_dir / "metrics.jsonl"
        self.best_checkpoint_path = self.checkpoint_dir / "best_model.pt"
        self.last_checkpoint_path = self.checkpoint_dir / "last_model.pt"
        self.meta_path = self.checkpoint_dir / "meta.json"

        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = build_optimizer(self.model, config)
        self.history = TrainingHistory(records=[])
        self.best_metric: float | None = None
        self.best_epoch: int | None = None
        self.tb_logger: TensorBoardLogger | None = None
        self._closed = False

        self.train_samples = self._dataset_size(self.train_loader)
        self.val_samples = self._dataset_size(self.val_loader)
        self.total_parameters = sum(p.numel() for p in self.model.parameters())
        self.trainable_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.logger = setup_logger(self.run_id, self.log_dir)
        self.logger.info(
            "Run started | run_id=%s | model_name=%s | strategy=%s | seed=%d | device=%s | "
            "batch_size=%d | learning_rate=%g | weight_decay=%g | epochs=%d | optimizer=%s | "
            "early_stopping_patience=%d | checkpoint_metric=%s (%s) | train_samples=%s | "
            "val_samples=%s | total_params=%d | trainable_params=%d",
            self.run_id,
            self.model_name,
            config.strategy,
            config.seed,
            self.device,
            config.batch_size,
            config.learning_rate,
            config.weight_decay,
            config.epochs,
            config.optimizer_name,
            config.early_stopping_patience,
            config.checkpoint_metric,
            config.checkpoint_mode,
            self.train_samples,
            self.val_samples,
            self.total_parameters,
            self.trainable_parameters,
        )
        self._write_meta(epoch=0)

    @staticmethod
    def _dataset_size(loader: DataLoader) -> int | None:
        dataset = getattr(loader, "dataset", None)
        if dataset is None:
            return None
        try:
            return len(dataset)
        except TypeError:
            return None

    def _is_improved(self, current: float, best: float | None) -> bool:
        if best is None:
            return True
        if self.config.checkpoint_mode == "min":
            return current < best
        return current > best

    def _write_meta(self, epoch: int) -> None:
        meta = {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "strategy": self.config.strategy,
            "epoch": int(epoch),
            "best_epoch": self.best_epoch,
            "best_val_metric": {
                "name": self.config.checkpoint_metric,
                "value": self.best_metric,
            },
            "seed": self.config.seed,
            "hyperparameters": {
                "lr": self.config.learning_rate,
                "batch_size": self.config.batch_size,
                "epochs": self.config.epochs,
                "optimizer": self.config.optimizer_name,
                "weight_decay": self.config.weight_decay,
                "early_stopping_patience": self.config.early_stopping_patience,
                "scheduler": None,
            },
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "num_classes": self.config.num_classes,
            "class_names": list(CLASS_NAMES),
            "checkpoint_metric": self.config.checkpoint_metric,
            "checkpoint_mode": self.config.checkpoint_mode,
            "pretrained": self.config.pretrained,
            "dataset": {
                "name": "Intel Image Classification",
                "train_samples": self.train_samples,
                "val_samples": self.val_samples,
            },
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "best_checkpoint": "best_model.pt",
            "last_checkpoint": "last_model.pt",
        }
        write_json(self.meta_path, meta)

    def resume_from(self, checkpoint_path: str | Path) -> int:
        """Load model/optimizer/history/best metric from a last_model.pt checkpoint."""
        checkpoint = load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            device=self.device,
        )
        self.history = TrainingHistory(
            records=[
                EpochMetrics(**record)
                for record in checkpoint.get("history", [])
            ],
            best_epoch=checkpoint.get("best_epoch"),
            best_metric=checkpoint.get("best_metric"),
        )
        self.best_metric = checkpoint.get("best_metric")
        self.best_epoch = checkpoint.get("best_epoch")
        start_epoch = int(checkpoint.get("epoch", 0))
        self.logger.info("Resumed from %s at epoch %d", checkpoint_path, start_epoch)
        return start_epoch

    def fit(self, *, start_epoch: int | None = None) -> TrainingHistory:
        """Run training with early stopping, TensorBoard, JSONL, and best/last checkpoints.

        SummaryWriter and logger handlers are always closed in ``finally`` (both on
        normal completion/early stopping and on exception).
        """
        if self._closed:
            raise RuntimeError("Trainer.fit() was already called; create a new Trainer for another run")

        first_epoch = 1 if start_epoch is None else int(start_epoch) + 1
        epochs_without_improvement = 0
        if self.history.records and self.history.best_metric is not None:
            # Count trailing non-improving epochs for resumed runs.
            best_idx = max(
                i for i, r in enumerate(self.history.records) if r.epoch == self.best_epoch
            ) if self.best_epoch is not None else -1
            epochs_without_improvement = max(0, len(self.history.records) - 1 - best_idx)

        try:
            self.tb_logger = TensorBoardLogger(self.tensorboard_dir)
            self.tb_logger.log_run_info(yaml.safe_dump(self.config.to_dict(), sort_keys=False))

            for epoch in range(first_epoch, self.config.epochs + 1):
                start_time = time.perf_counter()

                train_loss, train_accuracy = train_one_epoch(
                    self.model,
                    self.train_loader,
                    self.criterion,
                    self.optimizer,
                    device=self.device,
                )
                val_metrics = evaluate(
                    self.model,
                    self.val_loader,
                    self.criterion,
                    device=self.device,
                    num_classes=self.config.num_classes,
                )

                elapsed = time.perf_counter() - start_time
                learning_rate = float(self.optimizer.param_groups[0]["lr"])
                metrics = EpochMetrics(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_accuracy=train_accuracy,
                    val_loss=val_metrics["loss"],
                    val_accuracy=val_metrics["accuracy"],
                    val_precision=val_metrics["precision"],
                    val_recall=val_metrics["recall"],
                    val_macro_f1=val_metrics["macro_f1"],
                    learning_rate=learning_rate,
                    elapsed_seconds=elapsed,
                )
                self.history.append(metrics)

                current_metric = float(getattr(metrics, self.config.checkpoint_metric))
                improved = self._is_improved(current_metric, self.best_metric)
                if improved:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    self.history.best_metric = self.best_metric
                    self.history.best_epoch = self.best_epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                append_jsonl(self.metrics_jsonl_path, metrics.to_dict())
                self.tb_logger.log_epoch(metrics)

                self.logger.info(
                    "Epoch [%d/%d] | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f | "
                    "val_precision=%.4f | val_recall=%.4f | val_macro_f1=%.4f | lr=%.6g | "
                    "elapsed=%.2fs | best=%s | no_improve=%d/%d",
                    epoch,
                    self.config.epochs,
                    train_loss,
                    train_accuracy,
                    metrics.val_loss,
                    metrics.val_accuracy,
                    metrics.val_precision,
                    metrics.val_recall,
                    metrics.val_macro_f1,
                    learning_rate,
                    elapsed,
                    improved,
                    epochs_without_improvement,
                    self.config.early_stopping_patience,
                )

                save_checkpoint(
                    self.last_checkpoint_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    config=self.config,
                    epoch=epoch,
                    history=self.history.to_records(),
                    best_metric=self.best_metric,
                    best_epoch=self.best_epoch,
                )
                if improved:
                    save_checkpoint(
                        self.best_checkpoint_path,
                        model=self.model,
                        config=self.config,
                        epoch=epoch,
                        best_metric=self.best_metric,
                        best_epoch=self.best_epoch,
                    )
                self._write_meta(epoch=epoch)

                print(
                    f"[{self.run_id}] Epoch [{epoch}/{self.config.epochs}] "
                    f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
                    f"val_loss={metrics.val_loss:.4f} val_acc={metrics.val_accuracy:.4f} "
                    f"val_macro_f1={metrics.val_macro_f1:.4f} | best={improved}"
                )

                if epochs_without_improvement >= self.config.early_stopping_patience:
                    self.logger.info(
                        "Early stopping at epoch %d (patience=%d, best_epoch=%s, best_%s=%s)",
                        epoch,
                        self.config.early_stopping_patience,
                        self.best_epoch,
                        self.config.checkpoint_metric,
                        f"{self.best_metric:.6f}" if self.best_metric is not None else "None",
                    )
                    print(f"Early stopping triggered at epoch {epoch} (best_epoch={self.best_epoch}).")
                    break

            self.logger.info(
                "Training finished | run_id=%s | epochs_completed=%d | best_epoch=%s | best_%s=%s",
                self.run_id,
                len(self.history),
                self.best_epoch,
                self.config.checkpoint_metric,
                f"{self.best_metric:.6f}" if self.best_metric is not None else "None",
            )
            return self.history
        finally:
            if self.tb_logger is not None:
                self.tb_logger.close()
            close_logger(self.logger)
            self._closed = True


def train_model(
    config: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    experiment_id: str | None = None,
    run_id: str | None = None,
) -> tuple[nn.Module, TrainingHistory]:
    """High-level API: build model with strategy, train one run, return (model, history).

    Never touches a test set. Pass ``pretrained=False`` in ``config`` only for offline tests.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    set_seed(config.seed)
    model = build_model(
        config.model_name,
        num_classes=config.num_classes,
        strategy=config.strategy,
        pretrained=config.pretrained,
    )
    set_seed(config.seed)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        output_dir=output_dir,
        experiment_id=experiment_id,
        run_id=run_id,
    )
    history = trainer.fit()
    return trainer.model, history
