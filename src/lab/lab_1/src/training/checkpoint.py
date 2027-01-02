
"""Save and load model checkpoints."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    config: Any,
    epoch: int,
    history: list[dict[str, Any]],
    best_metric: float | None,
    best_epoch: int | None,
) -> Path:
    """Save model, optimizer, configuration, and training history."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": (
            config.__dict__
            if hasattr(config, "__dict__")
            else config
        ),
        "history": history,
        "best_metric": best_metric,
        "best_epoch": best_epoch,
    }

    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into a model and optionally an optimizer."""
    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    model.to(device)

    return checkpoint
