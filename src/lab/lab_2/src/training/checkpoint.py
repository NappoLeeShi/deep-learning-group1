"""Checkpoint saving/loading and meta.json validation for Lab 2 (D-8).

All ``.pt`` payloads contain only tensors, dicts, lists, strings, numbers, booleans,
and None, so every checkpoint loads safely with ``torch.load(..., weights_only=True)``.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from src.lab.lab_2.src.models.model import build_model
from src.lab.lab_2.src.utils.device import resolve_device

REQUIRED_META_KEYS = (
    "run_id",
    "model_name",
    "strategy",
    "epoch",
    "best_val_metric",
    "seed",
    "hyperparameters",
    "created_at",
)


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    epoch: int,
    config: Any = None,
    optimizer: Optimizer | None = None,
    best_metric: float | None = None,
    best_epoch: int | None = None,
    history: list[dict[str, Any]] | None = None,
) -> Path:
    """Save a weights_only-safe checkpoint dictionary to ``path``.

    Pass ``optimizer`` only for ``last_model.pt`` (resume); keep ``best_model.pt``
    lightweight (model weights + primitive metadata only).
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if config is None:
        config_dict: dict[str, Any] = {}
    elif hasattr(config, "to_dict"):
        config_dict = config.to_dict()
    else:
        config_dict = dict(config)

    checkpoint: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "config": config_dict,
        "best_metric": None if best_metric is None else float(best_metric),
        "best_epoch": None if best_epoch is None else int(best_epoch),
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if history is not None:
        checkpoint["history"] = list(history)

    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint with ``weights_only=True`` into model (and optional optimizer).

    Raises explicit errors for missing files, missing keys, or shape/architecture mismatch.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint (missing 'model_state_dict'): {checkpoint_path}")

    # Raises RuntimeError with explicit key/shape details on mismatch.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    if optimizer is not None:
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no 'optimizer_state_dict' (resume requires last_model.pt)"
            )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    model.to(device)
    return checkpoint


def validate_meta(meta: Any) -> dict[str, Any]:
    """Validate required meta.json fields and raise ValueError on schema drift."""
    if not isinstance(meta, dict):
        raise ValueError("meta.json must contain a JSON object")
    missing = [key for key in REQUIRED_META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"meta.json missing required keys: {missing}")

    best_val_metric = meta["best_val_metric"]
    if not isinstance(best_val_metric, dict) or "name" not in best_val_metric or "value" not in best_val_metric:
        raise ValueError("meta.json 'best_val_metric' must be {'name': ..., 'value': ...}")
    hyperparameters = meta["hyperparameters"]
    if not isinstance(hyperparameters, dict) or "lr" not in hyperparameters or "batch_size" not in hyperparameters:
        raise ValueError("meta.json 'hyperparameters' must include 'lr' and 'batch_size'")

    try:
        parsed_time = datetime.fromisoformat(str(meta["created_at"]))
    except ValueError as exc:
        raise ValueError(f"meta.json 'created_at' is not ISO 8601: {meta['created_at']!r}") from exc
    if parsed_time.tzinfo is None:
        raise ValueError("meta.json 'created_at' must include a timezone offset")

    return meta


def load_meta(checkpoint_or_dir: str | Path) -> dict[str, Any]:
    """Load and validate companion ``meta.json`` for a checkpoint file or run directory."""
    path = Path(checkpoint_or_dir)
    meta_path = path if path.name == "meta.json" else (
        (path / "meta.json") if (path.is_dir() or path.suffix != ".pt") else (path.parent / "meta.json")
    )
    if not meta_path.is_file():
        raise FileNotFoundError(f"meta.json not found: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    return validate_meta(meta)


def load_model_from_checkpoint(
    checkpoint_or_dir: str | Path,
    *,
    device: str | torch.device = "auto",
    expected_model_name: str | None = None,
    use_last: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a model offline from meta.json and load checkpoint weights (no download).

    Use this from notebooks, error analysis, or final test evaluation scripts:
        model, meta = load_model_from_checkpoint(".../outputs/checkpoints/<run_id>")

    Args:
        checkpoint_or_dir: Path to a ``.pt`` file or a run checkpoint directory.
        device: Target device ('auto' defaults to CUDA if available else CPU).
        expected_model_name: Optional architecture check against meta.json.
        use_last: If loading from a directory, load ``last_model.pt`` instead of ``best_model.pt``.
    """
    path = Path(checkpoint_or_dir)
    if path.is_dir() or path.suffix != ".pt":
        checkpoint_dir = path
        pt_path = checkpoint_dir / ("last_model.pt" if use_last else "best_model.pt")
    else:
        pt_path = path
        checkpoint_dir = path.parent

    meta = load_meta(checkpoint_dir)
    model_name = meta["model_name"]

    if expected_model_name is not None and model_name != expected_model_name:
        raise ValueError(
            f"Checkpoint model_name {model_name!r} does not match expected {expected_model_name!r}"
        )

    target_device = resolve_device(device)
    num_classes = int(meta.get("num_classes", 6))
    strategy = meta.get("strategy", "feature_extraction")

    # Always pretrained=False: weights come from the checkpoint, never from the network.
    model = build_model(
        model_name,
        num_classes=num_classes,
        strategy=strategy,
        pretrained=False,
    )
    load_checkpoint(pt_path, model=model, device=target_device)
    model.to(target_device)
    model.eval()
    return model, meta
