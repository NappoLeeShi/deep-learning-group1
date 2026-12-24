"""Inference, checkpoint loading, and run-discovery utilities for the Lab 1 MLP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.lab.lab_1.src.models import MLP
from src.lab.lab_1.src.training.checkpoint import load_checkpoint


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve an execution device with automatic CPU fallback when CUDA is unavailable."""
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return device

    normalized = device.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: {device}")


def load_trained_mlp(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[MLP, dict[str, Any]]:
    """Construct an `MLP` from saved checkpoint metadata and restore its trained weights."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    resolved_device = resolve_device(device)
    meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(meta, dict) or "config" not in meta:
        raise KeyError(f"Checkpoint {ckpt_path} is missing 'config' metadata.")

    cfg = dict(meta["config"])
    model = MLP(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=tuple(int(dim) for dim in cfg["hidden_dims"]),
        output_dim=int(cfg["output_dim"]),
        activation=str(cfg["activation"]),
        dropout=float(cfg.get("dropout", 0.0)),
    )
    saved = load_checkpoint(ckpt_path, model=model, device=resolved_device)
    model = model.to(resolved_device)
    model.eval()
    return model, saved


def predict_probabilities(
    model: nn.Module,
    inputs: torch.Tensor,
    device: str | torch.device = "auto",
    *,
    batch_size: int = 256,
) -> torch.Tensor:
    """Run batched forward inference under `torch.no_grad()` and return CPU softmax probabilities."""
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor.")
    if inputs.ndim != 2 or len(inputs) == 0:
        raise ValueError("inputs must be a non-empty 2D tensor [N, D].")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    model.eval()

    batches: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(resolved_device)
            logits = model(batch)
            batches.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(batches, dim=0)


def predict(
    model: nn.Module,
    inputs: torch.Tensor,
    device: str | torch.device = "auto",
    *,
    batch_size: int = 256,
) -> torch.Tensor:
    """Return predicted class indices `[N]` (`torch.int64` on CPU) for flattened input tensors."""
    probabilities = predict_probabilities(
        model,
        inputs,
        device=device,
        batch_size=batch_size,
    )
    return probabilities.argmax(dim=1)


def discover_saved_runs(outputs_dir: str | Path) -> list[dict[str, Any]]:
    """Dynamically discover baseline and experiment runs with saved checkpoints and histories.

    Current layout (``scripts/train.py`` / ``Trainer``)::

        outputs/baseline/checkpoints/best.pt
        outputs/experiments/<run>/checkpoints/best.pt
        outputs/results/baseline/training_history.json
        outputs/results/experiments/<run>/training_history.json
    """
    root = Path(outputs_dir)
    results_root = root / "results"
    runs: list[dict[str, Any]] = []

    baseline_ckpt = root / "baseline" / "checkpoints" / "best.pt"
    baseline_hist = results_root / "baseline" / "training_history.json"
    if not baseline_hist.is_file():
        fallback_hist = results_root / "baseline" / "baseline_training_history.json"
        if fallback_hist.is_file():
            baseline_hist = fallback_hist
    if baseline_ckpt.is_file() and baseline_hist.is_file():
        runs.append(
            {
                "run": "baseline",
                "is_baseline": True,
                "checkpoint_path": baseline_ckpt,
                "history_path": baseline_hist,
            }
        )

    exp_root = root / "experiments"
    exp_res_dir = results_root / "experiments"
    if exp_root.is_dir() and exp_res_dir.is_dir():
        for run_dir in sorted(exp_root.iterdir(), key=lambda p: p.name):
            if not run_dir.is_dir():
                continue
            ckpt_path = run_dir / "checkpoints" / "best.pt"
            hist_path = exp_res_dir / run_dir.name / "training_history.json"
            if ckpt_path.is_file() and hist_path.is_file():
                runs.append(
                    {
                        "run": run_dir.name,
                        "is_baseline": False,
                        "checkpoint_path": ckpt_path,
                        "history_path": hist_path,
                    }
                )

    if not runs:
        raise FileNotFoundError(f"No valid checkpoint/history run pairs found under {root}.")
    return runs
