"""Train FashionMNIST MLP.

Usage from the repository root:

    python src/lab/lab_1/scripts/train.py --config src/lab/lab_1/configs/baseline.yaml
    python src/lab/lab_1/scripts/train.py --config src/lab/lab_1/configs/experiments/exp001.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Allow running this file directly without installing the repository as a package.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lab.lab_1.src.configs.training_config import TrainingConfig
from src.lab.lab_1.src.data.dataloaders import create_dataloaders
from src.lab.lab_1.src.data.preparation import load_processed_dataset
from src.lab.lab_1.src.models.mlp import MLP
from src.lab.lab_1.src.training.trainer import Trainer

LAB_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA = LAB_ROOT / ".data" / "processed" / "fashionmnist_processed.pt"
OUTPUTS_DIR = LAB_ROOT / "outputs"


def set_seed(seed: int) -> None:
    """Seed RNGs for reproducible model init and data loading."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> tuple[str, dict[str, Any], TrainingConfig]:
    """Load a Lab 1 YAML config and map it into TrainingConfig."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config_yaml = yaml.safe_load(handle)
    if not isinstance(config_yaml, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    exp = config_yaml["experiment"]
    model_cfg = config_yaml["model"]
    train_cfg = config_yaml["training"]
    eval_cfg = config_yaml["evaluation"]
    dataset_cfg = config_yaml.get("dataset", {})

    config = TrainingConfig(
        input_dim=int(model_cfg.get("input_dim", dataset_cfg.get("input_dim", 784))),
        hidden_dims=tuple(int(dim) for dim in model_cfg["hidden_dims"]),
        output_dim=int(model_cfg.get("num_classes", dataset_cfg.get("num_classes", 10))),
        activation=str(model_cfg.get("activation", "relu")),
        dropout=float(model_cfg.get("dropout", 0.0)),
        batch_size=int(train_cfg["batch_size"]),
        epochs=int(train_cfg["epochs"]),
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        optimizer_name=str(train_cfg.get("optimizer", "adam")),
        seed=int(exp.get("seed", 42)),
        device="cuda",
        checkpoint_metric=str(eval_cfg.get("monitor", "val_loss")),
        checkpoint_mode=str(eval_cfg.get("mode", "min")),
    )
    return exp["name"], config_yaml, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a Lab 1 MLP from a selected YAML config (train/val only)."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to a Lab 1 YAML config, e.g. src/lab/lab_1/configs/baseline.yaml",
    )
    args = parser.parse_args(argv)

    run_name, _, config = load_config(args.config)
    set_seed(config.seed)

    data = load_processed_dataset(PROCESSED_DATA)
    loaders = create_dataloaders(
        data,
        batch_size=config.batch_size,
        eval_batch_size=config.eval_batch_size,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    set_seed(config.seed)
    model = MLP(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        output_dim=config.output_dim,
        activation=config.activation,
        dropout=config.dropout,
    )

    run_dir = Path("baseline") if run_name == "baseline" else Path("experiments") / run_name
    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config,
        output_dir=OUTPUTS_DIR / run_dir,
    )
    history = trainer.fit()

    print(f"\nBest epoch: {history.best_epoch} | best_{config.checkpoint_metric}: {history.best_metric}")
    print(f"Output dir: {trainer.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
