# Lab 1 Source Package (`src/lab/lab_1/src/`)

- **Motivation/Background**: The Lab 1 codebase separates configuration, data loading/splitting, model definition, training/checkpointing, and logging/visualization into focused subpackages so notebooks and experiments stay clean and testable.
- **Purpose**: Document the architecture, subpackages, and end-to-end usage of the `src/lab/lab_1/src/` Python package.
- **Overview Pipeline**: `TrainingConfig` → `dataset.py` & `eda.py` & `preparation.py` & `dataloaders.py` → `MLP` → `Trainer` (with `setup_logger` and `checkpoint.py`) → `plots.py` & `visualization.py`.
- **Detailed Plan**: §1 Package Architecture; §2 Subpackage Inventory; §3 End-to-End Usage Example; §4 Testing & Conventions.
- **References**: [`../README.MD`](../README.MD), [`configs/README.md`](configs/README.md), [`data/README.md`](data/README.md), [`evaluation/README.md`](evaluation/README.md), [`models/README.md`](models/README.md), [`training/README.md`](training/README.md), [`utils/README.md`](utils/README.md), [`docs/DECISION_LOGS.md`](../../../../docs/DECISION_LOGS.md).
- **Created**: 2026-12-21T14:35:00+07:00
- **Last Updated**: 2026-12-24T21:58:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Package Architecture](#1-package-architecture)
- [2. Subpackage Inventory](#2-subpackage-inventory)
- [3. End-to-End Usage Example](#3-end-to-end-usage-example)
- [4. Testing & Conventions](#4-testing--conventions)

---

## 1. Package Architecture

Per [`DECISION_LOGS.md`](../../../../docs/DECISION_LOGS.md) (`D-002`, `D-003`), Lab 1 source code is modularized by responsibility:

```text
src/
├── __init__.py
├── README.MD                  # This file
├── configs/                   # Frozen TrainingConfig dataclass
├── data/                      # FashionMNIST preprocessing, 48k/12k split & DataLoaders
├── evaluation/                # CWD-independent checkpoint loading, inference & run discovery (D-006)
├── models/                    # From-scratch PyTorch MLP (raw logit outputs)
├── training/                  # Trainer, metrics history, checkpointing & training plots
└── utils/                     # Timestamped file logger (setup_logger) & EDA visualization
```

---

## 2. Subpackage Inventory

| Subpackage | Key Modules & Symbols | Responsibility | Documentation |
|---|---|---|---|
| `configs/` | [`training_config.py`](configs/training_config.py) (`TrainingConfig`) | Centralizes model dimensions, optimizer, learning rate, seed, device (`cuda` with CPU fallback), and logging/checkpoint intervals. | [`configs/README.md`](configs/README.md) |
| `data/` | [`dataset.py`](data/dataset.py), [`eda.py`](data/eda.py), [`preparation.py`](data/preparation.py), [`dataloaders.py`](data/dataloaders.py) | Stage-separated data pipeline: raw loading (`dataset.py`), training-only EDA (`eda.py`), 48k/12k split & `.pt` persistence (`preparation.py`), and PyTorch `DataLoader`s (`dataloaders.py`). | [`data/README.md`](data/README.md) |
| `models/` | [`mlp.py`](models/mlp.py) (`MLP`) | Configurable PyTorch `nn.Module` MLP (`input_dim=784`, `hidden_dims=(128, 64)`, `output_dim=10`, `relu`/`tanh`) returning raw logits. | [`models/README.md`](models/README.md) |
| `training/` | [`trainer.py`](training/trainer.py) (`Trainer`, `train_one_epoch`, `evaluate`), [`metrics.py`](training/metrics.py), [`checkpoint.py`](training/checkpoint.py), [`plots.py`](training/plots.py) | Executes epoch-based training/validation loops, tracks `TrainingHistory`, saves `last.pt` and `best.pt` checkpoints, and logs run events via `setup_logger`. | [`training/README.md`](training/README.md) |
| `utils/` | [`logging.py`](utils/logging.py) (`setup_logger`), [`visualization.py`](utils/visualization.py) | Provides timestamped `DD-MM-YYYY-HH-MM-SS-run.log` file logging and reusable EDA plotting helpers. | [`utils/README.md`](utils/README.md) |
| `evaluation/` | [`evaluator.py`](evaluation/evaluator.py) (`resolve_device`, `load_trained_mlp`, `predict_probabilities`, `predict`, `discover_saved_runs`) | CWD-independent checkpoint restoration, batched inference, and dynamic run discovery (`D-006`). | [`evaluation/README.md`](evaluation/README.md) |

---

## 3. End-to-End Usage Example

```python
import torch
from src.lab.lab_1.src.configs import TrainingConfig
from src.lab.lab_1.src.data.dataloaders import create_dataloaders
from src.lab.lab_1.src.models import MLP
from src.lab.lab_1.src.training import Trainer

config = TrainingConfig(epochs=10, batch_size=64, learning_rate=1e-3)

# Example tensors matching flattened FashionMNIST dimensions
x_train = torch.rand(128, 784)
y_train = torch.randint(0, 10, (128,))
x_val = torch.rand(32, 784)
y_val = torch.randint(0, 10, (32,))

train_loader, val_loader = create_dataloaders(
    x_train, y_train, x_val, y_val,
    batch_size=config.batch_size,
    shuffle_train=config.shuffle_train,
    num_workers=config.num_workers,
)

model = MLP(
    input_dim=config.input_dim,
    hidden_dims=config.hidden_dims,
    output_dim=config.output_dim,
    activation=config.activation,
)

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    output_dir="src/lab/lab_1/outputs",
)
history = trainer.fit()
```

Run logs are written to `<output_dir>/logs/<DD-MM-YYYY-HH-MM-SS>-run.log`, and model checkpoints are saved to `<output_dir>/checkpoints/last.pt` and `<output_dir>/checkpoints/best.pt`.

---

## 4. Testing & Conventions

- Run unit tests from the repository root with `python -m pytest src/lab/lab_1/tests/test_model.py src/lab/lab_1/tests/test_training.py -v`.
- Follow [`NAMING_CONVENTION.MD`](../../../../.agents/rules/NAMING_CONVENTION.MD) (`snake_case` modules, `PascalCase` classes) and [`MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md) for documentation updates.
