# Training (`src/lab/lab_1/src/training/`)

- **Motivation/Background**: Separating the training loop, metrics tracking, checkpointing, and curve plotting from the model definition keeps experiments modular, testable, and reusable across runs.
- **Purpose**: Document the `training` package components (`Trainer`, `EpochMetrics`, `TrainingHistory`, checkpointing, and plotting) and how they integrate with `TrainingConfig` and `setup_logger`.
- **Overview Pipeline**: `Trainer.fit()` → `train_one_epoch()` & `evaluate()` → `TrainingHistory` → `setup_logger()` (`*-run.log`) & `save_checkpoint()` (`last.pt`, `best.pt`).
- **Detailed Plan**: §1 Purpose; §2 Folder Structure; §3 Main Components; §4 Usage; §5 Device Selection; §6 Testing; §7 Notes.
- **References**: [`../README.MD`](../README.MD), [`trainer.py`](trainer.py), [`metrics.py`](metrics.py), [`checkpoint.py`](checkpoint.py), [`plots.py`](plots.py), [`../utils/logging.py`](../utils/logging.py), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T04:02:28+07:00
- **Last Updated**: 2026-12-21T14:42:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Purpose](#1-purpose)
- [2. Folder Structure](#2-folder-structure)
- [3. Main Components](#3-main-components)
- [4. Usage](#4-usage)
- [5. Device Selection](#5-device-selection)
- [6. Testing](#6-testing)
- [7. Notes](#7-notes)

---

## 1. Purpose

The `training` package contains the components responsible for training and evaluating the MLP model on the FashionMNIST dataset.

It separates the training process from the model architecture and provides utilities for running experiments, tracking epoch metrics, plotting training curves, and saving checkpoints.

---

## 2. Folder Structure

```text
training/
├── __init__.py
├── checkpoint.py
├── metrics.py
├── plots.py
├── trainer.py
└── README.md
```

| File | Description |
|---|---|
| [`__init__.py`](__init__.py) | Exposes the main training components. |
| [`checkpoint.py`](checkpoint.py) | Saves and loads model and optimizer checkpoints. |
| [`metrics.py`](metrics.py) | Defines `EpochMetrics` and `TrainingHistory` containers. |
| [`plots.py`](plots.py) | Provides `plot_training_history()` for loss and accuracy curves. |
| [`trainer.py`](trainer.py) | Implements `train_one_epoch()`, `evaluate()`, and `Trainer`. |
| [`README.md`](README.md) | Documents the training package and its usage. |

---

## 3. Main Components

### `Trainer`

[`trainer.py`](trainer.py) provides the `Trainer` class, `train_one_epoch()`, and `evaluate()`, which handle:

- Training the model over multiple epochs with PyTorch autograd.
- Evaluating the model on validation data without updating weights.
- Calculating Cross-Entropy loss and accuracy.
- Moving the model and data to the selected device.
- Logging initialization, epoch metrics, and completion via [`setup_logger()`](../utils/logging.py) to `<output_dir>/logs/<DD-MM-YYYY-HH-MM-SS>-run.log`.
- Saving `last.pt` and `best.pt` checkpoints.

### `checkpoint.py`

[`checkpoint.py`](checkpoint.py) provides `save_checkpoint()` and `load_checkpoint()` to:

- Save model weights, optimizer state, training configuration, and history.
- Restore model weights and optimizer state from a checkpoint.
- Support resuming or evaluating a trained model.

### `metrics.py` & `plots.py`

- [`metrics.py`](metrics.py) defines `EpochMetrics` and `TrainingHistory` to store per-epoch metrics and track `best_metric` / `best_epoch`.
- [`plots.py`](plots.py) provides `plot_training_history()` to visualize train/validation loss and accuracy curves.

---

## 4. Usage

Import the training components:

```python
from src.lab.lab_1.src.training import Trainer
from src.lab.lab_1.src.configs.training_config import TrainingConfig
```

Create a training configuration and trainer:

```python
config = TrainingConfig()

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    output_dir="outputs",
)

history = trainer.fit()
```

The model, data loaders, and configuration must be initialized before creating the trainer.

---

## 5. Device Selection

The training configuration uses `cuda` by default.

If CUDA is unavailable, `Trainer` automatically falls back to `cpu`.

Supported device settings:

- `cuda`: Use CUDA when available; otherwise fall back to CPU.
- `cpu`: Force CPU execution.
- `auto`: Automatically select CUDA or CPU.

---

## 6. Testing

Run the training unit tests from the repository root:

```bash
python -m pytest src/lab/lab_1/tests/test_training.py -v
```

The tests cover training, evaluation, parameter updates, `*-run.log` output, checkpoint saving/loading, and error handling.

---

## 7. Notes

- Training configuration is maintained separately in [`../configs/training_config.py`](../configs/training_config.py).
- DataLoader utilities are maintained in [`../data/dataloaders.py`](../data/dataloaders.py).
- Model architecture is maintained in [`../models/mlp.py`](../models/mlp.py).
- Application file logging is maintained in [`../utils/logging.py`](../utils/logging.py).
