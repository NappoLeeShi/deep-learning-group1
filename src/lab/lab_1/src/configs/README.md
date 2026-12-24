# Configs (`src/lab/lab_1/src/configs/`)

- **Motivation/Background**: Centralizing training hyperparameters and runtime settings in a single configuration dataclass prevents scattered magic constants and makes Lab 1 experiments reproducible and easy to compare.
- **Purpose**: Document the `configs` package and the `TrainingConfig` dataclass used by the Lab 1 MLP training pipeline.
- **Overview Pipeline**: Define or override `TrainingConfig` → pass to `create_dataloaders()`, `MLP`, and `Trainer`.
- **Detailed Plan**: §1 Purpose; §2 Folder Structure; §3 Main Component (`TrainingConfig`); §4 Usage; §5 Device Configuration; §6 Testing; §7 Notes.
- **References**: [`../README.MD`](../README.MD), [`training_config.py`](training_config.py), [`../training/README.md`](../training/README.md), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T04:02:28+07:00
- **Last Updated**: 2026-12-24T22:35:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Purpose](#1-purpose)
- [2. Folder Structure](#2-folder-structure)
- [3. Main Component](#3-main-component)
- [4. Usage](#4-usage)
- [5. Device Configuration](#5-device-configuration)
- [6. Testing](#6-testing)
- [7. Notes](#7-notes)

---

## 1. Purpose

The `configs` package contains configuration settings for the Lab 1 training process.

It centralizes model training parameters in one place, making experiments easier to configure, reproduce, and maintain.

---

## 2. Folder Structure

```text
configs/
├── __init__.py
├── training_config.py
└── README.md
```

| File | Description |
|---|---|
| [`__init__.py`](__init__.py) | Exposes the `TrainingConfig` class. |
| [`training_config.py`](training_config.py) | Defines the training configuration and default parameter values. |
| [`README.md`](README.md) | Documents the configuration package and its usage. |

---

## 3. Main Component

### `TrainingConfig`

[`training_config.py`](training_config.py) defines the `TrainingConfig` frozen dataclass.

It manages the following settings:

| Parameter Group | Examples |
|---|---|
| Model dimensions | `input_dim`, `hidden_dims`, `output_dim` |
| Activation & regularization | `activation`, `dropout` |
| Training settings | `batch_size`, `epochs`, `learning_rate`, `weight_decay` |
| Optimizer | `optimizer_name` |
| Reproducibility | `seed` |
| Device | `device` |
| Data loading | `num_workers`, `shuffle_train` |
| Logging and checkpoint | `log_every_n_epochs`, `checkpoint_metric`, `checkpoint_mode` |

---

## 4. Usage

Import and create the default configuration:

```python
from src.lab.lab_1.src.configs.training_config import TrainingConfig

config = TrainingConfig()

print(config)
```

Override selected parameters:

```python
config = TrainingConfig(
    batch_size=64,
    epochs=20,
    learning_rate=0.001,
    device="cuda",
)
```

---

## 5. Device Configuration

The default device is `cuda`.

If CUDA is unavailable, the [`Trainer`](../training/trainer.py) automatically falls back to CPU.

Supported values:

- `cuda`: Request CUDA execution (with CPU fallback in `Trainer`).
- `cpu`: Force CPU execution.
- `auto`: Automatically select CUDA when available, otherwise CPU.

---

## 6. Testing

Run the training unit tests from the repository root:

```bash
python -m pytest src/lab/lab_1/tests/test_training.py -v
```

---

## 7. Notes

- Configuration is separated from the training implementation.
- Default values are defined in [`training_config.py`](training_config.py).
- The `Trainer` uses this configuration to control training, logging intervals, checkpointing, and device selection.
- Update this package when adding new training parameters.
