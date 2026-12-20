# Configs

## 1. Purpose

The `configs` package contains configuration settings for the Lab 1 training process.

It centralizes model training parameters in one place, making experiments easier to configure, reproduce, and maintain.

## 2. Folder Structure

```text
configs/
├── __init__.py
├── training_config.py
└── README.MD
```

| File | Description |
|---|---|
| `__init__.py` | Exposes the `TrainingConfig` class. |
| `training_config.py` | Defines the training configuration and default parameter values. |
| `README.MD` | Documents the configuration package and its usage. |

## 3. Main Component

### TrainingConfig

`training_config.py` defines the `TrainingConfig` dataclass.

It manages the following settings:

| Parameter Group | Examples |
|---|---|
| Model dimensions | `input_dim`, `hidden_dims`, `output_dim` |
| Activation | `activation` |
| Training settings | `batch_size`, `epochs`, `learning_rate`, `weight_decay` |
| Optimizer | `optimizer_name` |
| Reproducibility | `seed` |
| Device | `device` |
| Data loading | `num_workers`, `shuffle_train` |
| Logging and checkpoint | `log_every_n_epochs`, `checkpoint_metric`, `checkpoint_mode` |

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

## 5. Device Configuration

The default device is `cuda`.

If CUDA is unavailable, the `Trainer` automatically falls back to CPU.

Supported values:

- `cuda`: Request CUDA execution.
- `cpu`: Force CPU execution.
- `auto`: Automatically select CUDA when available, otherwise CPU.

## 6. Testing

Run the training unit tests from the repository root:

```bash
.venv/bin/python -m pytest src/lab/lab_1/tests/test_training.py -v
```

## 7. Notes

- Configuration is separated from the training implementation.
- Default values are defined in `training_config.py`.
- The `Trainer` uses this configuration to control training and device selection.
- Update this package when adding new training parameters.