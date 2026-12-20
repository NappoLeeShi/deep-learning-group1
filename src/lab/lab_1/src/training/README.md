# Training

## 1. Purpose

The `training` package contains the components responsible for training and evaluating the MLP model on the FashionMNIST dataset.

It separates the training process from the model architecture and provides utilities for running experiments, evaluating performance, and saving checkpoints.

## 2. Folder Structure

```text
training/
├── __init__.py
├── trainer.py
├── checkpoint.py
├── logging.py
└── README.MD
```

| File | Description |
|---|---|
| `__init__.py` | Exposes the main training components. |
| `trainer.py` | Implements the training and evaluation workflow. |
| `checkpoint.py` | Saves and loads model checkpoints. |
| `logging.py` | Records training metrics and history. |
| `README.MD` | Documents the training package and its usage. |

## 3. Main Components

### Trainer

`trainer.py` provides the `Trainer` class, which handles:

- Training the model over multiple epochs.
- Evaluating the model on validation data.
- Calculating loss and classification metrics.
- Moving the model and data to the selected device.
- Saving training outputs and checkpoints.

### Checkpoint

`checkpoint.py` provides functionality to:

- Save model weights and training configuration.
- Restore model weights from a checkpoint.
- Support resuming or evaluating a trained model.

### Logging

`logging.py` records training metrics and history, such as:

- Training loss.
- Validation loss.
- Accuracy and other evaluation metrics.
- Metrics across training epochs.

## 4. Usage

Import the training components:

```python
from src.lab.lab_1.src.training import Trainer
from src.lab.lab_1.src.configs.training_config import TrainingConfig
```

Create a training configuration:

```python
config = TrainingConfig()
```

Create a trainer using a model and data loaders:

```python
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    output_dir="outputs",
)
```

The model, data loaders, and configuration must be initialized before creating the trainer.

## 5. Device Selection

The training configuration uses CUDA by default.

If CUDA is unavailable, the trainer automatically falls back to CPU.

Supported device settings:

- `cuda`: Use CUDA when available; otherwise use CPU.
- `cpu`: Force CPU execution.
- `auto`: Automatically select CUDA or CPU.

## 6. Testing

Run the training unit tests from the repository root:

```bash
.venv/bin/python -m pytest src/lab/lab_1/tests/test_training.py -v
```

The tests cover training, evaluation, parameter updates, checkpoint saving/loading, and error handling.

## 7. Notes

- Training configuration is maintained separately in `src/configs/training_config.py`.
- DataLoader utilities are maintained in the `data` package.
- Model architecture is maintained in the `models` package.
- The training package focuses on the training and evaluation workflow.
