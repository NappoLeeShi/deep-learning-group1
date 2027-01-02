# Utils (`src/lab/lab_1/src/utils/`)

- **Motivation/Background**: Shared logging and visualization utilities prevent code duplication across the EDA notebook, training pipeline, and tests in Lab 1.
- **Purpose**: Document the `utils` package, covering timestamped application file logging (`setup_logger`) and reusable EDA plotting helpers (`visualization.py`).
- **Overview Pipeline**: `setup_logger()` → `<log_dir>/<DD-MM-YYYY-HH-MM-SS>-run.log`; `visualization.py` → matplotlib/seaborn figures for training-only EDA.
- **Detailed Plan**: §1 Purpose; §2 Folder Structure; §3 Main Components; §4 Usage; §5 Testing; §6 Notes.
- **References**: [`../README.MD`](../README.MD), [`logging.py`](logging.py), [`visualization.py`](visualization.py), [`../training/README.md`](../training/README.md), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T04:02:28+07:00
- **Last Updated**: 2026-12-21T14:42:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Purpose](#1-purpose)
- [2. Folder Structure](#2-folder-structure)
- [3. Main Components](#3-main-components)
- [4. Usage](#4-usage)
- [5. Testing](#5-testing)
- [6. Notes](#6-notes)

---

## 1. Purpose

The `utils` package contains reusable utility functions that support Lab 1, including timestamped application logging and EDA visualization helpers.

---

## 2. Folder Structure

```text
utils/
├── __init__.py
├── logging.py
├── visualization.py
└── README.md
```

| File | Description |
|---|---|
| [`__init__.py`](__init__.py) | Exposes `setup_logger` and marks `utils` as a Python package. |
| [`logging.py`](logging.py) | Provides `setup_logger()` for creating and configuring timestamped `.log` file loggers. |
| [`visualization.py`](visualization.py) | Provides EDA plotting and image-statistics helpers for FashionMNIST. |
| [`README.md`](README.md) | Documents the utilities package and its usage. |

---

## 3. Main Components

### `setup_logger` ([`logging.py`](logging.py))

`setup_logger()` configures a Python `logging.Logger` that writes formatted messages (`%(asctime)s | %(levelname)s | %(name)s | %(message)s`) to a timestamped file:

```text
DD-MM-YYYY-HH-MM-SS-run.log
```

Its responsibilities include:

- Creating the target log directory if it does not exist.
- Attaching a UTF-8 `FileHandler` without propagating to the root logger.
- Avoiding duplicate handlers when called repeatedly with the same logger `name`.

### Visualization Helpers ([`visualization.py`](visualization.py))

Provides reusable functions used by [`01_fashionmnist_eda.ipynb`](../../notebooks/01_fashionmnist_eda.ipynb), including:

- `plot_class_distribution()`, `plot_sample_images()`, `plot_pixel_intensity_distribution()`
- `compute_image_statistics()`, `plot_brightness_distribution()`, `plot_contrast_distribution()`, `plot_sparsity_distribution()`
- `summarize_classwise_statistics()`, `plot_classwise_statistics()`
- `plot_pca_projection()`, `plot_tsne_projection()`

---

## 4. Usage

Import and initialize the logger:

```python
from src.lab.lab_1.src.utils.logging import setup_logger

logger = setup_logger(
    name="lab1",
    log_dir="logs",
)

logger.info("Training started")
```

---

## 5. Testing

Run a quick logger smoke check from the repository root:

```bash
python -c "from src.lab.lab_1.src.utils.logging import setup_logger; logger = setup_logger(); logger.info('Logger test successful')"
```

Run the visualization unit tests (requires the full `requirements.txt` environment):

```bash
python -m pytest src/lab/lab_1/tests/test_visualization.py -v
```

---

## 6. Notes

- `logging.py` uses Python's built-in `logging` module with UTF-8 encoding and `logger.propagate = False`.
- [`Trainer`](../training/trainer.py) uses `setup_logger()` with a per-instance logger name so each `output_dir` writes to its own `*-run.log` file.
