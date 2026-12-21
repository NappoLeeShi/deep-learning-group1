# Data (`src/lab/lab_1/src/data/`)

- **Motivation/Background**: Separating raw dataset loading, training-only EDA helpers, train/validation preparation, and PyTorch `DataLoader` construction enforces a clean `EDA → Data Preparation → Training` flow and prevents test-set leakage.
- **Purpose**: Document the `data` package modules, pipeline stages, and usage for FashionMNIST in Lab 1.
- **Overview Pipeline**: `dataset.py` (raw load) → `eda.py` (training-only EDA) → `preparation.py` (normalize, flatten, 48k/12k split, validate, persist `.pt`) → `dataloaders.py` (`DataLoader`s for `Trainer`).
- **Detailed Plan**: §1 Pipeline Flow; §2 Folder Structure; §3 Stage Responsibilities; §4 Usage; §5 Testing.
- **References**: [`../README.MD`](../README.MD), [`../../notebooks/01_fashionmnist_eda.ipynb`](../../notebooks/01_fashionmnist_eda.ipynb), [`../training/README.md`](../training/README.md), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T15:02:00+07:00
- **Last Updated**: 2026-12-21T15:13:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Pipeline Flow](#1-pipeline-flow)
- [2. Folder Structure](#2-folder-structure)
- [3. Stage Responsibilities](#3-stage-responsibilities)
- [4. Usage](#4-usage)
- [5. Testing](#5-testing)

---

## 1. Pipeline Flow

```text
1. dataset.py      → Load official 60k train / 10k test FashionMNIST + canonical metadata
2. eda.py          → Training-only duplicate checks, pixel statistics, stratified 5k subset
3. preparation.py  → Normalize [0, 1], flatten 784-D, stratified 48k/12k split, validate & save .pt
4. dataloaders.py  → Build train/val (and reserved test) PyTorch DataLoaders
```

---

## 2. Folder Structure

```text
data/
├── __init__.py        # Unified public exports across all data stages
├── README.md          # This file
├── dataset.py         # Constants, path resolution, load_fashion_mnist_datasets()
├── eda.py             # Training-only EDA helpers
├── preparation.py     # Preprocessing, 48k/12k split, validation, .pt persistence
└── dataloaders.py     # create_tensor_dataloader(), create_dataloaders()
```

---

## 3. Stage Responsibilities

| Module | Key Functions / Symbols | Stage |
|---|---|---|
| [`dataset.py`](dataset.py) | `get_class_mapping()`, `resolve_data_directory()`, `load_fashion_mnist_datasets()` | Raw dataset loading & constants |
| [`eda.py`](eda.py) | `count_duplicate_images()`, `compute_pixel_intensity_statistics()`, `sample_stratified_training_subset()` | Training-only EDA |
| [`preparation.py`](preparation.py) | `normalize_images()`, `flatten_images()`, `split_train_validation()`, `prepare_fashion_mnist_data()`, `validate_prepared_tensors()`, `save_processed_dataset()`, `load_processed_dataset()` | Training data preparation & persistence |
| [`dataloaders.py`](dataloaders.py) | `create_tensor_dataloader()`, `create_dataloaders()` | PyTorch `DataLoader` creation |

---

## 4. Usage

```python
from src.lab.lab_1.src.data.dataset import load_fashion_mnist_datasets
from src.lab.lab_1.src.data.eda import count_duplicate_images
from src.lab.lab_1.src.data.preparation import prepare_fashion_mnist_data
from src.lab.lab_1.src.data.dataloaders import create_dataloaders

# 1. Load raw datasets & run training-only EDA
train_ds, test_ds, _ = load_fashion_mnist_datasets()
dup_summary = count_duplicate_images(train_ds.data)

# 2. Prepare 48k/12k split & build DataLoaders
prepared = prepare_fashion_mnist_data()
loaders = create_dataloaders(prepared, batch_size=64)
```

---

## 5. Testing

Run the data module and pipeline tests from the repository root (requires the full [`requirements.txt`](../../../../requirements.txt) environment):

```bash
python -m pytest src/lab/lab_1/tests/test_data_module.py src/lab/lab_1/tests/test_data_pipeline.py -v
```
