# Lab 1 — FashionMNIST MLP from Scratch

- **Motivation/Background**: Lab 1 implements an end-to-end Multi-Layer Perceptron (MLP) image classification pipeline on the FashionMNIST dataset from scratch using PyTorch, without high-level prebuilt classifier wrappers.
- **Purpose**: Provide the entry-point documentation for Lab 1 covering scope, directory layout, current implementation status, environment setup, and verification commands.
- **Overview Pipeline**: EDA (training set only) → Stratified 48k/12k Train/Val Split → From-Scratch PyTorch MLP & Training Infrastructure → Baseline & Hyperparameter Experiments → Error Analysis → Final Official Test Evaluation.
- **Detailed Plan**: §1 Problem & Scope; §2 Directory Structure; §3 Implementation Status; §4 Environment & Setup; §5 Running Notebooks & Tests; §6 References & Governance.
- **References**: [`src/README.MD`](src/README.MD), [`docs/LAB_1_PLAN.md`](../../../docs/LAB_1_PLAN.md), [`docs/PROJECT-ROADMAP.md`](../../../docs/PROJECT-ROADMAP.md), [`docs/DECISION_LOGS.md`](../../../docs/DECISION_LOGS.md), [`.agents/rules/MD_CONVENTION.md`](../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:35:00+07:00
- **Last Updated**: 2026-12-21T14:35:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Problem & Scope](#1-problem--scope)
- [2. Directory Structure](#2-directory-structure)
- [3. Implementation Status](#3-implementation-status)
- [4. Environment & Setup](#4-environment--setup)
- [5. Running Notebooks & Tests](#5-running-notebooks--tests)
- [6. References & Governance](#6-references--governance)

---

## 1. Problem & Scope

- **Task**: 10-class image classification on FashionMNIST (`28x28` grayscale images flattened to `784` features).
- **Data Split Rule**:
  - Official training set (`60,000` images) is split using a stratified 80/20 split (`random_state=42`) into **48,000 train** and **12,000 validation** samples.
  - Exploratory Data Analysis (EDA) is restricted to the training set only.
  - Official test set (`10,000` images) is reserved strictly for final one-time evaluation after model selection.
- **Model Constraint**: Class-based MLP built from scratch in PyTorch (`torch.nn.Module`, `nn.Linear`, autograd, and `Adam`/`SGD` optimizers), returning raw logits for `nn.CrossEntropyLoss` (see [`DECISION_LOGS.md`](../../../docs/DECISION_LOGS.md) `D-002`).

---

## 2. Directory Structure

```text
src/lab/lab_1/
├── README.MD                  # This file (Lab 1 overview)
├── configs/                   # Experiment configuration files
│   └── experiments/
│
├── .data/                      # Local dataset cache & splits (gitignored)
│   ├── processed/
│   └── raw/
│
├── logs/                      # Run logs (gitignored)
├── notebooks/
│   └── 01_fashionmnist_eda.ipynb  # Training-only EDA & split verification
├── outputs/                   # Generated artifacts (checkpoints, figures, logs, results)
│   ├── checkpoints/
│   ├── figures/
│   ├── logs/
│   └── results/
├── src/                       # Reusable Python package (see src/README.MD)
│   └── README.MD
└── tests/                     # Lab 1 unit & pipeline tests
    ├── test_data_module.py
    ├── test_data_pipeline.py
    ├── test_model.py
    ├── test_training.py
    └── test_visualization.py
```

---

## 3. Implementation Status

| Area | Status | Notes |
|---|---|---|
| **Data Foundation & EDA** | Implemented & Verified | [`01_fashionmnist_eda.ipynb`](notebooks/01_fashionmnist_eda.ipynb), [`src/data/`](src/data/README.md), [`src/utils/visualization.py`](src/utils/visualization.py). |
| **Model & Training Foundation** | Implemented | [`MLP`](src/models/mlp.py), [`TrainingConfig`](src/configs/training_config.py), [`dataloaders.py`](src/data/dataloaders.py), [`Trainer`](src/training/trainer.py), [`checkpoint.py`](src/training/checkpoint.py), [`setup_logger`](src/utils/logging.py). |
| **Baseline & Hyperparameter Experiments** | Pending | Planned in [`PROJECT-ROADMAP.md`](../../../docs/PROJECT-ROADMAP.md) S4–S5. |
| **Error Analysis & Final Test Eval** | Pending | Planned in [`PROJECT-ROADMAP.md`](../../../docs/PROJECT-ROADMAP.md) S6–S8. |

---

## 4. Environment & Setup

Install the Lab 1 Python dependencies (targeted for Python 3.11) from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

See [`requirements.txt`](../../../requirements.txt) for the full dependency list (`torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `pytest`, `ipykernel`, `jupyter`).

---

## 5. Running Notebooks & Tests

Run tests from the **repository root** using `python -m pytest` so `src.*` imports resolve cleanly:

```bash
# Run model and training unit tests
python -m pytest src/lab/lab_1/tests/test_model.py src/lab/lab_1/tests/test_training.py -v

# Run the full Lab 1 test suite (requires full requirements.txt environment)
python -m pytest src/lab/lab_1/tests/ -v
```

Open and run the EDA notebook:

- [`notebooks/01_fashionmnist_eda.ipynb`](notebooks/01_fashionmnist_eda.ipynb)

---

## 6. References & Governance

- Source package documentation: [`src/README.MD`](src/README.MD)
- Lab 1 plan: [`docs/LAB_1_PLAN.md`](../../../docs/LAB_1_PLAN.md)
- Course roadmap & checklist: [`docs/PROJECT-ROADMAP.md`](../../../docs/PROJECT-ROADMAP.md)
- Architectural decisions: [`docs/DECISION_LOGS.md`](../../../docs/DECISION_LOGS.md)
