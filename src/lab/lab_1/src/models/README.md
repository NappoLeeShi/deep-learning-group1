# Models (`src/lab/lab_1/src/models/`)

- **Motivation/Background**: Lab 1 requires a class-based Multi-Layer Perceptron (MLP) implemented from scratch in PyTorch without high-level prebuilt classifier wrappers.
- **Purpose**: Document the `models` package, the default `MLP` architecture, its raw-logit contract, and usage/testing instructions.
- **Overview Pipeline**: Flattened `784`-D input tensor → configurable `Linear` + activation hidden layers → `10`-class raw logit output for `nn.CrossEntropyLoss`.
- **Detailed Plan**: §1 Purpose; §2 Folder Structure; §3 MLP Architecture; §4 Usage; §5 Testing; §6 Notes.
- **References**: [`../README.MD`](../README.MD), [`mlp.py`](mlp.py), [`../../../../docs/DECISION_LOGS.md`](../../../../docs/DECISION_LOGS.md), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T04:02:28+07:00
- **Last Updated**: 2026-12-24T22:35:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Purpose](#1-purpose)
- [2. Folder Structure](#2-folder-structure)
- [3. MLP Architecture](#3-mlp-architecture)
- [4. Usage](#4-usage)
- [5. Testing](#5-testing)
- [6. Notes](#6-notes)

---

## 1. Purpose

The `models` package contains neural network model architectures implemented for Lab 1. It currently provides a Multi-Layer Perceptron (`MLP`) classifier for the FashionMNIST dataset.

---

## 2. Folder Structure

```text
models/
├── __init__.py
├── mlp.py
└── README.md
```

| File | Description |
|---|---|
| [`__init__.py`](__init__.py) | Exposes model classes (`MLP`) for convenient imports. |
| [`mlp.py`](mlp.py) | Implements the `MLP` neural network architecture. |
| [`README.md`](README.md) | Documents the models package and its usage. |

---

## 3. MLP Architecture

The `MLP` model classifies FashionMNIST images into 10 classes.

The default architecture is:

```text
Input (784)
    |
Linear (784 → 128)
    |
ReLU
    |
Linear (128 → 64)
    |
ReLU
    |
Linear (64 → 10)
    |
Output logits (10)
```

### Layer Description

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 784 features | Receives flattened 28×28 images. |
| Hidden Layer 1 | 128 neurons + ReLU | Learns the first level of features. |
| Hidden Layer 2 | 64 neurons + ReLU | Learns higher-level representations. |
| Output Layer | 10 neurons | Produces class scores (logits). |

The model returns raw logits without applying Softmax. This is compatible with `nn.CrossEntropyLoss`, which performs the required normalization internally.

---

## 4. Usage

Import the `MLP` model:

```python
from src.lab.lab_1.src.models import MLP

model = MLP()
```

Create a sample input and perform a forward pass:

```python
import torch

x = torch.randn(32, 784)
logits = model(x)

print(logits.shape)
```

Expected output:

```text
torch.Size([32, 10])
```

The input tensor has a batch size of 32, with 784 features per image. The output contains 10 class scores for each image.

---

## 5. Testing

Run the model unit tests from the repository root:

```bash
python -m pytest src/lab/lab_1/tests/test_model.py -v
```

These tests verify the model architecture, forward-pass output shape, autograd backward pass, and validation checks.

---

## 6. Notes

- The input dimension is `784`, corresponding to a flattened 28×28 FashionMNIST image.
- The output dimension is `10`, corresponding to the 10 FashionMNIST classes.
- The model class provides `__init__` (supporting configurable `hidden_dims`, `activation` in `{"relu", "tanh"}`, and optional hidden-layer `dropout` in `[0.0, 1.0)`) and `forward` methods (see [`DECISION_LOGS.md`](../../../../docs/DECISION_LOGS.md) `D-002`).
- Prediction and training logic are handled outside the model class.
