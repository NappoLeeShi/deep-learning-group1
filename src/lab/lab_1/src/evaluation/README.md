# Evaluation (`src/lab/lab_1/src/evaluation/`)

- **Motivation/Background**: Model evaluation and inference notebooks need a single, CWD-independent, tested module for loading trained `MLP` checkpoints, running batched predictions/probabilities, and discovering saved experiment runs without duplicating `src/training/` or `src/data/`.
- **Purpose**: Document the `evaluation` package and its single `evaluator.py` module.
- **Overview Pipeline**: `discover_saved_runs()` → `load_trained_mlp()` → `predict_probabilities()` / `predict()` → downstream `sklearn.metrics` & `pandas` analysis in notebooks.
- **Detailed Plan**: §1 Purpose; §2 Folder Structure; §3 Public API; §4 Usage; §5 Testing.
- **References**: [`../README.MD`](../README.MD), [`evaluator.py`](evaluator.py), [`../training/checkpoint.py`](../training/checkpoint.py), [`../../../../docs/DECISION_LOGS.md`](../../../../docs/DECISION_LOGS.md), [`../../../../.agents/rules/MD_CONVENTION.md`](../../../../.agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-24T21:52:00+07:00
- **Last Updated**: 2026-12-24T21:52:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Purpose](#1-purpose)
- [2. Folder Structure](#2-folder-structure)
- [3. Public API](#3-public-api)
- [4. Usage](#4-usage)
- [5. Testing](#5-testing)

---

## 1. Purpose

The `evaluation` package provides clean, CWD-independent model-loading, batched-inference, and run-discovery primitives used by evaluation and report notebooks.

---

## 2. Folder Structure

```text
evaluation/
├── __init__.py
├── evaluator.py
└── README.md
```

| File | Description |
|---|---|
| [`__init__.py`](__init__.py) | Exports the public `evaluation` API. |
| [`evaluator.py`](evaluator.py) | Implements `resolve_device()`, `load_trained_mlp()`, `predict_probabilities()`, `predict()`, and `discover_saved_runs()`. |
| [`README.md`](README.md) | Documents the `evaluation` package. |

---

## 3. Public API

| Function | Description |
|---|---|
| `resolve_device(device="auto")` | Resolves `"auto"`, `"cuda"` (with CPU fallback), `"cpu"`, or `torch.device`. |
| `load_trained_mlp(checkpoint_path, device="auto")` | Instantiates `MLP` dynamically from checkpoint metadata, restores weights, sets `eval()`, and returns `(model, checkpoint)`. |
| `predict_probabilities(model, inputs, device="auto", batch_size=256)` | Computes batched softmax probabilities `[N, C]` on CPU under `torch.no_grad()`. |
| `predict(model, inputs, device="auto", batch_size=256)` | Returns predicted class indices `[N]` (`torch.int64`) on CPU. |
| `discover_saved_runs(outputs_dir)` | Dynamically discovers `baseline` and `experiments/*` runs with valid `checkpoints/best.pt` and `results/.../training_history.json`. |

---

## 4. Usage

```python
from src.lab.lab_1.src.evaluation import (
    discover_saved_runs,
    load_trained_mlp,
    predict,
    predict_probabilities,
    resolve_device,
)

device = resolve_device()
model, ckpt = load_trained_mlp("src/lab/lab_1/outputs/experiments/exp002/checkpoints/best.pt", device)
probs = predict_probabilities(model, x_test, device)
preds = predict(model, x_test, device)
```

---

## 5. Testing

```bash
python -m pytest src/lab/lab_1/tests/test_evaluation.py -v
```
