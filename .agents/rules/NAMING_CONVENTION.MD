# NAMING_CONVENTION.MD — File, Module & Experiment Naming Rules

- **Motivation/Background**: Clear, consistent naming across labs, coursework, scripts, notebooks, and experiment artifacts prevents confusion and makes code easy to navigate for both humans and AI agents.
- **Purpose**: Define naming rules for files, Python modules, symbols, notebooks, and experiment identifiers (`run_id`, `experiment_id`).
- **Overview Pipeline**: Applied whenever creating or renaming files, modules, notebooks, or experiment outputs across `src/`, `docs/`, and `tests/`.
- **Detailed Plan**: §1 General Principles; §2 File & Notebook Naming; §3 Package & Module Structure; §4 Python Symbol Naming; §5 Experiment & Run Identifiers; §6 Self-Review Checklist.
- **References**: [`.agents/rules/MD_CONVENTION.md`](MD_CONVENTION.md), [`.agents/rules/LOGGING_CHECKPOINT_RULES.md`](LOGGING_CHECKPOINT_RULES.md).
- **Created**: 2026-12-01T15:10:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. General Principles](#1-general-principles)
- [2. File & Notebook Naming](#2-file--notebook-naming)
- [3. Package & Module Structure](#3-package--module-structure)
- [4. Python Symbol Naming](#4-python-symbol-naming)
- [5. Experiment & Run Identifiers](#5-experiment--run-identifiers)
- [6. Self-Review Checklist](#6-self-review-checklist)

---

## 1. General Principles

1. **Self-descriptive names**: Prefer `train_baseline.py` over `run1.py`.
2. **One concept, one name**: Avoid two different names for the same artifact or metric across scripts.
3. **No redundant parent prefixes**: Inside `src/lab/lab_1/src/`, use `model.py` rather than `lab_1_model.py`.
4. **Use digits for sequence**: Prefer `01_eda.ipynb` or `lab_1` over `one_eda.ipynb` or `lab_one`.

---

## 2. File & Notebook Naming

| Artifact Type | Convention | Example |
| :--- | :--- | :--- |
| Python module | `snake_case.py` | `model.py`, `utils.py`, `visualize.py`, `data_loader.py` |
| Constants / registry module | `SCREAMING_SNAKE_CASE.py` or `snake_case.py` | `constants.py`, `MODELS_REGISTRY.py` |
| Test file | `test_<subject>.py` | `test_model.py`, `test_utils.py` |
| Jupyter notebook | `NN_<topic>.ipynb` (`snake_case`) | `01_eda.ipynb`, `02_baseline_training.ipynb` |
| Config file | `snake_case` (`.yaml` / `.json`) | `train_config.yaml`, `meta.json` |
| Structured Markdown doc | `SCREAMING_SNAKE_CASE.md` | `DECISION_LOGS.md`, `LAB_1_REPORT.md` |

---

## 3. Package & Module Structure

Match the repository's Deep Learning course layout:

```text
src/
├── lab/
│   └── lab_<N>/
│       ├── data/          # Local/gitignored data or small sample fixtures
│       ├── logs/          # Run logs (gitignored)
│       ├── notebooks/     # Exploratory & presentation notebooks
│       ├── src/           # Reusable Python modules (model.py, utils.py, visualize.py, ...)
│       └── tests/         # Unit tests for lab_<N>
├── course-work/           # Main Deep Learning project
├── presentation/          # Slides, demo scripts, figures
└── tests/                 # Shared tests (alongside top-level tests/)
```

---

## 4. Python Symbol Naming

Follow PEP 8 consistently:

- **Functions, methods, variables**: `snake_case` (`compute_accuracy`, `train_loader`, `hidden_dim`)
- **Classes**: `PascalCase` (`SentimentClassifier`, `TextDataset`)
- **Constants**: `SCREAMING_SNAKE_CASE` (`DEFAULT_SEED`, `MAX_SEQ_LEN`)
- **Private helpers**: leading underscore (`_build_vocab`)

---

## 5. Experiment & Run Identifiers

- **`experiment_id`**: Short, descriptive `snake_case` label for a model/method family (e.g., `bilstm_glove`, `phobert_sentiment`).
- **`run_id`**: Timestamped unique identifier for a single execution:
  ```text
  YYYYMMDD_HHMMSS_<experiment_id>
  # Example: 20261219_231000_bilstm_glove
  ```
- **`checkpoint_id`**: `best_model`, `last_model`, or `epoch_<NNN>` inside `checkpoints/<run_id>/`.

---

## 6. Self-Review Checklist

- [ ] New Python files and notebooks use `snake_case`.
- [ ] Test files follow `test_<subject>.py`.
- [ ] Files are placed in the appropriate `src/lab/lab_<N>/`, `src/course-work/`, `docs/`, or `tests/` directory.
- [ ] Run and experiment IDs follow `<YYYYMMDD_HHMMSS>_<experiment_id>`.
