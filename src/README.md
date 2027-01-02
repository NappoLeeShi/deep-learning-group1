# Source Code (`src/`)

This directory contains all implementation code for the Deep Learning course—including practical labs, the main coursework project, presentation demos, and shared tests.

## What's Inside

| Directory | Purpose | Status | Guide |
| :--- | :--- | :--- | :--- |
| [`lab/`](lab/) | Hands-on Deep Learning labs (`lab_1`, `lab_2`, `lab_3`), each structured as a self-contained project | Active (`lab_1`, `lab_2` done) | [`lab/README.md`](lab/README.md) |
| [`course-work/`](course-work/) | Main end-to-end Deep Learning project and AI usage disclosure | Planned | [`course-work/README.md`](course-work/README.md) |
| [`presentation/`](presentation/) | Slides, demo scripts, and supporting figures for the course presentation | Planned | [`presentation/README.md`](presentation/README.md) |
| `tests/` | Shared tests across `src/` modules (alongside root [`tests/`](../tests/)) | Scaffolded | — |

## Folder Structure

```text
src/
├── lab/
│   ├── lab_1/             # FashionMNIST MLP from scratch (PyTorch)
│   ├── lab_2/             # Transfer learning on Intel Image Classification
│   ├── lab_3/             # Upcoming lab
│   └── README.md
├── course-work/
│   ├── AI_USAGE.md
│   └── README.md
├── presentation/
│   ├── AI_USAGE.md
│   └── README.md
├── tests/
└── README.md              # This file
```

## How Code Is Organized

Each lab or project under `src/` separates reusable Python modules from exploratory notebooks:

- **`src/`** — Modular Python code (`configs/`, `data/`, `models/`, `training/`, `evaluation/`, `utils/`).
- **`configs/`** — YAML experiment configurations for reproducible runs.
- **`scripts/`** — CLI entry points for training or model inspection.
- **`notebooks/`** — Thin Jupyter notebooks for EDA, experiments, and final reports that import from `src/`.
- **`tests/`** — Unit and pipeline tests (`pytest`).
- **`outputs/` & `logs/`** — Generated checkpoints, figures, metrics, and logs (git-ignored where large/ephemeral).

## Imports & Running Tests

All Python modules use absolute imports rooted at the **repository root** (for example, `from src.lab.lab_1.src.models import MLP`). Always run scripts and `pytest` from the repository root:

```bash
# Run Lab 01 tests
python -m pytest src/lab/lab_1/tests/ -v

# Run Lab 02 tests
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider src/lab/lab_2/tests/ -v
```
