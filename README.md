# Deep Learning — Group 01

A structured repository for Group 01's Deep Learning coursework, bringing together hands-on practice labs, experiments, notebooks, automated tests, and documentation in one reproducible codebase.

## What's Inside

| Section | Path | Description | Status |
| :--- | :--- | :--- | :--- |
| **Lab 01** | [`src/lab/lab_1/`](src/lab/lab_1/README.MD) | Multi-Layer Perceptron (MLP) built from scratch in PyTorch for FashionMNIST classification | Completed |
| **Lab 02** | [`src/lab/lab_2/`](src/lab/lab_2/README.md) | Transfer learning (`ResNet18`, `VGG16`, `DenseNet121`) on the Intel Image Classification dataset | Completed |
| **Lab 03** | [`src/lab/lab_3/`](src/lab/lab_3/) | Upcoming practice lab | Planned |
| **Coursework** | [`src/course-work/`](src/course-work/README.md) | Main Deep Learning course project | Planned |
| **Presentation** | [`src/presentation/`](src/presentation/README.md) | Course presentation materials and demos | Planned |

## Highlighted Results

All models are selected using validation metrics only; official test sets are evaluated once at the end.

- **Lab 01 — FashionMNIST (10 classes, 10,000 test images)**
  - Best model: `exp002` — MLP (`784 → 128 → 64 → 10`, `tanh`, Adam `lr=1e-3`, 20 epochs)
  - Test Accuracy: **88.42%** | Macro-F1: **88.38%** ([`exp002_test_metrics.json`](src/lab/lab_1/outputs/results/final/exp002_test_metrics.json))
- **Lab 02 — Intel Image Classification (6 classes, 3,000 test images)**
  - Best model: `exp_005` — `DenseNet121` backbone fine-tuning (AdamW `lr=5e-5`, 10 epochs)
  - Test Accuracy: **94.47%** | Macro-F1: **94.57%** ([`exp_005_test_metrics.json`](src/lab/lab_2/outputs/final_evaluation/exp_005_test_metrics.json))

## Folder Structure

```text
deep-learning-group-1/
├── docs/                  # Course roadmap, lab plans, decision logs, exported reports
├── src/                   # All source code, notebooks, configs, scripts, and lab tests
│   ├── lab/               # Practice labs (lab_1, lab_2, lab_3)
│   ├── course-work/       # Main Deep Learning project
│   ├── presentation/      # Presentation materials
│   └── tests/             # Shared source-level tests
├── tests/                 # Top-level repository tests
├── .agents/               # AI coding agent rules and document templates
├── AGENTS.md              # Root instructions for AI agents
├── requirements.txt       # Python 3.11 dependencies
└── README.md              # Repository overview (this file)
```

## Quick Start

Requires **Python 3.11**. Run all commands from the **repository root** so package imports (`src.lab...`) resolve cleanly.

```bash
# 1. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Run Tests

```bash
# Lab 01 tests
python -m pytest src/lab/lab_1/tests/ -v

# Lab 02 tests (run sequentially to keep memory usage low)
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider src/lab/lab_2/tests/ -v
```

### Launch Notebooks & TensorBoard

```bash
# Open Jupyter Lab
jupyter lab

# View Lab 02 training curves in TensorBoard
tensorboard --logdir src/lab/lab_2/outputs/logs --port 6006
```

## Documentation

- Source directory guide: [`src/README.md`](src/README.md)
- Practice labs guide: [`src/lab/README.md`](src/lab/README.md)
- Course roadmap & progress: [`docs/PROJECT-ROADMAP.md`](docs/PROJECT-ROADMAP.md)
- Decision logs: [`docs/DECISION_LOGS.md`](docs/DECISION_LOGS.md)
- Agent rules & templates: [`.agents/README.md`](.agents/README.md)
