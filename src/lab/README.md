# Deep Learning Practice Labs (`src/lab/`)

This directory contains all practical lab assignments for the Deep Learning course. Each lab is built as an independent, reproducible mini-project with modular PyTorch code, YAML experiment configs, Jupyter notebooks, and automated tests.

## Labs Overview & Results

| Lab | Dataset & Task | Approach | Best Model | Test Accuracy | Test Macro-F1 | Guide |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **Lab 01** | FashionMNIST (10 classes) | From-scratch PyTorch MLP | `exp002` (`[128, 64]`, `tanh`, Adam `1e-3`) | **88.42%** | **88.38%** | [`lab_1/README.MD`](lab_1/README.MD) |
| **Lab 02** | Intel Image Classification (6 classes) | CNN Transfer Learning (`ResNet18`, `VGG16`, `DenseNet121`) | `exp_005` (`DenseNet121` fine-tuning, AdamW `5e-5`) | **94.47%** | **94.57%** | [`lab_2/README.md`](lab_2/README.md) |
| **Lab 03** | TBD | TBD | — | — | — | Planned |

## Folder Structure

```text
src/lab/
├── lab_1/
│   ├── configs/           # baseline.yaml & experiments/exp001..exp005.yaml
│   ├── notebooks/         # EDA, baseline, experiments, final test & integrated report
│   ├── scripts/           # train.py
│   ├── src/               # configs/, data/, evaluation/, models/, training/, utils/
│   ├── tests/             # Unit & pipeline tests
│   └── README.MD
├── lab_2/
│   ├── configs/           # Feature extraction baselines & experiments/exp_001..exp_005.yaml
│   ├── notebooks/         # EDA, feature extraction, experiments & final test evaluation
│   ├── scripts/           # inspect_models.py, train.py
│   ├── src/               # configs/, data/, models/, training/, utils/
│   ├── tests/             # Unit & pipeline tests
│   └── README.md
├── lab_3/                 # Placeholder for upcoming lab
└── README.md              # This file
```

## Lab Summaries

### Lab 01 — FashionMNIST MLP from Scratch ([`lab_1/`](lab_1/README.MD))
- Implements a configurable Multi-Layer Perceptron directly in PyTorch without prebuilt classifier wrappers.
- Uses a stratified **48,000 train / 12,000 validation** split (`seed=42`) with the official **10,000** test images reserved strictly for final evaluation.
- Compares a baseline and 5 controlled experiments (`exp001`–`exp005`) across width, activation, batch size, learning rate, and dropout.
- Full walkthrough and final report: [`lab01_final_report.ipynb`](lab_1/notebooks/lab01_final_report.ipynb).

### Lab 02 — Transfer Learning on Intel Image Classification ([`lab_2/`](lab_2/README.md))
- Benchmarks ImageNet-pretrained `ResNet18`, `VGG16`, and `DenseNet121` using Feature Extraction (frozen backbone) and Fine-Tuning (selective upper-backbone unfreezing with frozen-layer BatchNorm policy).
- Uses a deduplicated split of **11,208 train / 2,803 validation / 3,000 test** images (`23` duplicates excluded).
- `DenseNet121` won the feature extraction stage (Val Macro-F1 `93.12%`) and improved further with backbone fine-tuning (`exp_005`: Val Macro-F1 `94.22%`, Test Macro-F1 `94.57%`).
- Notebooks: `lab02_eda.ipynb`, `lab02_feature_extraction.ipynb`, `lab02_experiments.ipynb`, `lab02_final_test_evaluation.ipynb`.

### Lab 03 (`lab_3/`)
- Scaffolded directory awaiting assignment details.

## Running Labs & Tests

Run commands from the **repository root** with the `.venv` activated:

```bash
# Lab 01 — tests & training CLI
python -m pytest src/lab/lab_1/tests/ -v
python src/lab/lab_1/scripts/train.py --config src/lab/lab_1/configs/baseline.yaml

# Lab 02 — tests, model inspection, training CLI & TensorBoard
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider src/lab/lab_2/tests/ -v
python src/lab/lab_2/scripts/inspect_models.py
python src/lab/lab_2/scripts/train.py --config src/lab/lab_2/configs/densenet121_feature_extraction.yaml
tensorboard --logdir src/lab/lab_2/outputs/logs --port 6006
```
