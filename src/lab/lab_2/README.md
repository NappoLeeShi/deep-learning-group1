# Lab 02 — Modeling, Training, and Checkpointing Guide

- **Motivation/Background**: Lab 02 fine-tunes ResNet18, VGG16, and DenseNet121 on the 6-class Intel Image Classification dataset. This document explains the modeling/training modules owned by Thư and how to reproduce environment setup, runs, and verification.
- **Purpose**: Document venv creation, dependency installation, public APIs, YAML configs, artifact layout, and verification commands for Lab 02 modeling.
- **Overview Pipeline**: Create Lab 2 `.venv` → install pinned requirements → build model with strategy → load YAML `TrainingConfig` → train on train/val loaders with `Trainer` (logs, TensorBoard, early stopping, checkpoints) → reload checkpoints offline for later evaluation.
- **Detailed Plan**: §1 Scope and Ownership; §2 Environment Setup and Version Check; §3 Module Layout; §4 Public API and Examples; §5 YAML Configs and Hyperparameters; §6 Artifacts, TensorBoard, and Checkpoints; §7 Testing and Synthetic Smoke Runs.
- **References**: [`../../../docs/PROJECT-ROADMAP.md`](../../../docs/PROJECT-ROADMAP.md), [`../../../docs/DECISION_LOGS.md`](../../../docs/DECISION_LOGS.md), [`../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md`](../../../.agents/rules/LOGGING_CHECKPOINT_RULES.md), [`src/data/dataset.py`](src/data/dataset.py), [`scripts/train.py`](scripts/train.py).
- **Created**: 2026-12-28T22:23:30+07:00
- **Last Updated**: 2026-12-28T22:34:10+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Scope and Ownership](#1-scope-and-ownership)
- [2. Environment Setup and Version Check](#2-environment-setup-and-version-check)
- [3. Module Layout](#3-module-layout)
- [4. Public API and Examples](#4-public-api-and-examples)
- [5. YAML Configs and Hyperparameters](#5-yaml-configs-and-hyperparameters)
- [6. Artifacts, TensorBoard, and Checkpoints](#6-artifacts-tensorboard-and-checkpoints)
- [7. Testing and Synthetic Smoke Runs](#7-testing-and-synthetic-smoke-runs)

---

## 1. Scope and Ownership

Implemented here (modeling scope):
- Model factory and 6-class classifier replacement (`build_model`, `replace_classifier`), pretrained weight loading via `IMAGENET1K_V1` (`weights=` API).
- Feature Extraction and Fine-tuning freeze policies (`apply_strategy`) and explicit BatchNorm mode policy (`apply_batchnorm_policy`).
- Model inspection (`inspect_model`, `format_model_summary`, `save_model_summary`).
- YAML configuration (`TrainingConfig`, `load_config`, `save_config`) and 6 experiment configs.
- Training/validation loops, macro-averaged validation metrics, early stopping, `metrics.jsonl`, text logging, TensorBoard logging, checkpointing (`best_model.pt` / `last_model.pt` / `meta.json`), resume, and offline checkpoint loading.

Out of scope here (owned by teammates / later steps):
- Data preparation modules (`src/data/`) and `tests/test_data.py` belong to Thảo and are reused read-only.
- EDA notebook (`notebooks/lab02_eda.ipynb`), confusion matrix / error analysis, final model selection / final test evaluation, and the combined final notebook belong to teammates.
- `Trainer` and `scripts/train.py` never pass, iterate, or log a test DataLoader. Test-set evaluation must be a separate step after final model selection.
- Data settings (`batch_size=32`, `num_workers=0`, transforms in `src/data/preprocessing.py`) temporarily follow **D-008**, whose status in `docs/DECISION_LOGS.md` remains `proposed`.

---

## 2. Environment Setup and Version Check

Use a **separate Lab 2 `.venv` inside this worktree** (never reuse or modify Lab 1's `.venv`). Python 3.11 is recommended (compatible with `requirements.txt` pins `torch>=2.5,<2.7` and `torchvision>=0.20,<0.22`).

Verified setup commands used on this machine (`uv` available):

```bash
# Run from the repository root (deep-learning-group1-lab2)
uv venv --python /home/thu/.local/bin/python3.11 .venv
uv pip install --python .venv/bin/python --torch-backend=cpu -r requirements.txt
```

Equivalent standard-library `venv` + `pip` commands (without `uv`):

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# On CPU-only machines, CPU wheels avoid multi-GB CUDA wheels:
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<2.7" "torchvision>=0.20,<0.22"
.venv/bin/pip install -r requirements.txt
```

Version-check command:

```bash
.venv/bin/python -c "import sys, torch, torchvision, yaml, tensorboard, sklearn, pytest; \
print('python', sys.version.split()[0]); \
print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available()); \
print('PyYAML', yaml.__version__, 'tensorboard', tensorboard.__version__, \
      'scikit-learn', sklearn.__version__, 'pytest', pytest.__version__)"
```

Dependencies added in `requirements.txt` for Lab 2: `PyYAML>=6.0,<7.0` and `tensorboard>=2.14,<3.0` (all existing pins kept unchanged).

---

## 3. Module Layout

```text
src/lab/lab_2/
├── configs/                                # 6 approved YAML configs (3 models x 2 strategies)
│   ├── resnet18_feature_extraction.yaml
│   ├── resnet18_fine_tuning.yaml
│   ├── vgg16_feature_extraction.yaml
│   ├── vgg16_fine_tuning.yaml
│   ├── densenet121_feature_extraction.yaml
│   └── densenet121_fine_tuning.yaml
├── scripts/
│   ├── train.py                            # CLI: --config <yaml> [--experiment-id ...] (train/val only)
│   └── inspect_models.py                   # Sequential pretrained/random model inspection CLI
├── src/
│   ├── configs/training_config.py          # TrainingConfig, load_config, save_config
│   ├── data/                               # Thảo's data modules (read-only here)
│   ├── models/
│   │   ├── model.py                        # build_model, replace_classifier
│   │   ├── strategies.py                   # apply_strategy, apply_batchnorm_policy, head/FT helpers
│   │   └── inspection.py                   # inspect_model, format_model_summary, save_model_summary
│   ├── training/
│   │   ├── trainer.py                      # Trainer, train_model, train_one_epoch, evaluate, build_optimizer
│   │   ├── metrics.py                      # EpochMetrics, TrainingHistory, macro classification metrics
│   │   └── checkpoint.py                   # save/load_checkpoint, load_model_from_checkpoint, meta validation
│   └── utils/
│       ├── logging.py                      # setup_logger, close_logger, TensorBoardLogger, run_id helpers
│       ├── device.py                       # resolve_device ('auto' | 'cpu' | 'cuda')
│       └── seed.py                         # set_seed
├── tests/                                  # Unit tests (all offline weights=None / pretrained=False)
└── outputs/                                # Git-ignored logs, TensorBoard runs, checkpoints, summaries
```

All imports use absolute package paths rooted at the repository root (e.g. `from src.lab.lab_2.src.models.model import build_model`), so run Python/pytest commands from the repository root.

---

## 4. Public API and Examples

### 4.1 Model building, strategies, and inspection

```python
from src.lab.lab_2.src.models import (
    apply_batchnorm_policy,
    apply_strategy,
    build_model,
    inspect_model,
    replace_classifier,
    save_model_summary,
)

# Pretrained ImageNet1K_V1 weights (downloaded once to ~/.cache/torch/hub/checkpoints).
# num_classes is NEVER passed to the torchvision constructor alongside weights.
model = build_model("resnet18", num_classes=6, strategy="fine_tuning", pretrained=True)

# Offline/random initialization (used in unit tests and offline smoke tests):
model_offline = build_model("vgg16", strategy="feature_extraction", weights=None)  # weights=None overrides pretrained=True

# Switch strategy on an existing model (resets all freeze flags cleanly):
apply_strategy(model, "resnet18", "feature_extraction")

# Inspect: returns a structured dict, prints to terminal, and saves JSON ONLY if save_path is given.
summary = inspect_model(model, model_name="resnet18")  # prints summary; writes no file
summary_json_path = save_model_summary(summary, "src/lab/lab_2/outputs/inspection/resnet18_summary.json")
```

Model/head and strategy summary (approved D-3, D-4, D-5):

| Model | Replaced head | FE trainable params | FT trainable params | FE trainable total | FT trainable total | FT train-mode BNs |
|---|---|---|---:|---:|---:|---:|
| `resnet18` | `model.fc = nn.Linear(512, 6)` | `fc` | `layer4` + `fc` | 3,078 | 8,396,806 | `layer4` BNs only (5 of 20) |
| `vgg16` | `model.classifier[6] = nn.Linear(4096, 6)` (classifier `[0]`/`[3]` kept) | `classifier[6]` | `features[24:]` + `classifier[6]` | 24,582 | 7,104,006 | none (VGG16 has 0 BN) |
| `densenet121` | `model.classifier = nn.Linear(1024, 6)` | `classifier` | `denseblock4` + `norm5` + `classifier` | 6,150 | 2,166,278 | `denseblock4` + `norm5` (33 of 121) |

BatchNorm rule (D-5): `train_one_epoch` calls `model.train()` and then immediately calls `apply_batchnorm_policy(model, training=True)`. Any BatchNorm whose affine parameters are frozen (`requires_grad=False`) is forced into `.eval()` so `running_mean`, `running_var`, and `num_batches_tracked` never drift for frozen layers. `model.eval()` (used in `evaluate`) puts every BatchNorm into `.eval()`.

### 4.2 Configuration API

```python
from src.lab.lab_2.src.configs import TrainingConfig, load_config, save_config

cfg = load_config("src/lab/lab_2/configs/resnet18_feature_extraction.yaml")
print(cfg.model_name, cfg.strategy, cfg.learning_rate, cfg.epochs, cfg.checkpoint_metric)

custom = TrainingConfig(
    model_name="densenet121",
    strategy="fine_tuning",
    pretrained=True,       # set False only for offline tests/smoke runs
    epochs=10,
    learning_rate=1e-4,    # defaults to 1e-3 for FE and 1e-4 for FT when omitted
    weight_decay=1e-4,
    batch_size=32,
    early_stopping_patience=3,
    checkpoint_metric="val_macro_f1",
    checkpoint_mode="max",
)
```

### 4.3 Training API

```python
from pathlib import Path

from src.lab.lab_2.src.data.dataset import build_dataloaders
from src.lab.lab_2.src.training import Trainer, evaluate, train_model
from src.lab.lab_2.src.utils import set_seed

REPO_ROOT = Path.cwd()  # run from the repository root
set_seed(cfg.seed)
loaders = build_dataloaders(repo_root=REPO_ROOT, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

# Option A: high-level one-call helper (builds model with strategy + trains)
model, history = train_model(cfg, loaders["train"], loaders["val"], experiment_id="resnet18_fe_run1")

# Option B: explicit Trainer control (supports resume_from and custom models)
trainer = Trainer(
    model=model,
    train_loader=loaders["train"],   # ONLY train and val loaders are passed
    val_loader=loaders["val"],
    config=cfg,
    experiment_id="resnet18_fe_run1",
)
history = trainer.fit()   # closes SummaryWriter and logger handlers in finally, even on error
```

Early stopping: monitored metric is `val_macro_f1` (`mode="max"`, i.e. strict `>` improvement over best). With `early_stopping_patience=3`, training stops after **3 consecutive epochs without improvement** (e.g., if epoch 1 is best, training stops at epoch 4). `best_model.pt` is saved only when validation macro-F1 improves; `last_model.pt` is saved at the end of every epoch.

Validation metrics (`evaluate`): `loss`, `accuracy`, `precision`, `recall`, `macro_f1` — precision, recall, and F1 use macro averaging over all 6 classes (`labels=range(6)`, `zero_division=0` via `sklearn.metrics.precision_recall_fscore_support`), computed under `torch.no_grad()` with `model.eval()`.

### 4.4 Checkpoint API

```python
from src.lab.lab_2.src.training import (
    load_checkpoint,
    load_meta,
    load_model_from_checkpoint,
    save_checkpoint,
)

# Offline inference / later evaluation reload (never downloads weights; validates meta.json):
model, meta = load_model_from_checkpoint("src/lab/lab_2/outputs/checkpoints/<run_id>")
# Optionally enforce expected architecture or load last_model.pt:
model, meta = load_model_from_checkpoint("src/lab/lab_2/outputs/checkpoints/<run_id>", expected_model_name="resnet18", use_last=True)

# Low-level loading into an existing model (and optimizer for resume):
ckpt = load_checkpoint(".../last_model.pt", model=model, optimizer=trainer.optimizer, device="cpu")
start_epoch = trainer.resume_from(".../last_model.pt")  # restores model, optimizer, history, best_metric
history = trainer.fit(start_epoch=start_epoch)
```

All `.pt` payloads store only tensors and plain Python containers/primitives, so `torch.load(path, weights_only=True)` works directly on both `best_model.pt` and `last_model.pt`.

---

## 5. YAML Configs and Hyperparameters

YAML files use three sections (`model`, `training`, `evaluation`) loaded by `yaml.safe_load`:

```yaml
model:
  name: resnet18                 # resnet18 | vgg16 | densenet121
  strategy: feature_extraction   # feature_extraction | fine_tuning
  num_classes: 6
  pretrained: true

training:
  optimizer: adamw
  learning_rate: 0.001           # 1e-3 for FE, 1e-4 for FT (D-6)
  weight_decay: 0.0001           # 1e-4 (D-6)
  batch_size: 32
  epochs: 10
  early_stopping_patience: 3
  num_workers: 0
  seed: 42
  device: auto                   # auto | cpu | cuda

evaluation:
  monitor: val_macro_f1
  mode: max
```

Approved hyperparameters (D-6): AdamW (`weight_decay=1e-4`), `epochs=10`, early stopping `patience=3`, **no LR scheduler**, **no class weights**, no extra augmentation beyond `src/data/preprocessing.py`. Learning rate is `1e-3` for Feature Extraction and `1e-4` for Fine-tuning. Full intended matrix is **6 configurations** (`3 models × 2 strategies`), run **sequentially** once Intel data and `split_manifest.csv` exist:

```bash
for cfg in src/lab/lab_2/configs/*.yaml; do
  .venv/bin/python src/lab/lab_2/scripts/train.py --config "$cfg" || exit 1
done
```

Pretrained weights (`IMAGENET1K_V1`) download automatically on first use. If download fails, `scripts/train.py` exits with an explicit `RuntimeError` naming the model — it never silently falls back to `pretrained=False`.

---

## 6. Artifacts, TensorBoard, and Checkpoints

All runtime artifacts are written under `src/lab/lab_2/outputs/` (already ignored by `.gitignore`, no `.gitignore` edit needed):

```text
src/lab/lab_2/outputs/
├── logs/<run_id>/                      # run_id = YYYYMMDD_HHMMSS_<experiment_id>
│   ├── train.log                       # run metadata + per-epoch metrics + early stopping events
│   ├── metrics.jsonl                   # one JSON record per epoch (10 fields)
│   └── tensorboard/
│       └── events.out.tfevents.*       # TensorBoard scalar events
└── checkpoints/<run_id>/
    ├── best_model.pt                   # best val_macro_f1 epoch (weights + config, no optimizer state)
    ├── last_model.pt                   # final epoch (weights + optimizer state + history for resume)
    └── meta.json                       # run_id, model_name, strategy, epoch, best_val_metric, seed,
                                        # hyperparameters, created_at (ISO 8601 with timezone), etc.
```

`metrics.jsonl` fields per line (consistent names across `EpochMetrics`, `metrics.jsonl`, and TensorBoard):
`epoch`, `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`, `val_precision`, `val_recall`, `val_macro_f1`, `learning_rate`, `elapsed_seconds`.

TensorBoard scalar tags logged per epoch:
- `Loss/train`, `Loss/val`
- `Accuracy/train`, `Accuracy/val`
- `Precision/val`, `Recall/val`, `MacroF1/val`
- `LearningRate` (plus a text config entry at `run/config`)

Launch TensorBoard after or during runs:

```bash
.venv/bin/tensorboard --logdir src/lab/lab_2/outputs/logs --port 6006
```

`SummaryWriter` and file/console logger handlers are always closed in `Trainer.fit()`'s `finally` block (on normal completion, early stopping, or exception). Each `run_id` has its own logger namespace with `propagate=False`; repeated `setup_logger` calls for the same `run_id` do not add duplicate handlers.

---

## 7. Testing and Synthetic Smoke Runs

Run all Lab 2 tests sequentially from the repository root (uses Lab 2 `.venv`):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -p no:cacheprovider src/lab/lab_2/tests -v
```

- All model tests use `weights=None` (or `pretrained=False`) and never download weights.
- All test artifacts (logs, JSONL, TensorBoard events, `.pt`, `meta.json`) are written to pytest's `tmp_path`, never to the repository tree.
- Tests run sequentially (`num_workers=0`, no parallel pytest plugins) to stay RAM-safe with VGG16.
- `tests/test_data.py::test_real_manifest_split_sizes_match_notebook` skips until `src/lab/lab_2/data/processed/split_manifest.csv` is generated.

What requires the real Intel dataset (`src/lab/lab_2/data/raw/...` + `split_manifest.csv` from `notebooks/lab02_eda.ipynb` §4):
- Running `scripts/train.py --config ...` on Intel images (`build_dataloaders` reads `src/lab/lab_2/data/processed/split_manifest.csv` via Thảo's code).
- Reporting real Intel validation macro-F1, comparing the 6 configs, selecting a final model, and evaluating once on the held-out test split. Synthetic smoke tests only prove the training/logging/checkpointing pipeline works mechanically — they are never Intel dataset results.
