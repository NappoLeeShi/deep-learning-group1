# DECISION_LOGS.md — Deep Learning Group 1 Decision Log

- **Motivation/Background**: This log records significant architectural and workflow decisions for the Deep Learning course repository so future contributors can understand why the codebase and process are structured as they are.
- **Purpose**: Capture decision provenance, alternatives considered, and verification evidence for Lab 01 and future course work.
- **Overview Pipeline**: Decision identified → entry drafted/recorded → index updated → referenced from roadmap/commits when relevant.
- **Detailed Plan**: §Index lists decisions; §Entries record each accepted/proposed/superseded decision using the repository decision-log convention.
- **References**: [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../.agents/templates/DECISION_LOGS_TEMPLATE.MD), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](./PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T13:45:00+07:00
- **Last Updated**: 2026-12-25T00:20:00+07:00

[STATUS: ACTIVE]

---

## Index

| ID | Title | Decided by | Status |
|---|---|---|---|
| D-001 | Use src/lab/lab_1 as the current Lab 01 working location | human | accepted |
| D-002 | Implement Lab 01 MLP with PyTorch nn.Module, autograd, and raw logit outputs | human | accepted |
| D-003 | Separate Lab 01 model, config, dataloader, and dual-logging/checkpointing modules | human | accepted |
| D-004 | Select exp002 as the best model for final test evaluation (supersedes exp008) | human | accepted |
| D-005 | Use macro averaging for Precision, Recall, F1 on the test set | human | proposed |
| D-006 | Refactor Lab 01 evaluation package to a single tested evaluator module | human | accepted |
| D-007 | Lab 02 train/val split (stratified 80/20) and handling of duplicate images | human (decision); AI-assisted draft | accepted |
| D-008 | Lab 02 image transforms and DataLoader settings (224×224, mild augmentation, ImageNet normalization, batch size 32) | human + AI (opencode) | proposed |

## Entries

### D-001 — Use src/lab/lab_1 as the current Lab 01 working location
- **Status:** accepted
- **When:** 2026-12-20T13:45:00+07:00
- **Decided by:** human
- **Trigger:** "Working location: `src/lab/lab_1/`." (user task, 2026-12-20)
- **Decision:** Lab 01 Data Foundation work currently uses `src/lab/lab_1/` as the implementation location, consistent with existing repository structure and naming conventions. The EDA notebook is at `src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb` and tests are in `src/lab/lab_1/tests/`.
- **Why:** Matches the current repository structure and naming conventions for the active Data Foundation implementation.
- **Rejected:** `labs/lab01/` — alternative considered in roadmap, but not used for the current Data Foundation implementation; no explicit whole-team rejection recorded.
- **Touches:** `src/lab/lab_1/`, `src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb`, `src/lab/lab_1/tests/`, `PROJECT-ROADMAP.md`
- **Evidence:** `find src/lab/lab_1 -maxdepth 3 -type f | sort` shows notebook/tests at the recorded paths (2026-12-20).
- **Revisit if:** Team formally adopts a different canonical Lab 01 working location.

### D-002 — Implement Lab 01 MLP with PyTorch nn.Module, autograd, and raw logit outputs
- **Status:** accepted
- **When:** 2026-12-21T04:02:28+07:00
- **Decided by:** human
- **Trigger:** Lab 01 Model Foundation implementation (`af3255e`, `0325c1d`) and open from-scratch boundary question in `PROJECT-ROADMAP.md` §1.7.
- **Decision:** Build the Lab 01 MLP classifier in [`src/lab/lab_1/src/models/mlp.py`](../src/lab/lab_1/src/models/mlp.py) by subclassing `torch.nn.Module` with `nn.Linear` layers, configurable `input_dim` (784), `hidden_dims` (default `(128, 64)`), `output_dim` (10), and `activation` (`relu` or `tanh`), using PyTorch autograd and `Adam`/`SGD` optimizers. `MLP.forward` returns raw logits compatible with `nn.CrossEntropyLoss`.
- **Why:** Satisfies the PyTorch class-based from-scratch requirement while keeping the architecture configurable and numerically stable for `CrossEntropyLoss`.
- **Rejected:** Manual NumPy/tensor-only backpropagation or prebuilt classifier heads — unnecessary given PyTorch autograd is permitted by the assignment.
- **Touches:** `src/lab/lab_1/src/models/mlp.py`, `src/lab/lab_1/src/models/__init__.py`, `src/lab/lab_1/src/configs/training_config.py`, `PROJECT-ROADMAP.md`
- **Evidence:** Commit `0325c1d` (`src/lab/lab_1/src/models/mlp.py`, lines 1–70; `src/lab/lab_1/src/configs/training_config.py`, lines 1–66).
- **Revisit if:** Course rubric restricts `nn.Module` or `nn.Linear` usage.

### D-003 — Separate Lab 01 model, config, dataloader, and dual-logging/checkpointing modules
- **Status:** accepted
- **When:** 2026-12-21T04:02:28+07:00
- **Decided by:** human
- **Trigger:** Refactoring and modularization of Lab 01 Model Foundation in commit `0325c1d` (`feat(lab1): implement1 MLP model foundation`).
- **Decision:** Organize Lab 01 training infrastructure into dedicated subpackages: `src/configs/training_config.py` (`TrainingConfig` frozen dataclass, defaulting `device="cuda"` with CPU fallback in `Trainer`), `src/data/dataloaders.py` (`create_tensor_dataloader`, `create_dataloaders`), `src/training/` (`trainer.py`, `metrics.py`, `logging.py` with `JsonlEpochLogger`, `checkpoint.py`, `plots.py`), and `src/utils/logging.py` (`setup_logger()` for timestamped `.log` application logs). `src/lab/lab_1/src/data/fashion_mnist.py` remains untouched.
- **Why:** Keeps `fashion_mnist.py` decoupled from training, separates structured per-epoch JSONL metrics from human-readable application logs, and centralizes hyperparameter validation in `TrainingConfig`.
- **Rejected:** Keeping `training_config.py` and `dataloaders.py` inside `src/training/` (moved in `0325c1d` to `src/configs/` and `src/data/`).
- **Touches:** `src/lab/lab_1/src/configs/`, `src/lab/lab_1/src/data/dataloaders.py`, `src/lab/lab_1/src/training/`, `src/lab/lab_1/src/utils/logging.py`, `PROJECT-ROADMAP.md`
- **Evidence:** Commit `0325c1d` file layout and `PROJECT-ROADMAP.md` §7.1–§7.3.
- **Revisit if:** Checkpointing/logging needs to be aligned strictly with the per-`run_id` `meta.json` layout in `.agents/rules/LOGGING_CHECKPOINT_RULES.md`.

### D-004 — Select exp002 as the best model for final test evaluation
- **Status:** accepted (supersedes the previous exp008 selection, 2026-12-25)
- **When:** 2026-12-25
- **Decided by:** human
- **Trigger:** Rerun of baseline + exp001–exp005 (20 epochs) with logs in `src/lab/lab_1/logs/`; previous exp008 artifacts/conf­igs were deleted as unreliable per user instruction.
- **Decision:** Use `src/lab/lab_1/outputs/experiments/exp002/checkpoints/best.pt` (epoch 14, `tanh [128,64]`, lr=0.001, bs=128) as the final model. Selection rule: lowest validation `val_loss`.
- **Why:** `exp002` has the lowest validation `val_loss` (0.291340, `val_acc=0.898167`) among baseline (0.304538) and exp001–exp005 (0.292689–0.307033) in the 20-epoch rerun.
- **Rejected:** `baseline` (0.304538); `exp004` (best Shirt recall only); previous `exp008` (artifacts deleted, not in rerun).
- **Touches:** `src/lab/lab_1/outputs/experiments/exp002/`, `src/lab/lab_1/outputs/results/final/exp002_test_metrics.json`, `PROJECT-ROADMAP.md` §S7
- **Evidence:** `logs/24-12-2026-23-49-10-run.log` best_epoch=14 best_metric=0.2913; checkpoint `best_metric=0.2913396008`; independent val recomputation matches; test accuracy 0.8842.
- **Revisit if:** Experiment histories are found to be wrong, or a different selection rule is agreed.

### D-005 — Use macro averaging for Precision, Recall, F1 on the test set
- **Status:** proposed
- **When:** 2026-12-23
- **Decided by:** human
- **Trigger:** Final evaluation needs one averaging rule. `PROJECT-ROADMAP.md` §1.7 recommends macro but leaves it open.
- **Decision:** Report `average="macro"` (unweighted mean over 10 classes). Per-class values are saved in `outputs/results/final/exp002_test_metrics.json`.
- **Why:** The test set has 1,000 images per class, so macro and weighted give the same result. Macro gives each class equal weight when comparing per-class errors.
- **Rejected:** `micro` (equals accuracy for single-label multi-class, adds no information); `weighted` (identical to macro here).
- **Touches:** `outputs/results/final/exp002_test_metrics.json`, `PROJECT-ROADMAP.md` §1.7
- **Evidence:** Per-class `support` values in `exp002_test_metrics.json` (1,000 each).
- **Revisit if:** The team decides to report weighted averages.

### D-006 — Refactor Lab 01 evaluation package to a single tested evaluator module
- **Status:** accepted
- **When:** 2026-12-24T21:55:00+07:00
- **Decided by:** human
- **Trigger:** Codebase audit of `src/lab/lab_1/src/evaluation/` during final report integration.
- **Decision:** Replace the five one-off CLI scripts (`common.py`, `validation_check.py`, `final_test_evaluation.py`, `demo_samples.py`, `demo_wrong_predictions.py`) with a single CWD-independent, unit-tested module [`src/lab/lab_1/src/evaluation/evaluator.py`](../src/lab/lab_1/src/evaluation/evaluator.py) (`resolve_device`, `load_trained_mlp`, `predict_probabilities`, `predict`, `discover_saved_runs`) covered by [`src/lab/lab_1/tests/test_evaluation.py`](../src/lab/lab_1/tests/test_evaluation.py). Saved final evaluation artifacts (`outputs/results/final/exp002_test_metrics.json`, `outputs/figures/final/*.png`) are preserved.
- **Why:** Eliminates duplicated wrappers over `src/training/` and `src/data/`, removes CWD-relative hard-coded paths and Vietnamese plot strings from `src/`, and adds unit-test coverage while keeping notebooks clean with standard `sklearn.metrics`, `pandas`, and `matplotlib`.
- **Rejected:** Keeping 5 untested CLI scripts in `src/evaluation/` or adding a separate `reporting.py` plotting module inside `src/evaluation/`.
- **Touches:** `src/lab/lab_1/src/evaluation/`, `src/lab/lab_1/tests/test_evaluation.py`, `src/lab/lab_1/notebooks/lab01_final_test_evaluation.ipynb`, `src/lab/lab_1/notebooks/lab01_final_report.ipynb`, `PROJECT-ROADMAP.md`
- **Evidence:** `python3 -m pytest src/lab/lab_1/tests/test_evaluation.py -v` passes.
- **Revisit if:** Team requires standalone CLI wrappers in addition to notebook/module APIs.

### D-007 — Lab 02 train/val split (stratified 80/20) and handling of duplicate images
- **Status:** accepted
- **When:** 2026-12-28 (proposed the same day; accepted after EDA outputs were saved)
- **Decided by:** human (the decisions below). The first draft of the proposal and the EDA analysis were written with AI assistance (`opencode`); the human reviewed them and made the final decisions.
- **Trigger:** Lab 02 EDA (`src/lab/lab_2/notebooks/lab02_eda.ipynb`) found duplicate images, including train/test overlap, and data preparation needs a split rule.
- **Decision:**
  1. Keep `seg_test` (3,000 images) as the independent test set. It is not used for model selection.
  2. Split `seg_train` into train and val with stratified 80/20, `random_state=42`.
  3. Exclude the train side of the 13 duplicate groups with conflicting labels from train and val. 3 of these 13 groups also contain a test image, so this one rule covers both the train/test overlap and the label conflicts (23 train images excluded in total).
  4. Filter with a manifest CSV (`src/lab/lab_2/data/processed/split_manifest.csv`, git-ignored, regenerated by the notebook). Files in `data/raw/` are not deleted.
- **Why:** Train/test overlap would inflate test accuracy. Conflicting labels on identical images add label noise during training. Stratification keeps class proportions in val.
- **Rejected:** Using `seg_test` as validation (it must stay for final evaluation). Resampling classes (counts are within about 15% of each other). Deleting files from `data/raw/` (the manifest keeps the raw data unchanged).
- **Resulting split:** train 11,208; val 2,803; test 3,000 (official); excluded 23. Per-class counts are in the notebook output (§5).
- **Touches:** `src/lab/lab_2/notebooks/lab02_eda.ipynb`, `src/lab/lab_2/data/processed/split_manifest.csv` (not committed), `PROJECT-ROADMAP.md` §2.
- **Evidence:** Notebook output (executed top to bottom with `.venv` kernel): 18 duplicate groups, 3 train-test groups, 13 label-conflict groups (§1); class counts (§2); split counts and excluded count (§5).
- **Revisit if:** The team chooses another split ratio, decides to keep the label-conflict duplicates, or the dataset source changes.

### D-008 — Lab 02 image transforms and DataLoader settings
- **Status:** proposed
- **When:** 2026-12-28
- **Decided by:** human + AI (opencode). AI drafted the code and the parameter values; the human must review and confirm before status becomes `accepted`.
- **Trigger:** Lab 02 assignment section 2 (Data Preparation) requires 224×224 input, augmentation for train only, ImageNet normalization, and the DataLoader shuffle/batch rules.
- **Decision (proposed):**
  - Train: `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `ToTensor`, `Normalize` with ImageNet mean/std.
  - Val/test: `Resize((224, 224))`, `ToTensor`, `Normalize` (no augmentation).
  - DataLoader: batch size 32; train `shuffle=True`; val and test `shuffle=False`; `num_workers=0`.
- **Why:** The assignment fixes 224×224, ImageNet normalization, and the shuffle/batch rules. The crop range and flip are mild, as the EDA notes ask for augmentation that is not too strong; the scale range is a judgment call, not a measured result.
- **Rejected:** Heavy augmentation (rotation, color jitter) before any experiment supports it; per-split custom normalization (the pretrained backbones expect ImageNet statistics).
- **Touches:** `src/lab/lab_2/src/data/preprocessing.py`, `src/lab/lab_2/src/data/dataset.py`, `src/lab/lab_2/src/data/splitting.py`, `src/lab/lab_2/tests/test_data.py`, `PROJECT-ROADMAP.md` §2.
- **Evidence:** `.venv/bin/python -m pytest src/lab/lab_2/tests -q` → 8 passed. A real batch from `build_dataloaders` gives shape (32, 3, 224, 224) for train, val, and test, with split sizes 11,208 / 2,803 / 3,000.
- **Revisit if:** Experiments (Thuận, Tiến) show augmentation hurts or helps, or the team changes the batch size or input size.

