# DECISION_LOGS.md — Deep Learning Group 1 Decision Log

- **Motivation/Background**: This log records significant architectural and workflow decisions for the Deep Learning course repository so future contributors can understand why the codebase and process are structured as they are.
- **Purpose**: Capture decision provenance, alternatives considered, and verification evidence for Lab 01 and future course work.
- **Overview Pipeline**: Decision identified → entry drafted/recorded → index updated → referenced from roadmap/commits when relevant.
- **Detailed Plan**: §Index lists decisions; §Entries record each accepted/proposed/superseded decision using the repository decision-log convention.
- **References**: [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../.agents/templates/DECISION_LOGS_TEMPLATE.MD), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](./PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T13:45:00+07:00
- **Last Updated**: 2026-12-28T23:01:11+07:00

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
| D-009 | Organize Lab 02 modules into subpackages and nested YAML sections | agent-proposed, human-approved | accepted |
| D-010 | Compute 6-class macro metrics with zero-division guard and fixed log tags | agent-proposed, human-approved | accepted |
| D-011 | Resolve ImageNet weights via IMAGENET1K_V1 with explicit offline overrides | agent-proposed, human-approved | accepted |
| D-012 | Use a separate Python 3.11 virtual environment for Lab 02 | agent-proposed, human-approved | accepted |
| D-013 | Replace 6-class heads after pretrained loading with raw logit outputs | agent-proposed, human-approved | accepted |
| D-014 | Unfreeze plan-specified blocks and apply stage-dependent BatchNorm modes | agent-proposed, human-approved | accepted |
| D-015 | Use D-6 AdamW hyperparameters and sequential validation-monitored training | agent-proposed, human-approved | accepted |
| D-016 | Store lightweight best and resumable last checkpoints under outputs/ | agent-proposed, human-approved | accepted |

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
- **Decided by:** human
- **Trigger:** Lab 02 EDA (`src/lab/lab_2/notebooks/lab02_eda.ipynb`) found duplicate images, including train/test overlap, and data preparation needs a split rule.
- **Decision:**
  1. Keep `seg_test` (3,000 images) as the independent test set. It is not used for model selection.
  2. Split `seg_train` into train and val with stratified 80/20, `random_state=42`.
  3. Exclude the train side of the 13 duplicate groups with conflicting labels from train and val. 3 of these 13 groups also contain a test image, so this one rule covers both the train/test overlap and the label conflicts (23 train images excluded in total).
  4. Filter with a manifest CSV (`src/lab/lab_2/data/processed/split_manifest.csv`, git-ignored, regenerated by the notebook). Files in `data/raw/` are not deleted.
- **Why:** Train/test overlap would inflate test accuracy. Conflicting labels on identical images add label noise during training. Stratification keeps class proportions in val.
- **Rejected:** Using `seg_test` as validation (it must stay for final evaluation). Resampling classes (counts are within about 15% of each other). Deleting files from `data/raw/` (the manifest keeps the raw data unchanged).
- **Resulting split:** train 11,208; val 2,803; test 3,000 (official); excluded 23. Per-class counts are in the notebook output (§4).
- **Touches:** `src/lab/lab_2/notebooks/lab02_eda.ipynb`, `src/lab/lab_2/data/processed/split_manifest.csv` (not committed), `PROJECT-ROADMAP.md` §2.
- **Evidence:** Notebook output (executed top to bottom with `.venv` kernel): 18 duplicate groups, 3 train-test groups, 13 label-conflict groups (§1); class counts (§2); split counts and excluded count (§4).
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

### D-009 — Organize Lab 02 modules into subpackages and nested YAML sections
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Approved Lab 02 modeling plan specified responsibilities and 6 YAML configs but left file boundaries and YAML key nesting unspecified.
- **Decision:** Split Lab 02 code into `src/{models,configs,training,utils}/` subpackages (with `model.py`/`strategies.py`/`inspection.py`, `training_config.py`, `trainer.py`/`metrics.py`/`checkpoint.py`, `logging.py`/`seed.py`/`device.py`), CLIs in `scripts/{train,inspect_models}.py`, and YAML files `<model>_<strategy>.yaml` using nested `model`, `training`, and `evaluation` sections loaded into the flat `TrainingConfig` dataclass by `load_config`/`save_config`.
- **Why:** Mirrors Lab 01 subpackage layout and keeps model factory, strategy/BN policy, config validation, trainer/checkpointing, and utilities independently unit-testable without touching Thảo's `src/data/` or `tests/test_data.py`.
- **Rejected:** Flat top-level YAML keys (`model_name`, `learning_rate`, ...) — grouped sections chosen to separate model, optimizer, and monitoring settings; single-file training script — not chosen because strategy/BN and checkpoint rules needed isolated unit tests.
- **Touches:** `src/lab/lab_2/src/models/`, `src/lab/lab_2/src/configs/`, `src/lab/lab_2/src/training/`, `src/lab/lab_2/src/utils/`, `src/lab/lab_2/configs/`, `src/lab/lab_2/scripts/`
- **Evidence:** `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -p no:cacheprovider src/lab/lab_2/tests -q` → `69 passed, 1 skipped in 137.29s` (includes config load/save validation and all 6 YAML files).
- **Revisit if:** Team requires a different directory or YAML schema for Lab 02 integration notebooks.

### D-010 — Compute 6-class macro metrics with zero-division guard and fixed log tags
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Plan fixed `val_macro_f1` monitoring and required TensorBoard plus JSONL logs, but left class-averaging edge cases and tag/key names unspecified.
- **Decision:** Compute precision/recall/macro-F1 via `sklearn.metrics.precision_recall_fscore_support` with `labels=range(6), average="macro", zero_division=0`; write `metrics.jsonl` rows with keys `epoch`, `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`, `val_precision`, `val_recall`, `val_macro_f1`, `learning_rate`, `elapsed_seconds`; log TensorBoard scalars `Loss/train`, `Loss/val`, `Accuracy/train`, `Accuracy/val`, `Precision/val`, `Recall/val`, `MacroF1/val`, `LearningRate`.
- **Why:** Fixing `labels=range(6)` keeps the macro denominator at 6 classes even when a class receives no predictions (common on small batches), and `zero_division=0` avoids undefined-division warnings while keeping values finite for checkpoint comparison.
- **Rejected:** sklearn default `labels=None` — averages over labels present in targets/predictions only and can inflate macro-F1 when a class has zero predicted samples.
- **Touches:** `src/lab/lab_2/src/training/metrics.py`, `src/lab/lab_2/src/training/trainer.py`, `src/lab/lab_2/src/utils/logging.py`
- **Evidence:** `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B /tmp/opencode/verify_smoke_artifacts.py` → `ALL 6/6 RUNS INDEPENDENTLY VERIFIED` (all 8 TensorBoard tags and `metrics.jsonl` matched in length and `MacroF1/val` values across epoch counts 10, 10, 5, 8, 9, 10).
- **Revisit if:** Evaluation protocol changes class count, averaging rule (subject to D-005), or TensorBoard dashboard tag schema.

### D-011 — Resolve ImageNet weights via IMAGENET1K_V1 with explicit offline overrides
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Plan required pretrained backbones (`pretrained: true`) and never silently falling back to `pretrained=False`, while tests and checkpoint reloads needed offline execution.
- **Decision:** Default pretrained recipe is `*_Weights.IMAGENET1K_V1` for all 3 models; `build_model` uses sentinel `weights=_UNSET` so explicit `weights=None` forces random init even when `pretrained=True`; `load_model_from_checkpoint` rebuilds via `build_model(model_name, num_classes=..., strategy=..., pretrained=False)` from `meta.json` and loads `model_state_dict` with `torch.load(..., weights_only=True)` from `best_model.pt` (or `last_model.pt` when `use_last=True`), with no network download.
- **Why:** V1 exists for all three architectures (ResNet18/DenseNet121 also offer V2, VGG16 only V1) and gives uniform recipes; sentinel override and offline rebuild let tests and downstream notebooks load checkpoints without re-downloading weights or mutating default `pretrained=True` behavior.
- **Rejected:** `IMAGENET1K_V2` for ResNet18/DenseNet121 — mixed recipes across architectures and different default transforms expectations; monkeypatching torchvision download functions inside tests — global side effects instead of explicit `weights=None` argument.
- **Touches:** `src/lab/lab_2/src/models/model.py`, `src/lab/lab_2/src/training/checkpoint.py`
- **Evidence:** Lab 2 pytest `69 passed, 1 skipped in 137.29s` (offline model/checkpoint tests); `/tmp/opencode/verify_smoke_artifacts.py` reloaded all 6 `best_model.pt` via `load_model_from_checkpoint` offline and reproduced logged best `val_macro_f1` (`synthetic_smoke_independent_verification.json`, 6/6 matched).
- **Revisit if:** Team switches backbone recipe version, needs torchvision V2 weights, or changes checkpoint dictionary schema.

### D-012 — Use a separate Python 3.11 virtual environment for Lab 02
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Human approval of the presented Lab 02 plan item D-1 (2026-12-28 IMPLEMENT approval turn; verbatim wording not reproduced).
- **Decision:** Run Lab 02 with a dedicated Python 3.11 `.venv` created via `uv` at repository root (git-ignored, independent of Lab 01's `.venv`), installing `requirements.txt` plus torchvision CPU wheels there and appending only `PyYAML>=6.0,<7.0` and `tensorboard>=2.14,<3.0` to root `requirements.txt` (original 10 lines unchanged).
- **Why:** Lab 01 `.venv` and another worktree's environment had to stay untouched; Lab 01 tests also pass under this Python 3.11 environment (verified in isolated `/tmp` sandbox), avoiding a second environment install on CPU-only hardware.
- **Rejected:** Installing PyYAML/TensorBoard into Lab 01 `.venv` — prohibited by task isolation scope; downgrading or re-pinning existing `requirements.txt` lines — unnecessary and risked Lab 1 compatibility.
- **Touches:** `requirements.txt`, `src/lab/lab_2/README.md`
- **Evidence:** `.venv/bin/python -B -c "import sys, torch, torchvision, yaml, tensorboard, sklearn, pytest; ..."` → `3.11.18 2.6.0+cpu 0.21.0+cpu 6.0.5 2.22.0 1.9.1 9.2.0 cuda=False`; Lab 2 pytest `69 passed, 1 skipped in 137.29s`; Lab 1 sandbox pytest `62 passed in 25.29s` using the same `.venv` interpreter.
- **Revisit if:** Lab 2 moves to CUDA training on a machine needing GPU torch wheels or different Python version.

### D-013 — Replace 6-class heads after pretrained loading with raw logit outputs
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Human approval of the presented Lab 02 plan item D-3 (VGG16 Option A; 2026-12-28 IMPLEMENT approval turn, verbatim wording not reproduced).
- **Decision:** Construct backbones without `num_classes` so pretrained `IMAGENET1K_V1` state dicts load cleanly, then replace heads via `replace_classifier`: ResNet18 `model.fc = nn.Linear(512, 6)`; VGG16 Option A `model.classifier[6] = nn.Linear(4096, 6)` only (layers `0`–`5` untouched); DenseNet121 `model.classifier = nn.Linear(1024, 6)`. Outputs are raw logits for `nn.CrossEntropyLoss` with no added Softmax or Dropout.
- **Why:** Passing `num_classes=6` to torchvision constructors together with pretrained weights raises a state-dict shape error on the 1000-class classifier; keeping VGG `classifier[0:6]` preserves pretrained feature layers; `CrossEntropyLoss` applies log-softmax internally.
- **Rejected:** Passing `num_classes=6` into torchvision constructors — incompatible with pretrained classifier weight shapes; adding Softmax on forward outputs — double-normalizes logits for `CrossEntropyLoss`; VGG alternative classifier replacement (non-Option A) — not selected by approved plan.
- **Touches:** `src/lab/lab_2/src/models/model.py`
- **Evidence:** Pretrained `inspect_models.py` JSON summaries read from `src/lab/lab_2/outputs/inspection/` all show `pretrained=True` and `output_shape=[1, 6]` for all 6 model×strategy combinations; `test_model.py` in Lab 2 pytest `69 passed, 1 skipped in 137.29s`.
- **Revisit if:** Assignment changes target class count or allows non-`CrossEntropyLoss` objectives.

### D-014 — Unfreeze plan-specified blocks and apply stage-dependent BatchNorm modes
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Human approval of the presented Lab 02 plan items D-4 and D-5 (2026-12-28 IMPLEMENT approval turn, verbatim wording not reproduced).
- **Decision:** `apply_strategy` re-freezes all parameters before unfreezing: FE unfreezes head only; FT unfreezes ResNet18 `layer4`+`fc`, VGG16 `features[24:]`+`classifier[6]`, DenseNet121 `denseblock4`+`norm5`+`classifier`. `apply_batchnorm_policy` sets all BatchNorm modules to `.eval()` in FE and, in FT, frozen-backbone BNs to `.eval()` and unfrozen-backbone BNs to `.train()`; `evaluate` uses `model.eval()` + `torch.no_grad()` and restores prior training mode and BN policy afterwards.
- **Why:** Exact block-level unfreezing matches D-4 parameter budgets; keeping frozen backbone BNs in eval mode stops ImageNet running statistics from drifting when training only a few blocks, while unfrozen blocks can adapt BN statistics (VGG16 has no BN layers so its count is 0).
- **Rejected:** Unfreezing full backbone for fine-tuning — exceeds approved D-4 scope and increases overfitting/memory cost on small training split; defaulting all BNs to `.train()` during FE — mutates frozen backbone running means/variances.
- **Touches:** `src/lab/lab_2/src/models/strategies.py`, `src/lab/lab_2/src/training/trainer.py`
- **Evidence:** `src/lab/lab_2/outputs/inspection/*.json` (6 files, `pretrained=True`): FE trainable params 3,078 / 24,582 / 6,150 and BN train-mode 0/20, 0, 0/121; FT trainable params 8,396,806 / 7,104,006 / 2,166,278 and BN train-mode 5/20, 0, 33/121 (ResNet18 / VGG16 / DenseNet121). Lab 2 pytest `69 passed, 1 skipped in 137.29s`.
- **Revisit if:** Backbone architectures change, BN-free backbones are added, or experiments justify a different unfreeze depth (requires new decision entry).

### D-015 — Use D-6 AdamW hyperparameters and sequential validation-monitored training
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Human approval of the presented Lab 02 plan items D-6 and D-7 plus sequential-run requirement (2026-12-28; verbatim wording not reproduced).
- **Decision:** Use `AdamW(lr, weight_decay=1e-4)` with `lr=1e-3` for FE and `lr=1e-4` for FT, `epochs=10`, early stopping `patience=3` on `val_macro_f1` (`mode="max"`, stops when `epochs_without_improvement >= patience`, even if that epoch equals `epochs`), no LR scheduler and no class weights. Run the 6 configurations sequentially with batch size and num_workers taken from D-008 (currently batch_size=32 and num_workers=0; both settings remain conditional on D-008, which stays proposed).
- **Why:** Fixed D-6 hyperparameters keep the 3×2 comparison controlled; stopping after 3 non-improving epochs implements `patience=3` directly; sequential execution avoids holding multiple backbones/optimizers in RAM (15 GiB RAM, CPU-only machine).
- **Rejected:** LR scheduler or class weights — explicitly excluded by D-6 plan; parallel multi-config training — risk of RAM exhaustion with VGG16 (~134M params); SGD/Adam alternatives — not selected by approved D-6 plan.
- **Touches:** `src/lab/lab_2/src/training/trainer.py`, `src/lab/lab_2/configs/resnet18_feature_extraction.yaml`, `src/lab/lab_2/configs/resnet18_fine_tuning.yaml`, `src/lab/lab_2/configs/vgg16_feature_extraction.yaml`, `src/lab/lab_2/configs/vgg16_fine_tuning.yaml`, `src/lab/lab_2/configs/densenet121_feature_extraction.yaml`, `src/lab/lab_2/configs/densenet121_fine_tuning.yaml`
- **Evidence:** Sequential smoke script `/tmp/opencode/run_synthetic_smoke.py` (2026-12-28 22:28–22:43, exact 6 YAML unchanged, `pretrained=True` from local cache): `synthetic_smoke_summary.json` reports `passed=6, failed=0`; early stopping stopped VGG16 FE at epoch 5 (best 2), VGG16 FT at 8 (best 5), DenseNet121 FE at 9 (best 6); ResNet18 FE and DenseNet121 FT hit patience at epoch 10 (best 7); ResNet18 FT ran 10 epochs with best 10.
- **Revisit if:** D-008 batch size/workers is changed on confirmation, GPU becomes available, or Intel-data results justify tuning D-6 (new decision entry).

### D-016 — Store lightweight best and resumable last checkpoints under outputs/
- **Status:** accepted
- **When:** 2026-12-28T22:50:40+07:00
- **Decided by:** agent-proposed, human-approved
- **Trigger:** Human approval of D-8 artifact path plan and explicit user checkpoint, logging, and no-test-leakage requirements (2026-12-28; verbatim wording not reproduced).
- **Decision:** Write per-`run_id` (`YYYYMMDD_HHMMSS_<experiment_id>`) logs to `src/lab/lab_2/outputs/logs/<run_id>/{train.log,metrics.jsonl,tensorboard/}` and checkpoints to `src/lab/lab_2/outputs/checkpoints/<run_id>/{best_model.pt,last_model.pt,meta.json}` (overriding `LOGGING_CHECKPOINT_RULES.md` `<unit_dir>` root default). `best_model.pt` stores lightweight best-`val_macro_f1` weights (no optimizer state); `last_model.pt` includes optimizer state for `Trainer.resume_from`; all `.pt` load under `weights_only=True`; `SummaryWriter` and logger handlers close in `finally` without duplicate handlers; `Trainer` and `scripts/train.py` never accept or touch a test loader.
- **Why:** User-specified `src/lab/lab_2/outputs/` paths take precedence and are git-ignored (`.gitignore:231`); separating lightweight best weights from resumable last checkpoint serves model reload and resume independently; `finally` cleanup prevents leaked file descriptors and TensorBoard event loss on both success and exception.
- **Rejected:** `LOGGING_CHECKPOINT_RULES.md` `<unit_dir>` root paths — superseded by explicit user D-8 paths; including optimizer state in `best_model.pt` — extra size for downstream inference/evaluation that only needs weights; passing test loader into `Trainer` for convenience — risks test leakage into selection.
- **Touches:** `src/lab/lab_2/src/training/checkpoint.py`, `src/lab/lab_2/src/training/trainer.py`, `src/lab/lab_2/src/utils/logging.py`, `src/lab/lab_2/scripts/train.py`
- **Evidence:** `/tmp/opencode/verify_smoke_artifacts.py` verified on all 6 runs: `torch.load(..., weights_only=True)` succeeded on all 12 `.pt` files; `best_model.pt` epoch = first max-F1 epoch with no `optimizer_state_dict`; `last_model.pt` epoch = final epoch with `optimizer_state_dict`; `validate_meta` passed on all 6 `meta.json` (`hyperparameters.lr`/`batch_size`, timezone-aware `created_at`); smoke runner also asserted `trainer.logger.handlers == []` and `tb_logger._closed` on 6/6.
- **Revisit if:** Team consolidates Lab 02 logging paths into root `logs/`/`checkpoints/` or adopts a shared multi-lab artifact registry.

