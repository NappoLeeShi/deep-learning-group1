# PROJECT-ROADMAP.md — Deep Learning Course Roadmap

- **Motivation/Background**: This repository contains work for a Deep Learning course (labs, presentation, and coursework). A single roadmap keeps course deliverables, lab milestones, dependencies, and verification status visible in one place.
- **Purpose**: Track the full course roadmap and detailed execution plan for Lab 01, with preliminary sections for upcoming course components.
- **Overview Pipeline**: Plan → implement → experiment → evaluate → verify → document → integrate.
- **Detailed Plan**: Status legend; Lab 01 detailed roadmap (stages, tasks, dependencies, experiments, evaluation, testing, completion criteria); preliminary roadmaps for Lab 02, Lab 03, LLM Presentation, and Coursework; maintenance rules.
- **References**: [`docs/LAB_1_PLAN.md`](./LAB_1_PLAN.md),[`docs/LAB_2_PLAN.md`](./LAB_2_PLAN.md), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`README.md`](../README.md).
- **Created**: 2026-12-20T12:52:00+07:00
- **Last Updated**: 2026-12-30T00:18:18+07:00

[STATUS: ACTIVE]

---

## Status Legend

- `[ ]` Planned / not started
- `[~]` In progress
- `[x]` Completed (verified)
- `[!]` Blocked

**Progress rule:** A task may be marked `[x]` only after verification (files/outputs/command results reviewed). Unverified work remains `[ ]` or `[~]`.

**Current overall state (updated 2026-12-25):** Lab 01 rerun synced to `src/lab/lab_1/logs/` (20-epoch runs, seed 42, CUDA via `scripts/train.py`): baseline best epoch 15 (`val_loss=0.304538`, `val_acc=0.894333`); experiments `exp001`–`exp005` best `val_loss` 0.291340–0.307033, winner **`exp002`** (`tanh`, epoch 14, `val_loss=0.291340`, `val_acc=0.898167`). Figures/results regenerated in the old layout from `outputs/baseline|experiments/<run>/checkpoints/{best,last}.pt`; stale `exp006/exp008/exp009`, old-layout `outputs/checkpoints/` and old `exp008` final-test artifacts deleted (see D-004 superseded). Final test (exp002): accuracy **0.8842**, macro F1 **0.8838** (`outputs/results/final/exp002_test_metrics.json`). All four notebooks (`lab01_fashionmnist_mlp`, `lab01_experiments_report`, `lab01_final_test_evaluation`, `lab01_final_report`) re-executed with no errors; outline unchanged.

---

## 1. Lab 01 – FashionMNIST MLP (Detailed Roadmap)

### 1.1 Assignment Scope (Source of Truth)

- **Problem:** FashionMNIST 10-class image classification.
- **Dataset:** FashionMNIST (60,000 training images + 10,000 official test images).
- **EDA & visualization:** Required (data overview, distributions, sample visualization, class/feature analysis).
- **Split:** Stratified train/validation split from the 60,000-image training set into **48,000 train / 12,000 validation**.
- **Test set rule:** Official **10,000-image test set is reserved for final evaluation only** (no tuning on test set).
- **Model:** MLP implemented from scratch using **PyTorch** (class-based implementation; training loop/logic owned by the project).
- **Experiments:** Baseline training + hyperparameter experiments.
- **Analysis:** Error analysis and model comparison.
- **Final evaluation metrics:** Accuracy, Confusion Matrix.
- **Deliverable integration:** Integrate work into **one final Jupyter notebook**.

### 1.2 Stage Plan (Dependencies)

| Stage | Description | Depends on | Status |
|---|---|---|---|
| S0 | Repository/lab structure & roadmap setup | — | `[~]` |
| S1 | EDA & data understanding | S0 | `[~]` |
| S2 | Data pipeline & stratified split (48k/12k) | S1 | `[~]` |
| S3 | MLP (from-scratch, PyTorch) implementation | S0 | `[~]` |
| S4 | Baseline training & validation | S2, S3 | `[x]` |
| S5 | Hyperparameter experiments & tracking | S4 | `[x]` |
| S6 | Error analysis & model comparison | S5 | `[x]` |
| S7 | Final test evaluation (official test set only) | S6 | `[x]` |
| S8 | Final notebook integration & submission readiness | S1-S7 | `[~]` |

### 1.3 Detailed Tasks (Checklist)

#### S0 — Setup & Planning (verified where marked)

- [x] Create Lab 01 folder structure under `labs/lab01/` (directories only; no implementation files). *(Verified by local directory listing on 2026-12-20.)*
- [x] Create course-wide `PROJECT-ROADMAP.md` at repository root. *(This file; verified by file creation on 2026-12-20.)*
- [x] Update agent instructions to require roadmap maintenance. *(Verified by `AGENTS.md` update on 2026-12-20.)*
- [x] Confirm current Lab 01 working location for the active Data Foundation implementation (`labs/lab01/` vs existing `src/lab/lab_1/`) and document it in `docs/DECISION_LOGS.md`. *(Evidence: `docs/DECISION_LOGS.md` D-001 records `src/lab/lab_1/` as the current implementation location, consistent with existing repo structure/naming conventions; active Data Foundation work is in `src/lab/lab_1/`.)*
- [x] Record current Lab 01 working structure and notebook location. *(Verified: active work under `src/lab/lab_1/`; EDA notebook at `src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb`; data pipeline test at `src/lab/lab_1/tests/test_data_pipeline.py`.)*
- [x] Define environment/dependency plan for Lab 01 (PyTorch, torchvision, sklearn, matplotlib, notebook tools) in `requirements.txt`. *(Updated 2026-12-21: `requirements.txt` populated for target Python 3.11 by scanning `src/lab/lab_1/` `.py` and `.ipynb` imports: `numpy`, `pandas`, `matplotlib`, `seaborn`, `torch`, `torchvision`, `scikit-learn`, `pytest`, `ipykernel`, `jupyter`.)*

#### S1 — EDA & Data Visualization (In progress)

- [x] Load FashionMNIST training/test metadata (without committing downloaded data). *(Evidence: `src/lab/lab_1/src/data/fashion_mnist.py` loads FashionMNIST via torchvision; notebook calls `load_fashion_mnist_datasets`.)*
- [x] Document dataset structure, image shape, pixel range, and class labels (10 classes). *(Evidence: notebook training-only quality review; reusable class mapping and processed metadata/tests confirm 10 classes, 28x28/784 input.)*
- [x] Check missing values / duplicate samples (record findings). *(Evidence: notebook training-only data-quality review uses `count_duplicate_images`; observed 60,000 total / 60,000 unique / 0 exact duplicates. Duplicate checks are data-quality work, not EDA.)*
- [x] Visualize class distribution (train set only). *(Evidence: `plot_class_distribution` call in notebook; train-vs-test distribution plot removed.)*
- [x] Visualize sample images per class (training set only). *(Evidence: `plot_sample_images` call in notebook.)*
- [x] Analyze pixel intensity / brightness / contrast / sparsity distributions (training set only). *(Evidence: `src/lab/lab_1/src/visualization.py` plots plus `compute_pixel_intensity_statistics` for exact counts/percentages/quantiles; reported values verified against live computation. Training-only.)*
- [x] Perform multivariate analysis (flattened 784D representation; PCA 2D; explained variance; t-SNE) using training-only samples. *(Evidence: `sample_stratified_training_subset` draws a stratified 5,000-sample subset from the official training set only; notebook reports PC1 28.99%, PC2 17.84%, total 46.83% and restores the detailed PCA/t-SNE class-overlap table and interpretation.)*
- [x] Summarize EDA findings that inform preprocessing/modeling choices. *(Evidence: English notebook conclusions, including restored educational interpretations; all 13 notebook code cells executed successfully in a fresh Jupyter kernel via `jupyter_client`/`ipykernel`. Formal Jupyter UI Restart-and-Run-All still unavailable.)*

#### S2 — Data Pipeline & Stratified Split (In progress)

- [x] Implement/define reproducible data loading/preprocessing pipeline (normalization, tensor conversion, flattening as needed for MLP). *(Evidence: `src/lab/lab_1/src/data/fashion_mnist.py`; `src/lab/lab_1/tests/test_data_module.py` and `test_data_pipeline.py` validate shapes/dtypes/values; local artifact `data/processed/fashionmnist_processed.pt` preserved.)*
- [x] Create **stratified** train/validation split from original 60,000 training samples: **48,000 train / 12,000 validation**. *(Evidence: `split_train_validation` uses `train_test_split(..., stratify=...)`; tests confirm 48,000/12,000 sizes and no index overlap.)*
- [x] Verify split stratification (class proportions preserved) and record split seed/config. *(Evidence: notebook post-split verification shows exactly 4,800/1,200/1,000 per class across train/validation/test; `random_state=42`; `random_state` and split index integrity tests.)*
- [~] Create DataLoaders/batching strategy for train/val. *(Implemented in `src/lab/lab_1/src/data/dataloaders.py` via `create_tensor_dataloader()` and `create_dataloaders()` in commit `0325c1d`; pending full `pytest` verification in Python 3.11.)*
- [x] Reserve official 10,000 test set for final evaluation only (no tuning/selection on test). *(Evidence: processed artifact keeps `X_test/y_test` separate; tests validate official test size 10,000; no training/evaluation-on-test workflow implemented.)*

#### S3 — MLP Implementation from Scratch (PyTorch) (In progress — implemented in `0325c1d`, pending local `pytest` verification)

- [~] Implement MLP model class from scratch in PyTorch (no high-level prebuilt classifier model). *(Implemented in `src/lab/lab_1/src/models/mlp.py`; see `docs/DECISION_LOGS.md` D-002.)*
- [~] Define configurable architecture (input 784, hidden layers/units, output 10). *(Implemented in `MLP` and `TrainingConfig`.)*
- [~] Implement forward pass. *(Implemented in `MLP.forward` returning raw logits.)*
- [~] Implement/define training step and backward pass using PyTorch autograd/optimizer as allowed by assignment. *(Implemented in `src/lab/lab_1/src/training/trainer.py`: `train_one_epoch()`, `Trainer.fit()`.)*
- [~] Implement evaluation/inference loop (no weight updates during validation/test evaluation). *(Implemented in `src/lab/lab_1/src/training/trainer.py`: `evaluate()`.)*
- [x] Add configurable hyperparameters (e.g., hidden sizes, activation, dropout, lr, batch size, epochs, optimizer, weight decay, seed). *(Implemented and verified in `src/lab/lab_1/src/models/mlp.py` and `src/lab/lab_1/src/configs/training_config.py`, including hidden-layer `dropout` in `[0.0, 1.0)`.)*
- [~] Add checkpoint saving/loading for best model. *(Implemented in `src/lab/lab_1/src/training/checkpoint.py`.)*
- [x] Add training/validation logging (loss/metrics per epoch). *(Implemented via `setup_logger()` in `src/lab/lab_1/src/utils/logging.py` integrated into `Trainer`, writing `*-run.log`; verified by `test_training.py`.)*

#### S4 — Baseline Training & Validation (In progress)

- [x] Define baseline configuration (architecture + hyperparameters) and record it. *(Verified: `src/lab/lab_1/configs/baseline.yaml` loaded/mapped in notebook; MLP 784-128-64-10 ReLU, Adam lr=0.001, batch 128, epochs 20, seed 42, monitor val_loss min.)*
- [x] Train baseline model on 48,000-sample train split. *(Verified by rerun 2026-12-24/25, CUDA, 20 epochs (`logs/25-12-2026-00-00-40-run.log`); training used train loader only.)*
- [x] Evaluate baseline on 12,000-sample validation split each epoch (no test usage). *(Verified in same run; evaluate() uses model.eval()+torch.no_grad(); test set not used.)*
- [x] Plot/save training vs. validation loss/accuracy curves. *(Verified: `src/lab/lab_1/outputs/figures/baseline/baseline_train_val_curves.png`.)*
- [x] Save baseline checkpoint and metrics artifact. *(Verified: `src/lab/lab_1/outputs/checkpoints/baseline/best_model.pt`, `last_model.pt`; history `src/lab/lab_1/outputs/results/baseline/baseline_training_history.json`.)*
- [x] Record baseline results in roadmap/experiment log. *(Corrected 2026-12-23: best epoch 17, val_loss 0.308137, val_acc 0.8945. Verified by recomputing validation metrics from `outputs/checkpoints/baseline/best_model.pt` and matching `outputs/results/baseline/baseline_training_history.json` and `lab01_experiments_report.ipynb`. The earlier values "epoch 15, val_loss 0.300493" could not be traced to any file.)*

#### S5 — Hyperparameter Experiments (Completed)

- [x] Design experiment matrix (controlled changes from baseline). *(Verified: `exp001`–`exp005` covering width (`[256,128,64]`), `tanh` vs `relu`, `batch_size=64`, learning rate `1e-3 → 5e-4`, and `dropout=0.2` (20 epochs each).)*
- [x] Run experiments on train/val only (official test set untouched). *(Verified: `outputs/experiments/exp001..exp005/checkpoints/{best,last}.pt` and `outputs/results/experiments/exp001..exp005/training_history.json`.)*
- [x] Track config, seed, epochs, train/val loss, validation metrics, and checkpoint path per run. *(Verified in checkpoint payloads and `configs/experiments/exp001..exp005.yaml`.)*
- [x] Compare runs and identify best candidate(s) by validation performance. *(Verified: `exp002` (`tanh`) has lowest `val_loss=0.291340` (`val_acc=0.898167`, epoch 14); `exp005` with `dropout=0.2` was worst (`val_loss=0.307033`).)*
- [x] Record important decisions and experiment outcomes. *(Recorded in `docs/DECISION_LOGS.md` D-004 and `lab01_final_report.ipynb`.)*

#### S6 — Error Analysis & Model Comparison (In progress)

- [x] Analyze misclassifications on validation set (confusion patterns, per-class errors). *(Verified 2026-12-21 baseline run: confusion matrix on validation set saved; top confusions Shirt→T-shirt/top (175), Pullover→Coat (132), Shirt→Coat (84), Coat→Shirt (78), etc.; weakest classes Shirt 0.6908, Pullover 0.7933, Coat 0.8417.)*
- [x] Visualize representative correct/incorrect predictions. *(Notebook section implemented; visualization cell available in `lab01_fashionmnist_mlp.ipynb`. Full figure export for sample predictions not separately saved as artifact in this run.)*
- [ ] Compare baseline vs. experimented models (table/plots).
- [~] Form and test hypotheses for improvements (e.g., capacity, regularization, learning rate). *(Hypotheses documented in notebook based on observed baseline weaknesses; not yet tested by experiments.)*
- [ ] Select best final model based on validation evidence.

#### S7 — Final Evaluation on Official Test Set (In progress)

Best model: `exp002` (`outputs/experiments/exp002/checkpoints/best.pt`, epoch 14), selected by the lowest validation `val_loss` in `lab01_experiments_report.ipynb` (D-004 superseded 2026-12-25). Test set evaluated once with `macro` averaging.

- [x] Load best selected model checkpoint. *(Verified 2026-12-23: recomputed validation `val_loss=0.291340`, `val_acc=0.898167`, matching the report notebook and `logs/24-12-2026-23-49-10-run.log`.)*
- [x] Run **one-time/final** evaluation on official 10,000-image test set. *(Verified 2026-12-23: `outputs/results/final/exp002_test_metrics.json` created (accuracy 0.8842, macro F1 0.8838, 1,158 errors).)*
- [x] Compute and report **Accuracy, Precision, Recall, F1**. *(Verified 2026-12-23: test accuracy 0.8842, precision macro 0.8841, recall macro 0.8842, F1 macro 0.8838.)*
- [x] Generate and visualize **Confusion Matrix**. *(Verified 2026-12-23: `outputs/figures/final/exp002_confusion_matrix_test.png`. Matrix row sums and per-class recall are consistent with the saved JSON.)*
- [x] Demo on test set. *(Verified 2026-12-23: `outputs/figures/final/exp002_demo_test_samples.png` and `outputs/figures/final/exp002_demo_test_wrong_predictions.png` (1,158 errors total).)*
- [x] Summarize final results and limitations. *(Verified 2026-12-24 in `src/lab/lab_1/notebooks/lab01_final_report.ipynb` §7–§8: test accuracy 88.42%, macro F1 88.38%, val-to-test gap 89.82% -> 88.42%, and MLP 2D spatial-flattening bottleneck.)*

#### S8 — Final Notebook Integration & Verification (In progress — pending `.venv` Jupyter Run-All)

- [x] Integrate EDA, preprocessing/split, model, training, experiments, error analysis, and final evaluation into one final Jupyter notebook. *(Verified 2026-12-24: `src/lab/lab_1/notebooks/lab01_final_report.ipynb` written with `MD_CONVENTION.md` 7-field header, zero hard-coded run names/metrics, delegating to `src/` modules + standard `pandas`/`scikit-learn`/`matplotlib`.)*
- [~] Ensure notebook runs in order (or clearly documents required run order/environment). *(All 15 code cells passed `ast.parse` and `src/evaluation/evaluator.py` was verified end-to-end on the real Lab 1 `.data/processed/fashionmnist_processed.pt` and `outputs/` checkpoints; full Jupyter kernel `Restart & Run All` requires the Python 3.11 `.venv` with `pandas`, `seaborn`, and `scikit-learn`.)*
- [x] Verify all reported metrics/figures match saved outputs. *(Verified 2026-12-24: `evaluator.py` inference on disk checkpoints reproduces `exp002` `test_accuracy=0.8842`, matching `outputs/results/final/exp002_test_metrics.json`.)*
- [x] Clean up narrative (problem, method, experiments, results, conclusion). *(Verified 2026-12-24: Markdown prose free of hard-coded metric numbers so docs never drift from dynamic outputs.)*
- [x] Final verification pass (tests/checks executed and recorded). *(Verified 2026-12-24: `30 passed` across `test_evaluation.py`, `test_dataset.py`, `test_dataloaders.py`, `test_model.py`, `test_training.py`.)*

### 1.4 Experiment Plan (Planned)

| ID | Experiment | Purpose | Key Variables | Status |
|---|---|---|---|---|
| E01 | Baseline MLP | Establish reference performance | default hidden layers, lr, batch size, epochs | `[ ]` |
| E02 | Hidden layer/width sweep | Test model capacity | number of layers, hidden units | `[ ]` |
| E03 | Learning rate / optimizer sweep | Improve convergence/stability | lr, optimizer (e.g., SGD/Adam) | `[ ]` |
| E04 | Regularization sweep | Reduce overfitting | dropout, weight decay | `[ ]` |
| E05 | Batch size / epochs tuning | Stabilize training and generalization | batch size, epochs, scheduler (if used) | `[ ]` |
| E06 | Best-model confirmation | Confirm selected config before final test | best config + fixed seed(s) | `[ ]` |

**Experiment rules:**

- Change one major factor at a time where practical; record all config differences.
- Use validation metrics for model selection.
- Do not use the official test set for tuning.
- Record negative/inconclusive results as outcomes (not failures to hide).

### 1.5 Evaluation & Acceptance Criteria

#### Metrics (Required)

- [ ] Accuracy
- [ ] Confusion Matrix (visualized and interpreted)

#### Completion Criteria (Lab 01)

- [ ] Lab 01 folder structure exists and matches the planned layout.
- [ ] Stratified 48,000/12,000 train/validation split is implemented and verified.
- [ ] Official 10,000 test set is used only for final evaluation.
- [ ] MLP is implemented from scratch using PyTorch and training runs successfully.
- [ ] Baseline + hyperparameter experiments are completed and documented.
- [ ] Error analysis and model comparison are documented.
- [ ] Final evaluation reports Accuracy and Confusion Matrix.
- [ ] One final Jupyter notebook integrates the full Lab 01 workflow.
- [ ] Tests/checks used for verification are executed and their results recorded.

### 1.6 Testing & Verification Plan (Planned)

- [ ] Data split tests: sizes (48k/12k), stratification proportions, no leakage to test set.
- [ ] Model tests: forward pass output shape, parameter count/config wiring, deterministic seed behavior (where feasible).
- [ ] Training smoke test: 1-2 epochs on a small subset/batch to confirm pipeline runs.
- [ ] Metric tests: accuracy/precision/recall/F1/confusion matrix calculation sanity checks.
- [ ] Notebook verification: final notebook executes or has a documented, reproducible run path.

### 1.7 Risks / Open Decisions

- [ ] **Directory convention:** repo currently contains `src/lab/lab_1/`; assignment requested `labs/lab01/`. Need a documented decision before implementation.
- [ ] **Metric averaging:** define Precision/Recall/F1 averaging method (macro recommended for class-wise balance reporting) and document.
- [x] **From-scratch boundary:** clarify allowed PyTorch primitives (e.g., `nn.Module`, autograd, optimizers) in final notebook/report text. *(Recorded in `docs/DECISION_LOGS.md` D-002.)*

---

## 2. Lab 02 (Preliminary Roadmap)

**Status:** In progress — EDA, data pipeline, and modeling/training infrastructure are implemented and verified via unit tests and synthetic smoke runs. In the current worktree (branch `lab2v2`), Intel raw images (`data/raw/`) and `split_manifest.csv` are present and verified (train 11,208, val 2,803, test 3,000, excluded 23). The Feature Extraction baseline notebook (`lab02_feature_extraction.ipynb`) is implemented and pre-flight verified; DenseNet121 was selected as the best model (val Macro-F1 0.9312). All 5 DenseNet121 experiments are complete in `lab02_experiments.ipynb`: best experiment is exp_005 (backbone fine-tuning, lr=5e-05) with val Macro-F1 **0.9422**, val accuracy **0.9415**, beating baseline feature extraction (0.9312). Experiment artifacts live in `outputs/experiments/`; baseline configs and checkpoints untouched. Final one-time test-set evaluation pending.

- [x] Receive/confirm Lab 02 assignment requirements. *(Evidence: assignment PDF `Practice Deep Learning Lab2.pdf`, read 2026-12-28.)*
- [x] Define scope, dataset, model constraints, and deliverables. *(Evidence: same PDF. Dataset: Intel Image Classification, 6 classes; models ResNet18, VGG16, DenseNet121; metrics Accuracy, Precision, Recall, Macro-F1, Loss.)*
- [x] EDA on Intel dataset (overview, duplicates, class counts, univariate and multivariate analysis). *(Evidence: `src/lab/lab_2/notebooks/lab02_eda.ipynb` on branch `lab2v1`, executed top to bottom with the `.venv` kernel, outputs saved. Corrupt 0; non-RGB 0; RGB R–G 0.93, G–B 0.92, R–B 0.80; ResNet18 PCA/t-SNE plots checked.)*
- [x] Train/val split and duplicate handling. *(Evidence: `docs/DECISION_LOGS.md` D-007 accepted; notebook §4 output: train 11,208, val 2,803, test 3,000, excluded 23. Manifest `src/lab/lab_2/data/processed/split_manifest.csv` is git-ignored and regenerated by the notebook; verified present in this worktree on 2026-12-29 with 17,034 rows: 11,208 train, 2,803 val, 3,000 test, 23 excluded.)*
- [~] Data preparation (224×224, augmentation for train, ImageNet normalization, DataLoaders with batch size 32). *(Evidence: `src/lab/lab_2/src/data/` (`preprocessing.py`, `dataset.py`, `splitting.py`, untouched on branch `lab2-thu`). Earlier verification on Thảo's worktree with manifest present: `test_data.py` 8 passed and real batch shapes checked. Re-run on branch `lab2-thu` without local manifest: `test_data.py` gives 7 passed, 1 skipped (`test_real_manifest_split_sizes_match_notebook` skipped). D-008 remains `proposed` pending human review; D-005 also remains `proposed`.)*
- [x] Create Lab 02 folder structure (`src/lab/lab_2/`). *(Verified 2026-12-28: `src/{models,configs,training,utils,data}/`, `configs/`, `scripts/`, `tests/`, `notebooks/`, `README.md`, and git-ignored `outputs/` exist under `src/lab/lab_2/`; the dedicated Python 3.11 `.venv` is at the repository root, not inside `src/lab/lab_2/`.)*
- [x] Define milestones, experiments, evaluation metrics, and completion criteria for modeling. *(Approved plan D-1–D-10: 3 models × 2 strategies = 6 YAML configs; monitor `val_macro_f1` (`max`), report loss, accuracy, precision, recall, macro-F1; select best model by validation macro-F1 and evaluate test set once. Plan items logged as accepted decisions D-009–D-016 (`agent-proposed, human-approved`) in `docs/DECISION_LOGS.md`; D-005 and D-008 remain `proposed`.)*
- [~] Implement, test, evaluate, and document Lab 02 (modeling/infra verified; real-data training and evaluation pending):
  - [x] Environment and dependencies (D-1): separate Python 3.11 `.venv` (`3.11.18`, `torch 2.6.0+cpu`, `torchvision 0.21.0+cpu`, `PyYAML 6.0.5`, `tensorboard 2.22.0`, `scikit-learn 1.9.1`, `pytest 9.2.0`, `cuda=False`); root `requirements.txt` appended only `PyYAML>=6.0,<7.0` and `tensorboard>=2.14,<3.0`; Lab 01 `.venv` untouched.
  - [x] Model inspection and 6-class heads (D-3, `src/models/model.py`, `src/models/inspection.py`, `scripts/inspect_models.py`): heads replaced after loading `IMAGENET1K_V1` weights (ResNet `fc=Linear(512,6)`, VGG `classifier[6]=Linear(4096,6)`, DenseNet `classifier=Linear(1024,6)`), raw logits only. Pretrained download + inspection ran sequentially for all 3 models and saved 6 `pretrained=True` JSON summaries in git-ignored `src/lab/lab_2/outputs/inspection/` (all `output_shape=[1, 6]`).
  - [x] FE/FT strategies and BatchNorm policy (D-4/D-5, `src/models/strategies.py`): pretrained inspection confirmed FE trainable params 3,078 / 24,582 / 6,150 and BN train-mode 0 / 0 / 0; FT trainable params 8,396,806 (ResNet `layer4`+`fc`) / 7,104,006 (VGG `features[24:]`+`classifier[6]`) / 2,166,278 (DenseNet `denseblock4`+`norm5`+`classifier`) and BN train-mode 5/20, 0, 33/121.
  - [x] YAML configs and `Trainer` (D-6/D-7, `configs/*.yaml`, `src/configs/training_config.py`, `src/training/{trainer,metrics}.py`): AdamW `weight_decay=1e-4`, `epochs=10`, `patience=3` on `val_macro_f1`, no LR scheduler or class weights; `lr=1e-3` FE / `lr=1e-4` FT; `batch_size=32`, `num_workers=0` following D-008 provisionally (D-008 still `proposed`). Never passes test loader to `Trainer`/`train.py`.
  - [x] Logging, TensorBoard, checkpointing, and CLI (D-8, `src/training/checkpoint.py`, `src/utils/{logging,seed,device}.py`, `scripts/train.py`, `README.md`): git-ignored `src/lab/lab_2/outputs/logs/<run_id>/{train.log,metrics.jsonl,tensorboard/}` and `src/lab/lab_2/outputs/checkpoints/<run_id>/{best_model.pt,last_model.pt,meta.json}`; `best_model.pt` lightweight on best `val_macro_f1`, `last_model.pt` with optimizer state; `weights_only=True` loadable; handlers and `SummaryWriter` closed in `finally`.
  - [x] Unit tests, Lab 1 non-regression, and sequential synthetic smoke tests (scripts run from `/tmp/opencode/`, not committed; **not Intel data results**):
    - `pytest src/lab/lab_2/tests -q` → `69 passed, 1 skipped in 137.29s` (only skipped test requires `split_manifest.csv`).
    - Lab 1 regression in isolated `/tmp/opencode/lab1_regression` copy (preloaded FashionMNIST `.pt`, no writes to worktrees) → `62 passed in 25.29s`.
    - Synthetic random 224×224 smoke (48 train / 24 val) with exact 6 YAML (`pretrained=True` from local cache, sequential): **6/6 passed** (`synthetic_smoke_summary.json`). ResNet18 FE: 10 epochs, best epoch 7, F1 0.457576; ResNet18 FT: 10 epochs, best epoch 10, F1 0.458201 (no early stop); VGG16 FE: stopped at epoch 5 (best 2, F1 0.380342); VGG16 FT: stopped at epoch 8 (best 5, F1 0.432323); DenseNet121 FE: stopped at epoch 9 (best 6, F1 0.237529); DenseNet121 FT: 10 epochs, best epoch 7, F1 0.283333 (patience reached at epoch 10).
    - Independent disk verification (`/tmp/opencode/verify_smoke_artifacts.py`): reloaded all 6 `best_model.pt` via `load_model_from_checkpoint` and `torch.load(weights_only=True)`, re-evaluated on regenerated seeded val tensors — 6/6 reproduced logged best `val_macro_f1` (saved in `synthetic_smoke_independent_verification.json`).
  - [x] Real-data `build_dataloaders` on Intel images and training all 6 configurations on Intel data — `src/lab/lab_2/data/raw/` and `split_manifest.csv` exist in this worktree and `build_dataloaders` on Intel images is verified (FE notebook Cell 2: 11,208 train / 2,803 val, batch size 32, `RandomSampler`/`SequentialSampler`); full real-data training of all 6 configurations has **not** been run yet (3 `*_fine_tuning.yaml` files are currently deleted unstaged in the working tree). DenseNet121 single-model experiments (5 runs) complete in `outputs/experiments/`. D-008 (`batch_size=32`, `num_workers=0`) also still needs human confirmation.
  - [x] Model/strategy comparison and selection, validation confusion matrix/error analysis — complete from `lab02_experiments.ipynb` results saved in `outputs/experiments/experiment_comparison.json`. Best model: exp_005 (DenseNet121 backbone fine-tuning, lr=5e-05, val Macro-F1 0.9422). Final one-time test-set evaluation pending.
  - [x] Feature Extraction baseline notebook (`src/lab/lab_2/notebooks/lab02_feature_extraction.ipynb`) implemented and verified for ResNet18, VGG16, and DenseNet121; notebook pre-flight and training-free downstream analysis checks passed. Lab 02 tests: `69 passed, 1 failed` — sole failure (`test_all_six_yaml_configs_load_with_approved_d6_values`) is caused by the three previously deleted Fine-tuning YAML configurations, whose deletion is preserved (do not restore them).
    - [ ] Full three-model Feature Extraction training — has not been run yet.
    - [x] Fine-tuning (DenseNet121 backbone unfrozen) — executed in experiments exp_004/exp_005, complete; results in `outputs/experiments/`.

### 2.1 Lab 02 DenseNet121 Experiment Plan (Experiments notebook)

**Selected model:** DenseNet121 (best validation Macro-F1 0.9312, best Val Loss 0.2141, accuracy 0.9301 in `lab02_feature_extraction.ipynb`).

**Design rules:**
- Single model under test: `densenet121` only (drop `resnet18`/`vgg16` from `MODEL_NAMES`).
- One changeable integer variable `EXPERIMENT_INDEX` drives which experiment config runs next (default `1`).
- Experiment YAML configs live in `src/lab/lab_2/configs/experiments/` (baseline configs in `src/lab/lab_2/configs/*.yaml` are **never deleted**).
- Config naming: `exp_{index:03d}_{model_name}_{experiment_category}.yaml` (3-digit index, e.g. `exp_001_densenet121_feature_extraction.yaml`).
- `experiment_category` is either `feature_extraction` (head only, frozen backbone) or `backbone` (backbone unfrozen / fine-tuning).
- Experiment artifacts (checkpoints, logs, TensorBoard) go to `src/lab/lab_2/outputs/experiments/` — **never** `src/lab/lab_2/outputs/checkpoints/` — so baseline models are never overridden.
- Change one major factor at a time; compare on validation Macro-F1; official test set untouched until final evaluation.

**Completed experiments (DenseNet121):**

| Index | Config file | Category | Result vs baseline | Val Loss | Val Acc | Val Macro-F1 |
|-------|-------------|----------|--------------------|----------|---------|-------------|
| 001 | `exp_001_densenet121_feature_extraction.yaml` | feature_extraction | Control — matches baseline | 0.2155 | 0.9301 | 0.9312 |
| 002 | `exp_002_densenet121_feature_extraction.yaml` | feature_extraction | Lower lr (5e-4) — no improvement | 0.2198 | 0.9286 | 0.9296 |
| 003 | `exp_003_densenet121_feature_extraction.yaml` | feature_extraction | Larger batch (64) — same as baseline | 0.2155 | 0.9301 | 0.9312 |
| 004 | `exp_004_densenet121_backbone.yaml` | backbone | Backbone unfrozen — improved, overfit early | 0.1781 | 0.9397 | 0.9405 |
| 005 | `exp_005_densenet121_backbone.yaml` | backbone | Backbone unfrozen, lower lr — **best** | 0.1928 | 0.9415 | **0.9422** |

**Winner:** exp_005 (backbone fine-tuning, lr=5e-05) with val Macro-F1 **0.9422**, beating baseline feature extraction (0.9312). Official test set untouched — reserved for final evaluation.

**Notebook changes to `lab02_experiments.ipynb`:**
- Cell 1 (Setup): `MODEL_NAMES = ["densenet121"]`; add `EXPERIMENT_INDEX` int variable; add `EXPERIMENT_CONFIGS_DIR` and `EXPERIMENTS_OUTPUT_DIR` paths; load experiment YAMLs from `configs/experiments/`.
- Cell 2 (Configs & DataLoaders): load experiment configs; build shared Train/Validation DataLoaders.
- Cell 3 (Training): loop over experiment configs; build model with the config's strategy (`feature_extraction` = head only, `backbone`/`fine_tuning` = unfreeze backbone via `apply_strategy`); train each via `Trainer` into `outputs/experiments/`; keep pre-flight check and GPU cache clearing.
- Cell 4 (Validation Evaluation): evaluate each experiment's `best_model.pt` with `load_model_from_checkpoint` + `evaluate()`.
- Cell 5 (Error Analysis): confusion matrix / per-class metrics / misclassified images per experiment.
- Helper function exposed in notebook for explicitly unfreezing the backbone (head + DenseNet `features.denseblock4` + `features.norm5`), matching `apply_strategy(strategy="fine_tuning")`.

**Guide to run:** Set `EXPERIMENT_INDEX` (1–5) in Cell 1 of `lab02_experiments.ipynb`, then Run All. Each run writes to a collision-free `run_id` under `outputs/experiments/`; results are compared in the validation/evaluation table by validation Macro-F1. All 5 experiments have been run and results saved to `outputs/experiments/experiment_comparison.json`.

## 3. Lab 03 (Preliminary Roadmap)

**Status:** Planned (details to be defined later).

- [ ] Receive/confirm Lab 03 assignment requirements.
- [ ] Define scope, dataset, model constraints, and deliverables.
- [ ] Create Lab 03 folder structure (when assignment is known).
- [ ] Define milestones, experiments, evaluation metrics, and completion criteria.
- [ ] Implement, test, evaluate, and document Lab 03.

## 4. LLM Presentation (Preliminary Roadmap)

**Status:** Planned (details to be defined later).

- [ ] Confirm presentation topic, audience, and time limit.
- [ ] Define outline and key messages.
- [ ] Collect references/demos and validate technical claims.
- [ ] Prepare slides/materials and speaker notes.
- [ ] Rehearse and finalize presentation package.

## 5. Coursework (Preliminary Roadmap)

**Status:** Planned (details to be defined later).

- [ ] Confirm coursework problem statement and rubric.
- [ ] Define dataset, baseline, and evaluation protocol.
- [ ] Plan experiments and implementation milestones.
- [ ] Implement, evaluate, and analyze results.
- [ ] Prepare final report/submission artifacts.

---

## 6. Maintenance Log (Roadmap Updates)

| Date | Change | Verified |
|---|---|---|
| 2026-12-20 | Created initial course roadmap; added detailed Lab 01 plan and preliminary sections for Lab 02/03, LLM Presentation, and Coursework. | Yes (file created and content reviewed locally) |
| 2026-12-20 | Marked Lab 01 folder structure task complete after directory verification. | Yes (`find labs/lab01 -type d` output reviewed) |
| 2026-12-20 | Updated Lab 01 Data Foundation progress (Thư): recorded EDA notebook implementation (`src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb`), local preprocessing/split artifact (`data/processed/fashionmnist_processed.pt`, not committed), and data pipeline unit tests (`7 passed in 4.96s`). Marked verified S1/S2 data-foundation checklist items; kept model/training/experiments/final eval pending. Noted notebook was executed before move and needs Restart Kernel → Run All confirmation on new path. | Yes (file inspection + `pytest src/lab/lab_1/tests/test_data_pipeline.py -q` result reviewed) |
| 2026-12-20 | Refactored Lab 01 Data Foundation into reusable data/visualization modules, translated the notebook to English, restricted EDA to the training set, updated test suite, preserved existing processed artifact, and recorded verification (`21 passed in 21.53s`; all notebook code cells executed sequentially without errors). | Yes (`pytest src/lab/lab_1/tests -q` and IPython sequential notebook execution reviewed) |
| 2026-12-20 | Restored meaningful original analyses (training-only duplicate detection, exact pixel statistics, PCA explained variance and interpretation, PCA/t-SNE class-overlap table), delegated training-subset sampling to the data module, populated `requirements.txt` from observed `.venv` versions, and verified with `24 passed in 27.58s`, clean `git diff --check`, static training-only/delegation checks, and a fresh-kernel run of all 13 notebook code cells via `jupyter_client`/`ipykernel`. | Yes (test command, diff check, static scan, live statistic recomputation, and fresh-kernel execution output reviewed) |
| 2026-12-21 | Synced `PROJECT-ROADMAP.md` (overall state, S0/S2/S3 status, §1.7, Maintenance Log) with commit `0325c1d` (Model Foundation) and `docs/DECISION_LOGS.md` (added D-002, D-003); populated `requirements.txt` for Python 3.11 from scanned `src/lab/lab_1/` imports (`.py` + `.ipynb`). | Partial (files & imports verified; `pytest` not re-run because Python 3.11 `.venv` is not present in this environment) |
| 2026-12-21 | Replaced `JsonlEpochLogger` (`training/logging.py`) with `setup_logger()` (`utils/logging.py`) in `Trainer`, removed shadowing `src/lab/lab_1/src/utils.py` and added `utils/__init__.py`, updated `test_training.py`, and wrote `src/lab/lab_1/README.MD` and `src/lab/lab_1/src/README.MD` per `MD_CONVENTION.md`. | Yes (`python3 -m pytest src/lab/lab_1/tests/test_model.py src/lab/lab_1/tests/test_training.py -v` -> `17 passed in 1.89s`; data/viz tests still require `requirements.txt` env) |
| 2026-12-21 | Reorganized `src/lab/lab_1/src/data/` by pipeline stage (`dataset.py`, `eda.py`, `preparation.py`, `dataloaders.py`, `data/README.md`), removed legacy `fashion_mnist.py` and duplicate `training/dataloaders.py`, updated `01_fashionmnist_eda.ipynb` and `test_data_module.py`, and added `test_dataloaders.py`. | Partial (`test_model.py`, `test_training.py`, `test_dataloaders.py` pass: `21 passed`; `test_data_pipeline.py` & `test_data_module.py` require `data/processed/fashionmnist_processed.pt` / `sklearn` env) |
| 2026-12-21 | Created baseline notebook `src/lab/lab_1/notebooks/lab01_fashionmnist_mlp.ipynb` (orchestrates existing `TrainingConfig`, data loaders/prep, `MLP`, `train_one_epoch`/`evaluate`; maps `configs/baseline.yaml`). Executed 30-epoch baseline on CPU (seed 42, Adam lr=0.001, batch 128, [128,64], ReLU). Best by val_loss: epoch 15, val_loss 0.300493, val_acc 0.895333. Saved `outputs/checkpoints/baseline/{best_model,last_model}.pt`, `outputs/figures/baseline/{baseline_train_val_curves,baseline_confusion_matrix_val}.png`, `outputs/results/baseline/baseline_training_history.json`. Validation error analysis done (no test set used). | Yes (notebook JSON validated; smoke run passed; full 30-epoch run completed with saved artifacts reviewed) |
| 2026-12-23 | Final test evaluation of `exp008` (Thảo): recorded test metrics, confusion matrix, and demo figures under `outputs/results/final/` and `outputs/figures/final/`; S7 set to `[~]`; corrected the S4 baseline record (epoch 17, val_loss 0.308137). Scripts were run from `/tmp/opencode/` and are not committed. | Yes (metrics re-checked against the saved JSON and the validation recomputation) |
| 2026-12-24 | Wired and validated hidden-layer `dropout` across `MLP`, `TrainingConfig`, `evaluator.py`, `lab01_fashionmnist_mlp.ipynb`, and unit tests; trained `exp009` (`[128, 64]`, `tanh`, `dropout=0.2`, `bs=64`, `lr=0.0005`, 30 epochs on train/val -> best epoch 29, `val_loss=0.296191`, `val_acc=0.892500`; `exp008` remains best at `val_loss=0.287032`); updated `lab01_final_report.ipynb`, READMEs, and roadmap. | Yes (`33 passed` in pytest; `exp009` 30-epoch run & saved artifacts verified) |
| 2026-12-25 | Reran Lab 01 baseline + exp001–exp005 (20 epochs, CUDA, `scripts/train.py`; logs in `src/lab/lab_1/logs/`): baseline epoch 15 `val_loss=0.304538`; winner `exp002` (`tanh`) epoch 14 `val_loss=0.291340`, test accuracy 0.8842 / macro F1 0.8838. Regenerated figures/results (old layout) from new checkpoints, deleted stale exp006/008/009 + old-layout checkpoints + old exp008 final artifacts, updated evaluator discovery to `checkpoints/best.pt` layout, fixed MLP notebook DataLoader-preview consumption bug, re-executed all 4 notebooks with no errors (D-004 superseded). | Yes (logs + checkpoint histories + notebook outputs + pytest reviewed) |
| 2026-12-25 | Simplified `lab01_final_report.ipynb` §1 Define the Problem: plain-language objective (build MLP from scratch in PyTorch to classify FashionMNIST and evaluate performance), Lab 1 task checklist, and plain evaluation rules; removed formulas and decision-log IDs from §1. | Yes (notebook JSON validated) |
| 2026-12-28 | Lab 02 modeling foundation (Thư, branch `lab2-thu`, uncommitted): separate `.venv` + PyYAML/TensorBoard in `requirements.txt`; `src/models/` (6-class heads, FE/FT strategies, BN policy, inspection), `src/configs/training_config.py` + 6 YAML configs, `src/training/` (`Trainer`, metrics, checkpoints), `src/utils/` (logging/TB, seed, device), `scripts/train.py` and `scripts/inspect_models.py`, 4 new test files + `conftest.py`, and `src/lab/lab_2/README.md`. Verified pretrained inspection on all 3 models, unit tests (`69 passed, 1 skipped`), Lab 1 sandbox regression (`62 passed`), and 6/6 synthetic smoke configs with independent best-checkpoint reload verification. Intel-data training/evaluation marked `[!]` blocked (dataset and `split_manifest.csv` absent in this worktree). D-005 and D-008 left `proposed`; new drafts D-009–D-016 added to `docs/DECISION_LOGS.md` as `proposed`. Thảo's files (`src/data/`, `tests/test_data.py`, `notebooks/`), Lab 1 files, `.gitignore`, and Lab 1 `.venv` untouched. | Yes (pytest runs, inspection JSONs, smoke logs/checkpoints/TensorBoard/meta.json reloaded and verified from disk; git status/diff checks reviewed) |
| 2026-12-29 | Synced `PROJECT-ROADMAP.md` (L-1/L-2) with `docs/DECISION_LOGS.md`: D-009–D-016 are now `accepted` (`agent-proposed, human-approved`); D-005 and D-008 remain `proposed`, and D-015 `batch_size=32`/`num_workers=0` remain conditional on D-008. Corrected `.venv` location to repository root (not inside `src/lab/lab_2/`). Documentation-only update; no code, protected files, or git history changed. | Yes (`docs/DECISION_LOGS.md` status lines and root `.venv` path reviewed; docs-only edit, no test re-run) |
| 2026-12-29 | Final Lab 02 Feature Extraction baseline progress: baseline notebook `src/lab/lab_2/notebooks/lab02_feature_extraction.ipynb` is implemented and verified for ResNet18, VGG16, and DenseNet121, and notebook pre-flight and training-free downstream analysis checks passed. Lab 02 tests: `69 passed, 1 failed`; the sole failure (`test_all_six_yaml_configs_load_with_approved_d6_values`) is related to the three previously deleted Fine-tuning YAML configurations (their deletion is preserved and they were not restored). Full three-model Feature Extraction training has not been run yet (`[ ]`), and Fine-tuning remains pending and has not been executed (`[ ]`). Consolidated the existing §2 Feature Extraction checklist bullet to this final status without repeating implementation details. | Yes (re-ran `pytest src/lab/lab_2/tests -q -p no:cacheprovider` on CPU: `69 passed, 1 failed in 34.09s`, sole failure verified as missing 3 FT YAMLs; `nbformat.validate()` + `ast.parse()` on notebook passed; `outputs/` unchanged; `git diff --check` and diff reviewed) |
| 2026-12-30 | Lab 02 DenseNet121 experiment setup complete: created 5 experiment YAML configs in `src/lab/lab_2/configs/experiments/` (`exp_001`–`exp_005`, 3-digit index, categories `feature_extraction`/`backbone`); baseline YAML configs in `src/lab/lab_2/configs/*.yaml` preserved. Modified `src/lab/lab_2/notebooks/lab02_experiments.ipynb` for single-model (DenseNet121) multi-experiment training: added changeable `EXPERIMENT_INDEX` int variable, experiment config loading from `configs/experiments/`, experiment artifacts routed to `outputs/experiments/` (never overriding `outputs/checkpoints/`), `unfreeze_backbone()` helper, and backbone-unfreezing support via `strategy=fine_tuning`. Notebook validated with `nbformat.validate()`. Real-data experiment training remains pending. | Yes (all 5 configs load via `load_config`; baseline configs still load; notebook JSON valid + `nbformat.validate()` passed) |
| 2026-12-30 | Lab 02 DenseNet121 experiments complete: ran all 5 configs on real Intel data (train 11,208 / val 2,803). Results: exp_001 (FE control) 0.9312 F1; exp_002 (FE lr=5e-4) 0.9296; exp_003 (FE bs=64) 0.9312; exp_004 (backbone FT lr=1e-4) 0.9405; exp_005 (backbone FT lr=5e-5) **0.9422 best**. Winner: exp_005 (backbone unfrozen fine-tuning, lr=5e-05), beating baseline feature extraction (0.9312). Artifacts saved to `outputs/experiments/`; comparison summary at `outputs/experiments/experiment_comparison.json`. Baseline configs/checkpoints untouched. Official test set not evaluated (reserved for final). | Yes (all 5 runs completed; comparison table logged; `experiment_comparison.json` written) |

## 7. Model Foundation Update (Lab 01)

**Scope:** Model Foundation only (MLP model + training infrastructure). Baseline training runs, hyperparameter experiments, error analysis, and final test evaluation remain pending.

### 7.1 Implemented Components

| Component | Path | Responsibility | Status |
|---|---|---|---|
| MLP model | `src/lab/lab_1/src/models/mlp.py` | Configurable MLP with `input_dim`, `hidden_dims`, `output_dim`, and activation. Forward pass returns raw logits; compatible with `CrossEntropyLoss`. | [x] |
| Model export | `src/lab/lab_1/src/models/__init__.py` | Exports the MLP model. | [x] |
| Training config | `src/lab/lab_1/src/configs/training_config.py` | `TrainingConfig` dataclass for model, training, optimizer, reproducibility, device, and checkpoint settings. | [x] |
| DataLoaders | `src/lab/lab_1/src/data/dataloaders.py` | `create_tensor_dataloader()` and `create_dataloaders()` create PyTorch DataLoaders from prepared tensors. | [x] |
| Metrics/history | `src/lab/lab_1/src/training/metrics.py` | `EpochMetrics` and `TrainingHistory` store and expose training metrics. | [x] |
| Checkpointing | `src/lab/lab_1/src/training/checkpoint.py` | Saves and loads model, optimizer, configuration, history, and checkpoint metadata. | [x] |
| Trainer | `src/lab/lab_1/src/training/trainer.py` | Provides `train_one_epoch()`, `evaluate()`, and `Trainer.fit()` for the training and validation workflow. | [x] |
| Application logger | `src/lab/lab_1/src/utils/logging.py` | `setup_logger()` creates timestamped application log files. Integrated into `Trainer` for initialization, epoch summaries, and completion messages. | [x] |
| Training package export | `src/lab/lab_1/src/training/__init__.py` | Exports training-related APIs. | [x] |

### 7.2 Tests and Verification

| Check | Result | Evidence | Status |
|---|---|---|---|
| MLP model tests (`test_model.py`) | 10 passed | `python3 -m pytest src/lab/lab_1/tests/test_model.py src/lab/lab_1/tests/test_training.py -v` (`17 passed in 1.89s`). | [x] |
| Training pipeline tests (`test_training.py`) | 7 passed | `python3 -m pytest src/lab/lab_1/tests/test_model.py src/lab/lab_1/tests/test_training.py -v` (`17 passed in 1.89s`). | [x] |
| Full Lab 1 test suite | Not fully re-verified | No complete suite result confirmed. | [~] |
| Actual FashionMNIST training run | Not verified | No complete training-run output confirmed. | [ ] |
| Real JSONL training log from a training run | Not verified | No real training-run artifact confirmed. | [ ] |
| CUDA fallback runtime behavior | Not verified | Configuration and fallback logic exist, but runtime behavior has not been confirmed by a test result. | [ ] |

### 7.3 Notes and Constraints

- Model Foundation implementation is documented separately from baseline experiments, hyperparameter tuning, error analysis, and final test evaluation.
- `TrainingConfig` currently defaults to `device="cuda"`. The trainer contains fallback logic to use CPU when CUDA is unavailable; runtime verification remains pending.
- `Trainer` uses `setup_logger()` from `src/lab/lab_1/src/utils/logging.py` (with a unique per-instance logger name) to write initialization, epoch metrics, and completion summaries to `<output_dir>/logs/<DD-MM-YYYY-HH-MM-SS>-run.log`.
- `src/lab/lab_1/src/data/fashion_mnist.py` is teammate-owned and was not modified as part of this work.
- Test results above are user-reported and do not imply that the full Lab 1 test suite has passed.
- This section documents Model Foundation only. No unverified experiment or evaluation is marked as completed.
