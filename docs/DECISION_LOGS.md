# DECISION_LOGS.md — Deep Learning Group 1 Decision Log

- **Motivation/Background**: This log records significant architectural and workflow decisions for the Deep Learning course repository so future contributors can understand why the codebase and process are structured as they are.
- **Purpose**: Capture decision provenance, alternatives considered, and verification evidence for Lab 01 and future course work.
- **Overview Pipeline**: Decision identified → entry drafted/recorded → index updated → referenced from roadmap/commits when relevant.
- **Detailed Plan**: §Index lists decisions; §Entries record each accepted/proposed/superseded decision using the repository decision-log convention.
- **References**: [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../.agents/templates/DECISION_LOGS_TEMPLATE.MD), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](./PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T13:45:00+07:00
- **Last Updated**: 2026-12-23T00:00:00+07:00

[STATUS: ACTIVE]

---

## Index

| ID | Title | Decided by | Status |
|---|---|---|---|
| D-001 | Use src/lab/lab_1 as the current Lab 01 working location | human | accepted |
| D-002 | Implement Lab 01 MLP with PyTorch nn.Module, autograd, and raw logit outputs | human | accepted |
| D-003 | Separate Lab 01 model, config, dataloader, and dual-logging/checkpointing modules | human | accepted |
| D-004 | Select exp008 as the best model for final test evaluation | human | accepted |
| D-005 | Use macro averaging for Precision, Recall, F1 on the test set | human | proposed |
| D-006 | AI-assisted final evaluation workflow (test set, confusion matrix, demo) | human + AI | pending team verification |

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

### D-004 — Select exp008 as the best model for final test evaluation
- **Status:** accepted
- **When:** 2026-12-23
- **Decided by:** human
- **Trigger:** Final evaluation stage (S7) of the Lab 01 roadmap.
- **Decision:** Use `src/lab/lab_1/outputs/checkpoints/experiments/exp008/best_model.pt` (epoch 17) as the final model. Selection rule: lowest validation `val_loss`.
- **Why:** `exp008` has the lowest validation `val_loss` (0.287032) among the runs in `outputs/results/` (other runs: 0.291954 to 0.310067). Validation accuracy 0.900583, matching `lab01_experiments_report.ipynb` section 6.
- **Rejected:** `baseline/best_model.pt` (val_loss 0.308137); `exp004` (best Shirt-class score only).
- **Touches:** `src/lab/lab_1/outputs/checkpoints/experiments/exp008/`, `src/lab/lab_1/outputs/results/final/exp008_test_metrics.json`, `PROJECT-ROADMAP.md` §S7
- **Evidence:** Validation metrics recomputed from `exp008/best_model.pt` on 2026-12-23: `val_loss=0.287032`, `val_acc=0.900583`.
- **Open issues (do not change this decision):** `outputs/results/experiments/exp002/training_history.json` is identical to `exp001`, and `configs/experiments/exp008.yaml` has `name: "exp006"`. Fix these in the experiments section.
- **Revisit if:** Experiment histories are found to be wrong, or a different selection rule is agreed.

### D-005 — Use macro averaging for Precision, Recall, F1 on the test set
- **Status:** proposed
- **When:** 2026-12-23
- **Decided by:** human
- **Trigger:** Final evaluation needs one averaging rule. `PROJECT-ROADMAP.md` §1.7 recommends macro but leaves it open.
- **Decision:** Report `average="macro"` (unweighted mean over 10 classes). Per-class values are saved in `outputs/results/final/exp008_test_metrics.json`.
- **Why:** The test set has 1,000 images per class, so macro and weighted give the same result. Macro gives each class equal weight when comparing per-class errors.
- **Rejected:** `micro` (equals accuracy for single-label multi-class, adds no information); `weighted` (identical to macro here).
- **Touches:** `outputs/results/final/exp008_test_metrics.json`, `PROJECT-ROADMAP.md` §1.7
- **Evidence:** Per-class `support` values in `exp008_test_metrics.json` (1,000 each).
- **Revisit if:** The team decides to report weighted averages.

### D-006 — Final evaluation workflow with AI assistance
- **Status:** pending team verification
- **When:** 2026-12-22 to 2026-12-23
- **Decided by:** human + AI (`opencode`); the human ran each step and checked the output.
- **Trigger:** Final evaluation stage (S7) of the Lab 01 roadmap.
- **Steps:**
  1. Environment: `.venv` with Python 3.11.18, `requirements.txt` installed (torch 2.6.0+cu124, CUDA available).
  2. Tests: `pytest src/lab/lab_1/tests/` gave 44 passed and 7 errors. The errors came from a missing generated file `src/lab/lab_1/.data/processed/fashionmnist_processed.pt`. After generating it, all 7 passed. Total: 51 passed.
  3. Validation check of `baseline` and `exp008` checkpoints: recomputed metrics match the saved values.
  4. Test evaluation, run once: accuracy 0.8838, precision/recall/F1 (macro) 0.8840 / 0.8838 / 0.8837. The script refuses to overwrite existing results.
  5. Demo figures: first 12 test images (12/12 correct) and first 12 misclassified test images (1,162 errors in total).
- **Decision:** Evaluation scripts are in `src/lab/lab_1/src/evaluation/` (`validation_check.py`, `final_test_evaluation.py`, `demo_samples.py`, `demo_wrong_predictions.py`, shared helpers in `common.py`). Run them from the repo root with `python -m src.lab.lab_1.src.evaluation.<module>`.
- **Why:** Results must be reproducible by the team. The test scripts refuse to overwrite existing results, so the test set is evaluated once per run name.
- **Verification still needed:** Team review of `outputs/results/final/exp008_test_metrics.json`, the confusion matrix and demo figures, and the roadmap S7 entries before commit. Team to confirm D-004 and D-005.
- **Revisit if:** The team asks for a re-run of the test evaluation, or changes the best model.
