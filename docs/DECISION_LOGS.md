# DECISION_LOGS.md — Deep Learning Group 1 Decision Log

- **Motivation/Background**: This log records significant architectural and workflow decisions for the Deep Learning course repository so future contributors can understand why the codebase and process are structured as they are.
- **Purpose**: Capture decision provenance, alternatives considered, and verification evidence for Lab 01 and future course work.
- **Overview Pipeline**: Decision identified → entry drafted/recorded → index updated → referenced from roadmap/commits when relevant.
- **Detailed Plan**: §Index lists decisions; §Entries record each accepted/proposed/superseded decision using the repository decision-log convention.
- **References**: [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../.agents/templates/DECISION_LOGS_TEMPLATE.MD), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](./PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T13:45:00+07:00
- **Last Updated**: 2026-12-21T14:12:00+07:00

[STATUS: ACTIVE]

---

## Index

| ID | Title | Decided by | Status |
|---|---|---|---|
| D-001 | Use src/lab/lab_1 as the current Lab 01 working location | human | accepted |
| D-002 | Implement Lab 01 MLP with PyTorch nn.Module, autograd, and raw logit outputs | human | accepted |
| D-003 | Separate Lab 01 model, config, dataloader, and dual-logging/checkpointing modules | human | accepted |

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
