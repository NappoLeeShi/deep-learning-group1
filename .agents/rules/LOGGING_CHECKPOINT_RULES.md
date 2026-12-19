# LOGGING_CHECKPOINT_RULES.md — Training Logs & Model Checkpoint Conventions

- **Motivation/Background**: Deep Learning experiments across labs (`src/lab/lab_<N>/`) and coursework (`src/course-work/`) produce training logs and model weights. Without consistent conventions, it becomes difficult to trace which run produced which weights, reproduce metrics, or resume interrupted training.
- **Purpose**: Define lightweight, practical conventions for structured training logs and model checkpoints with metadata.
- **Overview Pipeline**: Applied whenever implementing training, evaluation, or inference scripts in `src/lab/` or `src/course-work/`.
- **Detailed Plan**: §1 Core Principles; §2 Training Logs; §3 Model Checkpoints; §4 Resuming & Validation; §5 Self-Review Checklist.
- **References**: [`.agents/rules/NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD), [`.agents/rules/AGENT_AI.MD`](AGENT_AI.MD).
- **Created**: 2026-12-01T15:05:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Core Principles](#1-core-principles)
- [2. Training Logs](#2-training-logs)
- [3. Model Checkpoints](#3-model-checkpoints)
- [4. Resuming & Validation](#4-resuming--validation)
- [5. Self-Review Checklist](#5-self-review-checklist)

---

## 1. Core Principles

1. **Every run has a `run_id`**: Tie logs and saved checkpoints to the same `run_id` so metrics and artifacts can always be traced together.
2. **Colocate with the owning unit**: Store lab logs inside `src/lab/lab_<N>/logs/` (and coursework logs inside `src/course-work/logs/` if used).
3. **Never commit large binaries or logs**: Keep `.pt`, `.pth`, `.ckpt`, `.safetensors`, and runtime `.log` files gitignored.
4. **Save configuration alongside weights**: Weights without hyperparameters or preprocessing config are not reproducible.

---

## 2. Training Logs

- Prefer Python's standard `logging` module (or structured JSONL metrics) writing to:
  ```text
  <unit_dir>/logs/<run_id>/train.log
  <unit_dir>/logs/<run_id>/metrics.jsonl
  ```
- Log key run metadata at startup: `run_id`, `seed`, `device`, `model_name`, `batch_size`, `learning_rate`, `epochs`, and dataset split sizes.
- Log per-epoch summaries (epoch, train loss, val loss, primary evaluation metric, elapsed time).

---

## 3. Model Checkpoints

Store checkpoints per run with a companion `meta.json`:

```text
<unit_dir>/checkpoints/<run_id>/
├── best_model.pt          # (or .safetensors)
├── last_model.pt          # optional, for resuming training
└── meta.json              # hyperparameters, epoch, best metric, seed, dataset info
```

### Minimum `meta.json` Fields

```json
{
  "run_id": "20261219_231000_cnn_baseline",
  "model_name": "cnn_baseline",
  "epoch": 12,
  "best_val_metric": {"name": "f1_macro", "value": 0.842},
  "seed": 42,
  "hyperparameters": {
    "lr": 0.001,
    "batch_size": 32
  },
  "created_at": "2026-12-19T23:10:00+07:00"
}
```

---

## 4. Resuming & Validation

- When loading a checkpoint for evaluation or resuming:
  - Verify the model architecture/config in `meta.json` matches the target model.
  - Raise a clear, explicit error if required keys or shapes mismatch rather than failing silently.
- Only include optimizer/scheduler state in `last_model.pt` when training resume is needed; keep `best_model.pt` lightweight for inference/evaluation.

---

## 5. Self-Review Checklist

- [ ] Logs and checkpoints share a consistent `run_id`.
- [ ] Run startup logs record seed, device, and key hyperparameters.
- [ ] Checkpoints include `meta.json` with epoch and validation metric.
- [ ] Large checkpoint binaries and log files are excluded by `.gitignore`.
