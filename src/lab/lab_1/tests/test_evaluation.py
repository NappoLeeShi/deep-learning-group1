"""Unit tests for the refactored Lab 1 evaluation module."""

import json
from pathlib import Path

import pytest
import torch

from src.lab.lab_1.src.configs import TrainingConfig
from src.lab.lab_1.src.evaluation import (
    discover_saved_runs,
    load_trained_mlp,
    predict,
    predict_probabilities,
    resolve_device,
)
from src.lab.lab_1.src.models import MLP
from src.lab.lab_1.src.training.checkpoint import save_checkpoint


def _save_dummy_run(outputs_dir: Path, run_name: str, *, is_baseline: bool) -> Path:
    cfg = TrainingConfig(input_dim=16, hidden_dims=(8, 4), output_dim=3, activation="tanh", epochs=2, batch_size=4)
    model = MLP(cfg.input_dim, cfg.hidden_dims, cfg.output_dim, cfg.activation)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    if is_baseline:
        ckpt_path = outputs_dir / "baseline" / "checkpoints" / "best.pt"
        hist_path = outputs_dir / "results" / "baseline" / "training_history.json"
    else:
        ckpt_path = outputs_dir / "experiments" / run_name / "checkpoints" / "best.pt"
        hist_path = outputs_dir / "results" / "experiments" / run_name / "training_history.json"

    records = [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "train_accuracy": 0.8, "val_accuracy": 0.82}]
    save_checkpoint(ckpt_path, model=model, optimizer=optimizer, config=cfg, epoch=1, history=records, best_metric=0.4, best_epoch=1)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps({"records": records}), encoding="utf-8")
    return ckpt_path


def test_resolve_device_handles_valid_and_invalid_inputs() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type in {"cpu", "cuda"}
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")


def test_load_trained_mlp_and_batched_predictions(tmp_path: Path) -> None:
    ckpt_path = _save_dummy_run(tmp_path, "baseline", is_baseline=True)
    model, saved = load_trained_mlp(ckpt_path, device="cpu")

    assert not model.training
    assert saved["epoch"] == 1
    assert tuple(saved["config"]["hidden_dims"]) == (8, 4)

    inputs = torch.rand(10, 16, dtype=torch.float32)
    probs = predict_probabilities(model, inputs, device="cpu", batch_size=3)
    preds = predict(model, inputs, device="cpu", batch_size=3)

    assert probs.shape == (10, 3)
    assert torch.allclose(probs.sum(dim=1), torch.ones(10), atol=1e-5)
    assert preds.shape == (10,)
    assert torch.equal(preds, probs.argmax(dim=1))


def test_predict_probabilities_rejects_invalid_inputs(tmp_path: Path) -> None:
    ckpt_path = _save_dummy_run(tmp_path, "baseline", is_baseline=True)
    model, _ = load_trained_mlp(ckpt_path, device="cpu")

    with pytest.raises(ValueError, match="2D tensor"):
        predict_probabilities(model, torch.empty(0, 16), device="cpu")

    with pytest.raises(ValueError, match="batch_size"):
        predict_probabilities(model, torch.rand(4, 16), device="cpu", batch_size=0)


def test_discover_saved_runs_orders_baseline_then_experiments(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_saved_runs(tmp_path)

    _save_dummy_run(tmp_path, "exp002", is_baseline=False)
    _save_dummy_run(tmp_path, "baseline", is_baseline=True)
    _save_dummy_run(tmp_path, "exp001", is_baseline=False)

    runs = discover_saved_runs(tmp_path)
    assert [r["run"] for r in runs] == ["baseline", "exp001", "exp002"]
    assert runs[0]["is_baseline"] is True
    assert all(not r["is_baseline"] for r in runs[1:])


def test_load_trained_mlp_restores_dropout_architecture(tmp_path: Path) -> None:
    cfg = TrainingConfig(input_dim=16, hidden_dims=(8, 4), output_dim=3, activation="tanh", dropout=0.2, epochs=1, batch_size=4)
    model = MLP(cfg.input_dim, cfg.hidden_dims, cfg.output_dim, cfg.activation, dropout=cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    ckpt_path = tmp_path / "dropout_best.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        config=cfg,
        epoch=1,
        history=[],
        best_metric=0.4,
        best_epoch=1,
    )

    restored, saved = load_trained_mlp(ckpt_path, device="cpu")
    assert restored.dropout == pytest.approx(0.2)
    assert saved["config"]["dropout"] == pytest.approx(0.2)
    assert sum(isinstance(m, torch.nn.Dropout) for m in restored.network) == 2
