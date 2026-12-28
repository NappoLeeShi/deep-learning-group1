"""Tests for Lab 2 checkpoint save/load, best/last semantics, meta.json, and resume."""

import json
from datetime import datetime

import pytest
import torch
import torch.nn as nn

import src.lab.lab_2.src.models.model as model_module
import src.lab.lab_2.src.training.trainer as trainer_module
from src.lab.lab_2.src.configs.training_config import TrainingConfig
from src.lab.lab_2.src.data.splitting import CLASS_NAMES
from src.lab.lab_2.src.training.checkpoint import (
    REQUIRED_META_KEYS,
    load_checkpoint,
    load_meta,
    load_model_from_checkpoint,
    save_checkpoint,
    validate_meta,
)
from src.lab.lab_2.src.training.trainer import Trainer, build_optimizer


def _make_model_and_config(epochs: int = 1) -> tuple[nn.Module, TrainingConfig]:
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=epochs,
        batch_size=4,
        device="cpu",
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)
    return model, cfg


def test_best_and_last_checkpoint_semantics_and_meta_json(synthetic_loaders, tmp_path, monkeypatch):
    train_loader, val_loader = synthetic_loaders
    model, base_cfg = _make_model_and_config(epochs=5)
    cfg = TrainingConfig.from_dict({**base_cfg.to_dict(), "early_stopping_patience": 3})

    # Macro-F1 sequence peaks at epoch 4 (0.80); epoch 5 (0.40) is the last epoch.
    sequence = iter([0.30, 0.65, 0.50, 0.80, 0.40])
    monkeypatch.setattr(
        trainer_module,
        "evaluate",
        lambda *a, **k: {
            "loss": 1.0,
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "macro_f1": next(sequence),
        },
    )

    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg, output_dir=tmp_path)
    history = trainer.fit()
    assert len(history) == 5 and history.best_epoch == 4

    assert trainer.best_checkpoint_path.name == "best_model.pt"
    assert trainer.last_checkpoint_path.name == "last_model.pt"

    # Direct torch.load with weights_only=True must succeed on both files.
    best_raw = torch.load(trainer.best_checkpoint_path, map_location="cpu", weights_only=True)
    last_raw = torch.load(trainer.last_checkpoint_path, map_location="cpu", weights_only=True)

    assert best_raw["epoch"] == 4
    assert best_raw["best_metric"] == pytest.approx(0.80)
    assert "optimizer_state_dict" not in best_raw  # best_model.pt kept lightweight

    assert last_raw["epoch"] == 5
    assert "optimizer_state_dict" in last_raw  # last_model.pt supports resume
    assert len(last_raw["history"]) == 5

    # Best weights differ from last weights (they come from different epochs).
    assert any(
        not torch.equal(best_raw["model_state_dict"][k], last_raw["model_state_dict"][k])
        for k in best_raw["model_state_dict"]
    )

    meta = json.loads(trainer.meta_path.read_text(encoding="utf-8"))
    for key in REQUIRED_META_KEYS:
        assert key in meta
    assert meta["run_id"] == trainer.run_id
    assert meta["model_name"] == "resnet18"
    assert meta["strategy"] == "feature_extraction"
    assert meta["epoch"] == 5
    assert meta["best_val_metric"] == {"name": "val_macro_f1", "value": pytest.approx(0.80)}
    assert meta["seed"] == cfg.seed
    assert meta["hyperparameters"]["lr"] == pytest.approx(1e-3)
    assert meta["hyperparameters"]["batch_size"] == 4
    assert meta["num_classes"] == 6
    assert meta["class_names"] == list(CLASS_NAMES)
    parsed_created = datetime.fromisoformat(meta["created_at"])
    assert parsed_created.tzinfo is not None


def test_save_and_load_checkpoint_restores_weights_and_optimizer(tmp_path):
    model, cfg = _make_model_and_config()
    optimizer = build_optimizer(model, cfg)
    x = torch.randn(4, 3, 64, 64)
    y = torch.randint(0, 6, (4,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    optimizer.step()

    ckpt_path = tmp_path / "last_model.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        config=cfg,
        epoch=1,
        best_metric=0.42,
        best_epoch=1,
        history=[{"epoch": 1, "train_loss": float(loss.item())}],
    )

    expected_weights = {k: v.clone() for k, v in model.state_dict().items()}

    # Perturb model weights so restoration is a real test.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)

    fresh_model, fresh_cfg = _make_model_and_config()
    fresh_optimizer = build_optimizer(fresh_model, fresh_cfg)
    returned = load_checkpoint(ckpt_path, model=fresh_model, optimizer=fresh_optimizer, device="cpu")

    assert returned["epoch"] == 1
    assert returned["best_metric"] == pytest.approx(0.42)
    for k, v in fresh_model.state_dict().items():
        assert torch.equal(v, expected_weights[k])
    assert len(fresh_optimizer.state_dict()["state"]) == len(optimizer.state_dict()["state"]) > 0


def test_load_checkpoint_explicit_errors(tmp_path):
    model, _ = _make_model_and_config()
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "does_not_exist.pt", model=model)

    bad_path = tmp_path / "bad.pt"
    torch.save({"foo": 1}, bad_path)
    with pytest.raises(ValueError, match="model_state_dict"):
        load_checkpoint(bad_path, model=model)

    mismatch_path = tmp_path / "mismatch.pt"
    torch.save({"model_state_dict": {"fc.weight": torch.zeros(3, 3)}}, mismatch_path)
    with pytest.raises(RuntimeError):
        load_checkpoint(mismatch_path, model=model)

    # Loading optimizer from checkpoint without optimizer state raises explicit error.
    model_only_path = tmp_path / "model_only.pt"
    save_checkpoint(model_only_path, model=model, epoch=1)
    _, cfg = _make_model_and_config()
    opt = build_optimizer(model, cfg)
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        load_checkpoint(model_only_path, model=model, optimizer=opt)


def test_load_model_from_checkpoint_rebuilds_offline_and_loads_best_or_last(
    synthetic_loaders, tmp_path, monkeypatch
):
    train_loader, val_loader = synthetic_loaders
    model, cfg = _make_model_and_config(epochs=2)
    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg, output_dir=tmp_path)
    trainer.fit()

    # Spy on constructor: loading from checkpoint must always request weights=None (offline).
    requested_weights: list = []
    real_ctor = model_module._CONSTRUCTORS["resnet18"]

    def offline_spy(*args, **kwargs):
        requested_weights.append(kwargs.get("weights", "MISSING"))
        return real_ctor(weights=None)

    monkeypatch.setitem(model_module._CONSTRUCTORS, "resnet18", offline_spy)

    loaded_best, meta_best = load_model_from_checkpoint(trainer.checkpoint_dir, device="cpu")
    assert requested_weights == [None]  # never downloads ImageNet weights
    assert loaded_best.training is False
    assert meta_best["model_name"] == "resnet18"

    best_raw = torch.load(trainer.best_checkpoint_path, map_location="cpu", weights_only=True)
    for k, v in loaded_best.state_dict().items():
        assert torch.equal(v, best_raw["model_state_dict"][k])

    # Also supports passing the .pt file path directly and use_last=True.
    loaded_last, _ = load_model_from_checkpoint(
        trainer.checkpoint_dir, device="cpu", use_last=True
    )
    last_raw = torch.load(trainer.last_checkpoint_path, map_location="cpu", weights_only=True)
    for k, v in loaded_last.state_dict().items():
        assert torch.equal(v, last_raw["model_state_dict"][k])

    with pytest.raises(ValueError, match="expected"):
        load_model_from_checkpoint(trainer.checkpoint_dir, expected_model_name="vgg16")


def test_validate_meta_rejects_missing_or_bad_fields(tmp_path):
    with pytest.raises(ValueError, match="missing required keys"):
        validate_meta({"run_id": "x"})

    bad_meta = {
        "run_id": "20261228_120000_test",
        "model_name": "resnet18",
        "strategy": "feature_extraction",
        "epoch": 1,
        "best_val_metric": {"name": "val_macro_f1", "value": 0.5},
        "seed": 42,
        "hyperparameters": {"lr": 1e-3, "batch_size": 32},
        "created_at": "2026-12-28 12:00:00",  # missing timezone offset
    }
    with pytest.raises(ValueError, match="timezone"):
        validate_meta(bad_meta)

    meta_file = tmp_path / "meta.json"
    meta_file.write_text(json.dumps({"run_id": "incomplete"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        load_meta(meta_file)


def test_resume_from_last_model_checkpoint_continues_remaining_epochs(synthetic_loaders, tmp_path):
    train_loader, val_loader = synthetic_loaders
    model1, cfg1 = _make_model_and_config(epochs=2)
    trainer1 = Trainer(model=model1, train_loader=train_loader, val_loader=val_loader, config=cfg1, output_dir=tmp_path)
    trainer1.fit()
    assert len(trainer1.history) == 2

    # New run directory (or explicit resume) with total target epochs = 3.
    model2, base_cfg2 = _make_model_and_config(epochs=3)
    trainer2 = Trainer(model=model2, train_loader=train_loader, val_loader=val_loader, config=base_cfg2, output_dir=tmp_path)
    start_epoch = trainer2.resume_from(trainer1.last_checkpoint_path)
    assert start_epoch == 2
    assert len(trainer2.history.records) == 2

    history2 = trainer2.fit(start_epoch=start_epoch)
    assert [r.epoch for r in history2.records] == [1, 2, 3]
