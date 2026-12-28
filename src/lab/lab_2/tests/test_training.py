"""Tests for Lab 2 config validation, training loop, metrics, logging, and TensorBoard."""

import inspect
import json
import logging
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import src.lab.lab_2.src.training.trainer as trainer_module
from src.lab.lab_2.src.configs.training_config import (
    TrainingConfig,
    load_config,
    save_config,
)
from src.lab.lab_2.src.training.metrics import compute_macro_classification_metrics
from src.lab.lab_2.src.training.trainer import (
    Trainer,
    evaluate,
    train_model,
)
from src.lab.lab_2.src.utils.logging import close_logger, generate_run_id, setup_logger

LAB_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = LAB_ROOT / "configs"

EXPECTED_CONFIG_MATRIX = {
    "resnet18_feature_extraction.yaml": ("resnet18", "feature_extraction", 1e-3),
    "resnet18_fine_tuning.yaml": ("resnet18", "fine_tuning", 1e-4),
    "vgg16_feature_extraction.yaml": ("vgg16", "feature_extraction", 1e-3),
    "vgg16_fine_tuning.yaml": ("vgg16", "fine_tuning", 1e-4),
    "densenet121_feature_extraction.yaml": ("densenet121", "feature_extraction", 1e-3),
    "densenet121_fine_tuning.yaml": ("densenet121", "fine_tuning", 1e-4),
}


def _make_loader(n: int, image_size: int = 64, batch_size: int = 4) -> DataLoader:
    g = torch.Generator().manual_seed(99)
    x = torch.randn(n, 3, image_size, image_size, generator=g)
    y = torch.randint(0, 6, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def test_all_six_yaml_configs_load_with_approved_d6_values():
    assert CONFIGS_DIR.is_dir()
    found_yaml = {p.name for p in CONFIGS_DIR.glob("*.yaml")}
    assert found_yaml == set(EXPECTED_CONFIG_MATRIX)

    for filename, (model_name, strategy, lr) in EXPECTED_CONFIG_MATRIX.items():
        cfg = load_config(CONFIGS_DIR / filename)
        assert cfg.model_name == model_name
        assert cfg.strategy == strategy
        assert cfg.num_classes == 6
        assert cfg.pretrained is True
        assert cfg.learning_rate == pytest.approx(lr)
        assert cfg.weight_decay == pytest.approx(1e-4)
        assert cfg.optimizer_name == "adamw"
        assert cfg.epochs == 10
        assert cfg.early_stopping_patience == 3
        assert cfg.batch_size == 32
        assert cfg.num_workers == 0
        assert cfg.seed == 42
        assert cfg.checkpoint_metric == "val_macro_f1"
        assert cfg.checkpoint_mode == "max"


def test_training_config_validation_and_roundtrip(tmp_path):
    cfg = TrainingConfig(model_name="resnet18", strategy="feature_extraction")
    assert cfg.learning_rate == pytest.approx(1e-3)
    ft_cfg = TrainingConfig(model_name="resnet18", strategy="fine_tuning")
    assert ft_cfg.learning_rate == pytest.approx(1e-4)

    yaml_path = save_config(cfg, tmp_path / "roundtrip.yaml")
    reloaded = load_config(yaml_path)
    assert reloaded == cfg
    assert load_config(yaml_path).to_dict() == cfg.to_dict()

    bad_kwargs = [
        {"model_name": "mobilenet"},
        {"strategy": "lora"},
        {"num_classes": 10},
        {"epochs": 0},
        {"batch_size": -1},
        {"early_stopping_patience": 0},
        {"learning_rate": 0},
        {"weight_decay": -0.1},
        {"optimizer_name": "sgd"},
        {"checkpoint_metric": "test_loss"},
        {"checkpoint_mode": "median"},
        {"device": "tpu"},
        {"num_workers": -1},
    ]
    for override in bad_kwargs:
        with pytest.raises(ValueError):
            TrainingConfig(**{**cfg.to_dict(), **override})


def test_load_config_rejects_missing_or_malformed_yaml(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    p1 = tmp_path / "bad_section.yaml"
    p1.write_text("model:\n  name: resnet18\n  strategy: feature_extraction\nunknown: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p1)

    p2 = tmp_path / "bad_key.yaml"
    p2.write_text(
        "model:\n  name: resnet18\n  strategy: feature_extraction\n"
        "training:\n  optimizer: adamw\n  learning_rate: 0.001\n  weight_decay: 0.0001\n"
        "  batch_size: 32\n  epochs: 10\n  early_stopping_patience: 3\n  test_every_epoch: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_config(p2)

    p3 = tmp_path / "list_root.yaml"
    p3.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p3)

    # Reject test split metric monitoring (Trainer never touches test).
    with pytest.raises(ValueError):
        TrainingConfig(model_name="resnet18", strategy="feature_extraction", checkpoint_metric="test_macro_f1")


def test_compute_macro_classification_metrics():
    y_true = [0, 1, 2, 3, 4, 5, 0, 1]
    y_pred = [0, 2, 2, 3, 4, 4, 0, 1]  # class 5 never predicted -> recall 0 for class 5
    out = compute_macro_classification_metrics(y_true, y_pred, num_classes=6)
    assert set(out) == {"accuracy", "precision", "recall", "macro_f1"}
    assert out["accuracy"] == pytest.approx(6 / 8)
    for key in out:
        assert 0.0 <= out[key] <= 1.0
    assert out["macro_f1"] < out["accuracy"]  # class 5 recall=0 pulls macro-F1 down

    with pytest.raises(ValueError):
        compute_macro_classification_metrics([], [])


def test_trainer_never_accepts_test_loader_argument(synthetic_loaders, tmp_path):
    train_loader, val_loader = synthetic_loaders
    params = inspect.signature(Trainer.__init__).parameters
    assert "test_loader" not in params

    cfg = TrainingConfig(
        model_name="resnet18", strategy="feature_extraction", pretrained=False, epochs=1
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)
    with pytest.raises(TypeError):
        Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=cfg,
            output_dir=tmp_path,
            test_loader=_make_loader(4),  # type: ignore[call-arg]
        )


def test_trainer_fit_logs_metrics_jsonl_tensorboard_and_closes_resources(
    synthetic_loaders, tmp_path
):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    train_loader, val_loader = synthetic_loaders
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=3,
        batch_size=4,
        early_stopping_patience=3,
        device="cpu",
        seed=7,
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        output_dir=tmp_path,
        experiment_id="resnet18_fe_unit",
    )

    assert trainer.run_id.endswith("_resnet18_fe_unit")
    assert trainer.log_dir.is_relative_to(tmp_path)
    assert trainer.checkpoint_dir.is_relative_to(tmp_path)

    history = trainer.fit()
    assert len(history) == 3
    assert history.best_epoch is not None and history.best_metric is not None

    # Artifacts live under outputs/logs/<run_id> and outputs/checkpoints/<run_id>.
    assert trainer.log_dir == tmp_path / "logs" / trainer.run_id
    assert trainer.checkpoint_dir == tmp_path / "checkpoints" / trainer.run_id

    # train.log content checks.
    log_text = (trainer.log_dir / "train.log").read_text(encoding="utf-8")
    for token in (
        f"run_id={trainer.run_id}",
        "model_name=resnet18",
        "strategy=feature_extraction",
        "seed=7",
        "device=cpu",
        "batch_size=4",
        "learning_rate=",
        "epochs=3",
        "train_samples=8",
        "val_samples=12",
        "Epoch [1/3]",
        "Epoch [3/3]",
        "train_loss=",
        "val_loss=",
        "val_macro_f1=",
        "Training finished",
    ):
        assert token in log_text
    assert "test_loss" not in log_text and "test_acc" not in log_text

    # metrics.jsonl checks.
    lines = (trainer.log_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    expected_keys = {
        "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
        "val_precision", "val_recall", "val_macro_f1", "learning_rate", "elapsed_seconds",
    }
    for idx, line in enumerate(lines, start=1):
        record = json.loads(line)
        assert set(record) == expected_keys
        assert record["epoch"] == idx
        assert 0.0 <= record["val_macro_f1"] <= 1.0

    # TensorBoard event files exist and contain the expected scalar tags.
    tb_files = list(trainer.tensorboard_dir.glob("events.out.tfevents.*"))
    assert len(tb_files) >= 1
    assert all(f.stat().st_size > 0 for f in tb_files)

    acc = EventAccumulator(str(trainer.tensorboard_dir))
    acc.Reload()
    for tag in (
        "Loss/train", "Loss/val", "Accuracy/train", "Accuracy/val",
        "Precision/val", "Recall/val", "MacroF1/val", "LearningRate",
    ):
        events = acc.Scalars(tag)
        assert len(events) == 3, f"missing TB scalar events for {tag}"
        assert [e.step for e in events] == [1, 2, 3]

    # Resources closed in finally (no leaked file handlers or open SummaryWriter).
    assert trainer.logger.handlers == []
    assert trainer.tb_logger is not None and trainer.tb_logger._closed is True


def test_setup_logger_no_duplicate_handlers_and_clean_close(tmp_path):
    run_id = "20261228_120000_unit_logger"
    log_dir = tmp_path / "logs" / run_id
    logger1 = setup_logger(run_id, log_dir)
    logger2 = setup_logger(run_id, log_dir)
    assert logger1 is logger2
    assert logger1.propagate is False

    file_handlers = [h for h in logger1.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1
    stream_only = [
        h for h in logger1.handlers
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    ]
    assert len(stream_only) == 1

    logger1.info("hello once")
    close_logger(logger1)
    assert logger1.handlers == []
    content = (log_dir / "train.log").read_text(encoding="utf-8")
    assert content.count("hello once") == 1


def test_generate_run_id_format_and_collision_suffix(tmp_path):
    from src.lab.lab_2.src.utils.logging import is_valid_run_id

    rid = generate_run_id("resnet18_fe", check_dirs=[tmp_path / "logs"])
    assert is_valid_run_id(rid)

    # Pre-create the exact candidate directory to force a collision suffix.
    (tmp_path / "logs" / rid).mkdir(parents=True)
    import unittest.mock as mock
    from datetime import datetime as real_datetime

    fixed_now = real_datetime.strptime(rid[:15], "%Y%m%d_%H%M%S")
    with mock.patch("src.lab.lab_2.src.utils.logging.datetime") as mock_dt:
        mock_dt.now.return_value = fixed_now
        collision_rid = generate_run_id("resnet18_fe", check_dirs=[tmp_path / "logs"])
    assert collision_rid != rid
    assert collision_rid.startswith(rid + "_")
    assert is_valid_run_id(collision_rid)

    with pytest.raises(ValueError):
        generate_run_id("Invalid Exp Name!")


def test_trainer_closes_writer_and_logger_on_exception(synthetic_loaders, tmp_path, monkeypatch):
    train_loader, val_loader = synthetic_loaders
    cfg = TrainingConfig(
        model_name="resnet18", strategy="feature_extraction", pretrained=False, epochs=2, device="cpu"
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic training crash")

    monkeypatch.setattr(trainer_module, "train_one_epoch", boom)
    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg, output_dir=tmp_path)

    with pytest.raises(RuntimeError, match="synthetic training crash"):
        trainer.fit()

    assert trainer.logger.handlers == []
    assert trainer.tb_logger is not None and trainer.tb_logger._closed is True


def test_early_stopping_triggers_after_patience_non_improving_epochs(
    synthetic_loaders, tmp_path, monkeypatch
):
    train_loader, val_loader = synthetic_loaders
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=10,
        batch_size=4,
        early_stopping_patience=3,
        checkpoint_metric="val_macro_f1",
        checkpoint_mode="max",
        device="cpu",
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)

    constant_metrics = {"loss": 1.5, "accuracy": 0.2, "precision": 0.1, "recall": 0.2, "macro_f1": 0.4}
    monkeypatch.setattr(trainer_module, "evaluate", lambda *a, **k: dict(constant_metrics))

    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg, output_dir=tmp_path)
    history = trainer.fit()

    # Epoch 1 improves (best=None -> 0.4); epochs 2, 3, 4 do not improve -> stop at 1 + patience = 4.
    assert len(history) == 4
    assert history.best_epoch == 1
    assert history.best_metric == pytest.approx(0.4)

    last_ckpt = torch.load(trainer.last_checkpoint_path, map_location="cpu", weights_only=True)
    assert last_ckpt["epoch"] == 4
    best_ckpt = torch.load(trainer.best_checkpoint_path, map_location="cpu", weights_only=True)
    assert best_ckpt["epoch"] == 1

    lines = (trainer.log_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    assert "Early stopping at epoch 4" in (trainer.log_dir / "train.log").read_text(encoding="utf-8")


def test_no_early_stopping_when_validation_macro_f1_improves(
    synthetic_loaders, tmp_path, monkeypatch
):
    train_loader, val_loader = synthetic_loaders
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=4,
        batch_size=4,
        early_stopping_patience=3,
        device="cpu",
    )
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)

    scores = iter([0.2, 0.3, 0.5, 0.45])
    monkeypatch.setattr(
        trainer_module,
        "evaluate",
        lambda *a, **k: {
            "loss": 1.0,
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "macro_f1": next(scores),
        },
    )

    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=cfg, output_dir=tmp_path)
    history = trainer.fit()

    # Epoch 4 has 0.45 (< 0.5) but patience=3 allows 3 non-improving epochs -> runs to max 4 epochs.
    assert len(history) == 4
    assert history.best_epoch == 3
    assert history.best_metric == pytest.approx(0.5)


def test_evaluate_uses_no_grad_and_macro_metrics_and_restores_mode():
    model = trainer_module.build_model("resnet18", strategy="feature_extraction", weights=None)
    try:
        loader = _make_loader(18, image_size=64, batch_size=6)
        model.train()
        grad_flags = []
        handles = []

        def hook(_m, _inp, _out):
            grad_flags.append(torch.is_grad_enabled())

        handles.append(model.register_forward_hook(hook))
        metrics = evaluate(model, loader, torch.nn.CrossEntropyLoss(), device="cpu", num_classes=6)
        for h in handles:
            h.remove()

        assert grad_flags and all(flag is False for flag in grad_flags)
        assert torch.is_grad_enabled() is True
        assert model.training is True
        assert set(metrics) == {"loss", "accuracy", "precision", "recall", "macro_f1"}
        assert metrics["loss"] >= 0
        for key in ("accuracy", "precision", "recall", "macro_f1"):
            assert 0.0 <= metrics[key] <= 1.0
    finally:
        del model


def test_train_model_high_level_api_trains_one_strategy(synthetic_loaders, tmp_path):
    train_loader, val_loader = synthetic_loaders
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=1,
        batch_size=4,
        device="cpu",
    )
    model, history = train_model(
        cfg, train_loader, val_loader, output_dir=tmp_path, experiment_id="api_smoke"
    )
    assert len(history) == 1
    assert model._lab2_meta["strategy"] == "feature_extraction"
    assert list((tmp_path / "logs").glob("*_api_smoke/metrics.jsonl"))
    assert list((tmp_path / "checkpoints").glob("*_api_smoke/best_model.pt"))
