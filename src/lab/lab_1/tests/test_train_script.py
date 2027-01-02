"""Tests for the config-driven Lab 1 training CLI."""

from pathlib import Path

import pytest
import torch
import yaml

from src.lab.lab_1.scripts import train as train_script
import src.lab.lab_1.src.utils.logging as logging_module


@pytest.fixture
def tiny_config(tmp_path):
    config_path = tmp_path / "smoke.yaml"
    config = {
        "experiment": {"name": "smoke_run", "seed": 7},
        "dataset": {"name": "FashionMNIST", "input_dim": 784, "num_classes": 10},
        "model": {
            "name": "MLP",
            "input_dim": 784,
            "hidden_dims": [16, 8],
            "num_classes": 10,
            "activation": "relu",
            "dropout": 0.1,
        },
        "training": {
            "epochs": 2,
            "batch_size": 16,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "weight_decay": 0.0,
        },
        "evaluation": {"metric": "accuracy", "monitor": "val_loss", "mode": "min"},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path, config


def test_load_config_maps_yaml(tiny_config):
    path, _ = tiny_config
    run_name, _, config = train_script.load_config(path)

    assert run_name == "smoke_run"
    assert config.input_dim == 784
    assert config.hidden_dims == (16, 8)
    assert config.output_dim == 10
    assert config.activation == "relu"
    assert config.dropout == 0.1
    assert config.batch_size == 16
    assert config.epochs == 2
    assert config.seed == 7
    assert config.checkpoint_metric == "val_loss"


def test_load_config_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_script.load_config(tmp_path / "missing.yaml")


def test_main_uses_trainer_for_selected_config(tiny_config, monkeypatch, capsys, tmp_path):
    config_path, _ = tiny_config
    torch.manual_seed(0)
    tiny_data = {
        "X_train": torch.rand(32, 784),
        "y_train": torch.randint(0, 10, (32,)),
        "X_val": torch.rand(16, 784),
        "y_val": torch.randint(0, 10, (16,)),
    }
    tmp_outputs = tmp_path / "outputs"
    tmp_logs = tmp_path / "logs"

    monkeypatch.setattr(train_script, "PROCESSED_DATA", config_path.parent / "tiny_data.pt")
    monkeypatch.setattr(train_script, "OUTPUTS_DIR", tmp_outputs)
    monkeypatch.setattr(logging_module, "DEFAULT_LOG_DIR", tmp_logs)
    monkeypatch.setattr(train_script, "load_processed_dataset", lambda _path: tiny_data)

    exit_code = train_script.main(["--config", str(config_path)])
    assert exit_code == 0

    run_dir = tmp_outputs / "experiments" / "smoke_run"
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert not (run_dir / "logs").exists()
    log_files = list(tmp_logs.glob("*-run.log"))
    assert len(log_files) == 1
    assert "Initialized Trainer" in log_files[0].read_text(encoding="utf-8")
    assert "Best epoch:" in capsys.readouterr().out


def test_baseline_config_maps_to_expected_defaults():
    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml"
    run_name, _, config = train_script.load_config(baseline_path)

    assert run_name == "baseline"
    assert config.hidden_dims == (128, 64)
    assert config.batch_size == 128
    assert config.learning_rate == 0.001
