"""Tests for Lab 2 training CLI script and model inspection CLI script."""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import src.lab.lab_2.scripts.train as train_script
from src.lab.lab_2.scripts.inspect_models import main as inspect_main
from src.lab.lab_2.src.configs.training_config import TrainingConfig, save_config


class _StrictLoaders(dict):
    """Dict that raises immediately if any code accesses loaders['test']."""

    def __getitem__(self, key):
        if key == "test":
            raise AssertionError("Training code attempted to access the test loader!")
        return super().__getitem__(key)


class _ExplodingLoader:
    def __iter__(self):
        raise AssertionError("Test DataLoader was iterated during training!")


def _synthetic_loaders() -> dict:
    g = torch.Generator().manual_seed(11)
    train_x = torch.randn(8, 3, 64, 64, generator=g)
    train_y = torch.randint(0, 6, (8,), generator=g)
    val_x = torch.randn(8, 3, 64, 64, generator=g)
    val_y = torch.randint(0, 6, (8,), generator=g)
    return _StrictLoaders(
        {
            "train": DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=False),
            "val": DataLoader(TensorDataset(val_x, val_y), batch_size=4, shuffle=False),
            "test": _ExplodingLoader(),
        }
    )


def test_train_script_load_config_matches_package_loader():
    repo_config = Path(__file__).resolve().parents[1] / "configs" / "resnet18_feature_extraction.yaml"
    cfg = train_script.load_config(repo_config)
    assert cfg.model_name == "resnet18"
    assert cfg.strategy == "feature_extraction"
    assert cfg.learning_rate == pytest.approx(1e-3)


def test_train_script_cli_runs_on_synthetic_data_without_touching_test(tmp_path, monkeypatch):
    cfg = TrainingConfig(
        model_name="resnet18",
        strategy="feature_extraction",
        pretrained=False,
        epochs=2,
        batch_size=4,
        device="cpu",
    )
    config_path = save_config(cfg, tmp_path / "smoke_config.yaml")

    fake_loaders = _synthetic_loaders()
    monkeypatch.setattr(train_script, "build_dataloaders", lambda **kwargs: fake_loaders)

    output_dir = tmp_path / "outputs"
    exit_code = train_script.main(
        [
            "--config", str(config_path),
            "--output-dir", str(output_dir),
            "--experiment-id", "cli_synthetic",
            "--device", "cpu",
        ]
    )
    assert exit_code == 0

    log_dirs = list((output_dir / "logs").glob("*_cli_synthetic"))
    ckpt_dirs = list((output_dir / "checkpoints").glob("*_cli_synthetic"))
    assert len(log_dirs) == 1 and len(ckpt_dirs) == 1
    log_dir, ckpt_dir = log_dirs[0], ckpt_dirs[0]
    assert log_dir.name == ckpt_dir.name

    assert (log_dir / "train.log").is_file()
    assert (log_dir / "metrics.jsonl").is_file()
    assert list((log_dir / "tensorboard").glob("events.out.tfevents.*"))
    assert (ckpt_dir / "best_model.pt").is_file()
    assert (ckpt_dir / "last_model.pt").is_file()
    assert (ckpt_dir / "meta.json").is_file()

    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == log_dir.name
    assert meta["epoch"] == 2


def test_train_script_cli_never_silently_falls_back_to_unpretrained_on_download_failure(
    tmp_path, monkeypatch
):
    """If pretrained weight init fails, CLI raises explicitly and never retries pretrained=False."""
    cfg = TrainingConfig(
        model_name="vgg16",
        strategy="feature_extraction",
        pretrained=True,
        epochs=1,
        device="cpu",
    )
    config_path = save_config(cfg, tmp_path / "pretrained_config.yaml")
    monkeypatch.setattr(train_script, "build_dataloaders", lambda **kwargs: _synthetic_loaders())

    build_calls: list[bool] = []

    def fake_build_model(model_name, *, num_classes=6, strategy="feature_extraction", pretrained=True):
        build_calls.append(pretrained)
        raise RuntimeError("Simulated network failure downloading VGG16 weights")

    monkeypatch.setattr(train_script, "build_model", fake_build_model)

    with pytest.raises(RuntimeError, match="Failed to initialize model 'vgg16'"):
        train_script.main(["--config", str(config_path), "--output-dir", str(tmp_path / "out")])

    # Exactly one call with pretrained=True; zero silent fallback calls with pretrained=False.
    assert build_calls == [True]


def test_inspect_models_script_offline_saves_to_explicit_dir_only(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_dir = tmp_path / "summaries"
    exit_code = inspect_main(
        [
            "--models", "resnet18",
            "--strategies", "feature_extraction",
            "--no-pretrained",
            "--save-dir", str(save_dir),
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Model Inspection: resnet18" in out

    saved = list(save_dir.glob("*.json"))
    assert len(saved) == 1 and saved[0].name == "resnet18_feature_extraction_summary.json"
    summary = json.loads(saved[0].read_text(encoding="utf-8"))
    assert summary["output_shape"] == [1, 6]
    assert summary["trainable_parameters"] == 3_078
