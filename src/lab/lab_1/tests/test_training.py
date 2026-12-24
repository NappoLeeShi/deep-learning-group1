
"""Tests for the MLP training pipeline."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.lab.lab_1.src.models import MLP
from src.lab.lab_1.src.configs.training_config import TrainingConfig
from src.lab.lab_1.src.training.trainer import (
    Trainer,
    evaluate,
    train_one_epoch,
)
from src.lab.lab_1.src.training.checkpoint import load_checkpoint
import src.lab.lab_1.src.utils.logging as logging_module

@pytest.fixture
def synthetic_data():
    """Create a small synthetic FashionMNIST-like dataset."""
    torch.manual_seed(42)

    images = torch.rand(40, 784)
    labels = torch.randint(0, 10, (40,))

    dataset = TensorDataset(images, labels)

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
    )

    return loader


@pytest.fixture
def model():
    """Create a small MLP for testing."""
    return MLP(
        input_dim=784,
        hidden_dims=(16,),
        output_dim=10,
        activation="relu",
    )


@pytest.fixture
def config():
    """Create a short CPU training configuration."""
    return TrainingConfig(
        epochs=3,
        batch_size=8,
        learning_rate=0.001,
        optimizer_name="adam",
        device="cpu",
        log_every_n_epochs=2,
    )


def test_train_one_epoch_updates_parameters(model, synthetic_data):
    """Training should update model parameters."""
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss, accuracy = train_one_epoch(
        model,
        synthetic_data,
        criterion,
        optimizer,
        device=torch.device("cpu"),
    )

    after = list(model.parameters())

    assert loss > 0
    assert 0 <= accuracy <= 1

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_evaluate_does_not_update_parameters(model, synthetic_data):
    """Evaluation should not change model parameters."""
    criterion = torch.nn.CrossEntropyLoss()

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    loss, accuracy = evaluate(
        model,
        synthetic_data,
        criterion,
        device=torch.device("cpu"),
    )

    after = list(model.parameters())

    assert loss > 0
    assert 0 <= accuracy <= 1

    for old, new in zip(before, after):
        assert torch.equal(old, new)


def test_train_one_epoch_rejects_empty_loader(model):
    """Training should reject an empty dataloader."""
    empty_dataset = TensorDataset(
        torch.empty(0, 784),
        torch.empty(0, dtype=torch.long),
    )
    empty_loader = DataLoader(empty_dataset, batch_size=8)

    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()

    with pytest.raises(ValueError, match="empty"):
        train_one_epoch(
            model,
            empty_loader,
            criterion,
            optimizer,
            device=torch.device("cpu"),
        )


def test_evaluate_rejects_empty_loader(model):
    """Evaluation should reject an empty dataloader."""
    empty_dataset = TensorDataset(
        torch.empty(0, 784),
        torch.empty(0, dtype=torch.long),
    )
    empty_loader = DataLoader(empty_dataset, batch_size=8)

    with pytest.raises(ValueError, match="empty"):
        evaluate(
            model,
            empty_loader,
            torch.nn.CrossEntropyLoss(),
            device=torch.device("cpu"),
        )


def test_trainer_fit_creates_outputs(
    model,
    synthetic_data,
    config,
    tmp_path,
):
    """Trainer should train, log metrics, and save checkpoints."""
    trainer = Trainer(
        model=model,
        train_loader=synthetic_data,
        val_loader=synthetic_data,
        config=config,
        output_dir=tmp_path,
    )

    history = trainer.fit()

    assert len(history) == config.epochs
    assert history.best_epoch is not None
    assert history.best_metric is not None

    assert (tmp_path / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()

    log_files = list(logging_module.DEFAULT_LOG_DIR.glob("*-run.log"))
    assert len(log_files) >= 1

    # glob order is unspecified; the Trainer log is the most recently modified file.
    latest_log = max(log_files, key=lambda p: p.stat().st_mtime)
    log_text = latest_log.read_text(encoding="utf-8")
    assert "Initialized Trainer" in log_text
    assert "Epoch [1/3]" in log_text
    assert "Epoch [3/3]" in log_text
    assert "train_loss=" in log_text
    assert "val_loss=" in log_text
    assert "train_acc=" in log_text
    assert "val_acc=" in log_text
    assert "Training completed" in log_text


def test_load_checkpoint_restores_model(
    model,
    synthetic_data,
    config,
    tmp_path,
):
    """A saved checkpoint should restore model parameters."""
    trainer = Trainer(
        model=model,
        train_loader=synthetic_data,
        val_loader=synthetic_data,
        config=config,
        output_dir=tmp_path,
    )

    trainer.fit()

    checkpoint_path = tmp_path / "checkpoints" / "best.pt"

    restored_model = MLP(
        input_dim=784,
        hidden_dims=(16,),
        output_dim=10,
    )

    restored_optimizer = torch.optim.Adam(
        restored_model.parameters(),
        lr=config.learning_rate,
    )

    checkpoint = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        device="cpu",
    )

    assert checkpoint["epoch"] == checkpoint["best_epoch"]

    for original, restored in zip(
        trainer.model.parameters(),
        restored_model.parameters(),
    ):
        assert torch.equal(original, restored)


def test_load_checkpoint_rejects_missing_file(model):
    """Loading a nonexistent checkpoint should raise an error."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            "missing_checkpoint.pt",
            model=model,
        )
