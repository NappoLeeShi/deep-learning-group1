"""Unit tests for Lab 1 PyTorch DataLoader builders."""

import pytest
import torch

from src.lab.lab_1.src.data.dataloaders import (
    create_dataloaders,
    create_tensor_dataloader,
)


def test_create_tensor_dataloader_batches_and_shapes() -> None:
    images = torch.rand(16, 784, dtype=torch.float32)
    labels = torch.randint(0, 10, (16,), dtype=torch.int64)

    loader = create_tensor_dataloader(
        images,
        labels,
        batch_size=4,
        shuffle=False,
    )

    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (4, 784)
    assert batch_labels.shape == (4,)


def test_create_tensor_dataloader_rejects_invalid_inputs() -> None:
    valid_images = torch.rand(8, 784, dtype=torch.float32)
    valid_labels = torch.randint(0, 10, (8,), dtype=torch.int64)

    with pytest.raises(ValueError, match="shape"):
        create_tensor_dataloader(
            torch.rand(8, 28, 28, dtype=torch.float32),
            valid_labels,
            batch_size=4,
            shuffle=False,
        )

    with pytest.raises(ValueError, match="batch_size"):
        create_tensor_dataloader(
            valid_images,
            valid_labels,
            batch_size=0,
            shuffle=False,
        )


def test_create_dataloaders_train_val_and_optional_test() -> None:
    prepared = {
        "X_train": torch.rand(12, 784, dtype=torch.float32),
        "y_train": torch.randint(0, 10, (12,), dtype=torch.int64),
        "X_val": torch.rand(6, 784, dtype=torch.float32),
        "y_val": torch.randint(0, 10, (6,), dtype=torch.int64),
        "X_test": torch.rand(4, 784, dtype=torch.float32),
        "y_test": torch.randint(0, 10, (4,), dtype=torch.int64),
    }

    loaders = create_dataloaders(prepared, batch_size=4, include_test=False)
    assert set(loaders) == {"train", "val"}

    loaders_with_test = create_dataloaders(prepared, batch_size=4, include_test=True)
    assert set(loaders_with_test) == {"train", "val", "test"}


def test_create_dataloaders_raises_on_missing_keys() -> None:
    with pytest.raises(KeyError, match="Missing data keys"):
        create_dataloaders({"X_train": torch.rand(4, 784)}, batch_size=2)
