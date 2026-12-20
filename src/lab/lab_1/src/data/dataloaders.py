
"""DataLoader utilities for FashionMNIST MLP training."""

from collections.abc import Mapping
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset


def create_tensor_dataloader(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader from image and label tensors."""

    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor")

    if not isinstance(labels, torch.Tensor):
        raise TypeError("labels must be a torch.Tensor")

    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError("images must have shape (N, 784)")

    if images.dtype != torch.float32:
        raise ValueError("images must have dtype torch.float32")

    if labels.ndim != 1:
        raise ValueError("labels must have shape (N,)")

    if labels.dtype != torch.int64:
        raise ValueError("labels must have dtype torch.int64")

    if len(images) != len(labels):
        raise ValueError("images and labels must have equal lengths")

    if len(images) == 0:
        raise ValueError("Dataset cannot be empty")

    if labels.min().item() < 0 or labels.max().item() > 9:
        raise ValueError("Labels must be between 0 and 9")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    dataset = TensorDataset(images, labels)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator if shuffle else None,
    )


def create_dataloaders(
    prepared_data: Mapping[str, Any],
    *,
    batch_size: int,
    eval_batch_size: int | None = None,
    seed: int = 42,
    num_workers: int = 0,
    include_test: bool = False,
) -> dict[str, DataLoader]:
    """Create train, validation, and optionally test DataLoaders."""

    required_keys = (
        "X_train",
        "y_train",
        "X_val",
        "y_val",
    )

    missing_keys = [
        key for key in required_keys
        if key not in prepared_data
    ]

    if missing_keys:
        raise KeyError(f"Missing data keys: {missing_keys}")

    if eval_batch_size is None:
        eval_batch_size = batch_size

    loaders = {
        "train": create_tensor_dataloader(
            prepared_data["X_train"],
            prepared_data["y_train"],
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            num_workers=num_workers,
        ),
        "val": create_tensor_dataloader(
            prepared_data["X_val"],
            prepared_data["y_val"],
            batch_size=eval_batch_size,
            shuffle=False,
            seed=seed,
            num_workers=num_workers,
        ),
    }

    if include_test:
        test_keys = ("X_test", "y_test")

        missing_test_keys = [
            key for key in test_keys
            if key not in prepared_data
        ]

        if missing_test_keys:
            raise KeyError(
                f"Missing test data keys: {missing_test_keys}"
            )

        loaders["test"] = create_tensor_dataloader(
            prepared_data["X_test"],
            prepared_data["y_test"],
            batch_size=eval_batch_size,
            shuffle=False,
            seed=seed,
            num_workers=num_workers,
        )

    return loaders
