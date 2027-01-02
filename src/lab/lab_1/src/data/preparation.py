"""Data preprocessing, stratified splitting, validation, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .dataset import (
    DEFAULT_NORMALIZATION_DESCRIPTION,
    DEFAULT_RANDOM_SEED,
    FASHION_MNIST_INPUT_DIM,
    FASHION_MNIST_NUM_CLASSES,
    get_class_mapping,
    load_fashion_mnist_datasets,
)


def normalize_images(images: torch.Tensor) -> torch.Tensor:
    """Normalize image tensors to float32 in the [0, 1] range."""
    return images.float() / 255.0


def flatten_images(images: torch.Tensor) -> torch.Tensor:
    """Flatten image tensors from ``[N, 28, 28]`` to ``[N, 784]``."""
    if images.ndim != 3:
        raise ValueError(
            f"Expected images with shape [N, 28, 28], got {tuple(images.shape)}."
        )
    return images.reshape(images.shape[0], -1)


def split_train_validation(
    images: torch.Tensor,
    labels: torch.Tensor,
    validation_ratio: float = 0.2,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, torch.Tensor]:
    """Create a stratified train/validation split from the official train set.

    Returns a dictionary containing split tensors and index tensors.
    """
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same number of samples.")

    from sklearn.model_selection import train_test_split

    sample_count = len(images)
    indices = np.arange(sample_count)
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=validation_ratio,
        random_state=random_state,
        stratify=labels.numpy(),
    )

    train_indices_tensor = torch.as_tensor(train_indices, dtype=torch.int64)
    validation_indices_tensor = torch.as_tensor(validation_indices, dtype=torch.int64)

    return {
        "X_train": images[train_indices_tensor],
        "y_train": labels[train_indices_tensor],
        "X_val": images[validation_indices_tensor],
        "y_val": labels[validation_indices_tensor],
        "train_idx": train_indices_tensor,
        "val_idx": validation_indices_tensor,
    }


def summarize_split_class_distribution(
    labels_by_split: Mapping[str, torch.Tensor],
    class_mapping: Mapping[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Summarize class counts for each split (pipeline verification helper)."""
    resolved_mapping = get_class_mapping() if class_mapping is None else dict(class_mapping)
    rows: list[dict[str, Any]] = []
    for class_index, class_name in resolved_mapping.items():
        row: dict[str, Any] = {"class_index": class_index, "class_name": class_name}
        for split_name, labels in labels_by_split.items():
            row[split_name] = int((labels == class_index).sum().item())
        rows.append(row)
    return rows


def check_split_integrity(
    train_indices: torch.Tensor,
    validation_indices: torch.Tensor,
    total_train_samples: int = 60000,
) -> bool:
    """Verify that train/validation indices are disjoint and complete."""
    if train_indices.dtype != torch.int64 or validation_indices.dtype != torch.int64:
        raise TypeError("Split indices must be torch.int64 tensors.")

    train_unique = torch.unique(train_indices)
    validation_unique = torch.unique(validation_indices)

    if train_unique.numel() != train_indices.numel():
        raise ValueError("train_idx contains duplicate indices.")
    if validation_unique.numel() != validation_indices.numel():
        raise ValueError("val_idx contains duplicate indices.")

    if train_indices.numel() != 48000 or validation_indices.numel() != 12000:
        raise ValueError("Split sizes must be 48000 (train) and 12000 (validation).")

    if train_indices.min().item() < 0 or validation_indices.min().item() < 0:
        raise ValueError("Split indices must be non-negative.")
    if train_indices.max().item() >= total_train_samples:
        raise ValueError("train_idx contains out-of-range indices.")
    if validation_indices.max().item() >= total_train_samples:
        raise ValueError("val_idx contains out-of-range indices.")

    overlap = set(train_indices.tolist()) & set(validation_indices.tolist())
    if overlap:
        raise ValueError("Train and validation indices overlap.")

    combined = torch.sort(torch.cat([train_indices, validation_indices])).values
    expected = torch.arange(total_train_samples, dtype=torch.int64)
    if not torch.equal(combined, expected):
        raise ValueError(
            "Train and validation indices do not cover the full training set exactly once."
        )

    return True


def validate_prepared_tensors(prepared_data: Mapping[str, Any]) -> dict[str, bool]:
    """Validate tensor shapes, dtypes, ranges, labels, and split integrity."""
    required_tensor_shapes = {
        "X_train": (48000, FASHION_MNIST_INPUT_DIM),
        "y_train": (48000,),
        "X_val": (12000, FASHION_MNIST_INPUT_DIM),
        "y_val": (12000,),
        "X_test": (10000, FASHION_MNIST_INPUT_DIM),
        "y_test": (10000,),
        "train_idx": (48000,),
        "val_idx": (12000,),
    }
    for name, expected_shape in required_tensor_shapes.items():
        if name not in prepared_data:
            raise KeyError(f"Missing required key: {name}")
        value = prepared_data[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"{name} has shape {tuple(value.shape)}, expected {expected_shape}."
            )

    for name in ("X_train", "X_val", "X_test"):
        tensor = prepared_data[name]
        if tensor.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values.")
        if tensor.min().item() < 0.0 or tensor.max().item() > 1.0:
            raise ValueError(f"{name} must be normalized to [0, 1].")

    for name in ("y_train", "y_val", "y_test", "train_idx", "val_idx"):
        tensor = prepared_data[name]
        if tensor.dtype != torch.int64:
            raise TypeError(f"{name} must have dtype torch.int64.")

    for name in ("y_train", "y_val", "y_test"):
        labels = prepared_data[name]
        if labels.min().item() < 0 or labels.max().item() >= FASHION_MNIST_NUM_CLASSES:
            raise ValueError(
                f"{name} contains labels outside [0, {FASHION_MNIST_NUM_CLASSES - 1}]."
            )

    check_split_integrity(
        prepared_data["train_idx"],
        prepared_data["val_idx"],
        total_train_samples=60000,
    )

    if prepared_data.get("random_state") != DEFAULT_RANDOM_SEED:
        raise ValueError("random_state must be 42.")
    if prepared_data.get("normalization") != DEFAULT_NORMALIZATION_DESCRIPTION:
        raise ValueError("normalization metadata does not match the expected value.")
    if prepared_data.get("input_dim") != FASHION_MNIST_INPUT_DIM:
        raise ValueError("input_dim must be 784.")
    if prepared_data.get("num_classes") != FASHION_MNIST_NUM_CLASSES:
        raise ValueError("num_classes must be 10.")
    if dict(prepared_data.get("class_mapping", {})) != get_class_mapping():
        raise ValueError("class_mapping does not match the canonical FashionMNIST mapping.")

    return {
        "tensor_shapes_valid": True,
        "tensor_dtypes_valid": True,
        "value_ranges_valid": True,
        "labels_valid": True,
        "split_integrity_valid": True,
        "metadata_valid": True,
    }


def prepare_fashion_mnist_data(
    data_dir: str | Path | None = None,
    download: bool | None = None,
    validation_ratio: float = 0.2,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Load, normalize, split, flatten, and package FashionMNIST data.

    The official test set is loaded and preprocessed but is not used for splitting
    or EDA. It is included in the returned payload for final evaluation/pipeline
    verification.
    """
    train_dataset, test_dataset, resolved_data_dir = load_fashion_mnist_datasets(
        data_dir=data_dir,
        download=download,
    )

    train_images = normalize_images(train_dataset.data)
    test_images = normalize_images(test_dataset.data)
    train_labels = train_dataset.targets.long()
    test_labels = test_dataset.targets.long()

    split_data = split_train_validation(
        images=train_images,
        labels=train_labels,
        validation_ratio=validation_ratio,
        random_state=random_state,
    )

    prepared_data: dict[str, Any] = {
        "X_train": flatten_images(split_data["X_train"]),
        "y_train": split_data["y_train"],
        "X_val": flatten_images(split_data["X_val"]),
        "y_val": split_data["y_val"],
        "X_test": flatten_images(test_images),
        "y_test": test_labels,
        "train_idx": split_data["train_idx"],
        "val_idx": split_data["val_idx"],
        "class_mapping": get_class_mapping(),
        "random_state": random_state,
        "normalization": DEFAULT_NORMALIZATION_DESCRIPTION,
        "input_dim": FASHION_MNIST_INPUT_DIM,
        "num_classes": FASHION_MNIST_NUM_CLASSES,
    }

    validate_prepared_tensors(prepared_data)
    prepared_data["data_dir"] = str(resolved_data_dir)
    return prepared_data


def processed_dataset_matches(
    prepared_data: Mapping[str, Any],
    existing_data: Mapping[str, Any],
) -> bool:
    """Check whether an existing artifact is compatible with prepared data."""
    expected_keys = {
        "X_train",
        "y_train",
        "X_val",
        "y_val",
        "X_test",
        "y_test",
        "train_idx",
        "val_idx",
        "class_mapping",
        "random_state",
        "normalization",
        "input_dim",
        "num_classes",
    }
    if set(existing_data) != expected_keys:
        return False

    tensor_names = (
        "X_train",
        "y_train",
        "X_val",
        "y_val",
        "X_test",
        "y_test",
        "train_idx",
        "val_idx",
    )
    for name in tensor_names:
        expected = prepared_data[name]
        actual = existing_data[name]
        if not isinstance(actual, torch.Tensor):
            return False
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            return False
        if not torch.equal(actual, expected):
            return False

    metadata_names = (
        "class_mapping",
        "random_state",
        "normalization",
        "input_dim",
        "num_classes",
    )
    for name in metadata_names:
        if existing_data[name] != prepared_data[name]:
            return False
    return True


def save_processed_dataset(
    prepared_data: Mapping[str, Any],
    output_path: str | Path,
    overwrite: bool = False,
) -> Path:
    """Save the processed dataset dictionary to a ``.pt`` file.

    Existing artifacts are preserved by default when their contents are
    compatible with ``prepared_data``. Incompatible artifacts raise an error
    unless ``overwrite=True`` is explicitly requested.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "X_train": prepared_data["X_train"],
        "y_train": prepared_data["y_train"],
        "X_val": prepared_data["X_val"],
        "y_val": prepared_data["y_val"],
        "X_test": prepared_data["X_test"],
        "y_test": prepared_data["y_test"],
        "train_idx": prepared_data["train_idx"],
        "val_idx": prepared_data["val_idx"],
        "class_mapping": dict(prepared_data["class_mapping"]),
        "random_state": int(prepared_data["random_state"]),
        "normalization": str(prepared_data["normalization"]),
        "input_dim": int(prepared_data["input_dim"]),
        "num_classes": int(prepared_data["num_classes"]),
    }

    if path.exists() and not overwrite:
        existing_data = load_processed_dataset(path)
        if processed_dataset_matches(payload, existing_data):
            return path
        raise FileExistsError(
            f"Refusing to overwrite incompatible processed dataset: {path}"
        )

    torch.save(payload, path)
    return path


def load_processed_dataset(processed_path: str | Path) -> dict[str, Any]:
    """Load a processed FashionMNIST ``.pt`` artifact."""
    path = Path(processed_path)
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError("Processed dataset file must contain a dictionary.")
    return data
