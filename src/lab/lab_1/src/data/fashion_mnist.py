"""FashionMNIST data loading, validation, preprocessing, and persistence.

This module contains reusable Lab 1 data-pipeline logic. Exploratory data
analysis (EDA) should be performed by the notebook/visualization layer using
training data only; this module provides data preparation and pipeline
verification utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torchvision import datasets

FASHION_MNIST_NUM_CLASSES = 10
FASHION_MNIST_INPUT_DIM = 784
DEFAULT_RANDOM_SEED = 42
DEFAULT_NORMALIZATION_DESCRIPTION = (
    "pixel / 255.0 (linear scaling, no mean/std learned from data)"
)
FASHION_MNIST_CLASS_MAPPING: dict[int, str] = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}


def get_class_mapping() -> dict[int, str]:
    """Return the canonical FashionMNIST class-index mapping."""

    return dict(FASHION_MNIST_CLASS_MAPPING)


def get_project_root(start_path: str | Path | None = None) -> Path:
    """Resolve the repository root from a starting path.

    The resolution prefers a known Lab 1 notebook marker and falls back to the
    nearest Git repository root, then to the filesystem root/current path.
    """

    start = Path.cwd() if start_path is None else Path(start_path)
    start = start.resolve()
    notebook_marker = Path("src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb")
    legacy_notebook_marker = Path("src/lab/lab_1/fashionmnist_eda.ipynb")

    for candidate in (start, *start.parents):
        if (candidate / notebook_marker).exists() or (candidate / legacy_notebook_marker).exists():
            return candidate
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def resolve_data_directory(project_root: str | Path | None = None) -> Path:
    """Return the repository-level data directory used by Lab 1."""

    root = get_project_root() if project_root is None else Path(project_root).resolve()
    return (root / "data").resolve()


def load_fashion_mnist_datasets(
    data_dir: str | Path | None = None,
    download: bool | None = None,
) -> tuple[datasets.FashionMNIST, datasets.FashionMNIST, Path]:
    """Load official FashionMNIST training and test datasets.

    Args:
        data_dir: Directory where torchvision stores/reads FashionMNIST data.
        download: Whether to download missing raw files. When ``None``, download
            only if the raw FashionMNIST directory is missing.

    Returns:
        A tuple of ``(train_dataset, test_dataset, resolved_data_dir)``.
    """

    resolved_data_dir = (
        resolve_data_directory() if data_dir is None else Path(data_dir).resolve()
    )
    resolved_data_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = resolved_data_dir / "FashionMNIST" / "raw"
    should_download = (not raw_dir.exists()) if download is None else download

    train_dataset = datasets.FashionMNIST(
        root=str(resolved_data_dir),
        train=True,
        download=should_download,
    )
    test_dataset = datasets.FashionMNIST(
        root=str(resolved_data_dir),
        train=False,
        download=should_download,
    )
    return train_dataset, test_dataset, resolved_data_dir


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


def count_duplicate_images(images: torch.Tensor) -> dict[str, int]:
    """Count exact duplicate images in a tensor.

    Duplicate detection uses the flattened pixel representation and compares
    full images only. Near-duplicates are intentionally not detected.
    """

    flattened_images = flatten_images(images)
    total_images = int(flattened_images.shape[0])
    unique_images = int(torch.unique(flattened_images, dim=0).shape[0])
    return {
        "total_images": total_images,
        "unique_images": unique_images,
        "duplicate_images": total_images - unique_images,
    }


def compute_pixel_intensity_statistics(
    images: torch.Tensor | np.ndarray,
    intensity_scale: str = "uint8",
) -> dict[str, Any]:
    """Compute exact pixel-intensity counts, percentages, and quantiles.

    This helper expects raw 0--255 FashionMNIST pixel values. Quantiles are
    computed from non-zero pixels only.
    """

    if intensity_scale != "uint8":
        raise ValueError("Only uint8 intensity_scale is supported.")

    image_array = images.detach().cpu().numpy() if isinstance(images, torch.Tensor) else np.asarray(images)
    pixel_values = image_array.flatten()
    if pixel_values.size == 0:
        raise ValueError("images must contain at least one pixel.")

    total_pixels = int(pixel_values.size)
    zero_pixels = int(np.count_nonzero(pixel_values == 0))
    positive_pixels = int(np.count_nonzero(pixel_values > 0))
    pixels_equal_255 = int(np.count_nonzero(pixel_values == 255))
    nonzero_pixels = pixel_values[pixel_values > 0]
    if nonzero_pixels.size == 0:
        raise ValueError("Cannot compute non-zero quantiles: all pixel values are zero.")

    quantile_values = np.quantile(nonzero_pixels, [0.25, 0.5, 0.75, 0.95])
    return {
        "intensity_scale": intensity_scale,
        "total_pixels": total_pixels,
        "zero_pixels": zero_pixels,
        "zero_pixel_percentage": zero_pixels / total_pixels * 100.0,
        "positive_pixels": positive_pixels,
        "positive_pixel_percentage": positive_pixels / total_pixels * 100.0,
        "pixels_equal_255": pixels_equal_255,
        "pixels_equal_255_percentage": pixels_equal_255 / total_pixels * 100.0,
        "non_zero_quantiles": tuple(float(value) for value in quantile_values),
    }


def sample_stratified_training_subset(
    training_images: torch.Tensor,
    training_labels: torch.Tensor,
    sample_size: int = 5000,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Sample and flatten a stratified subset of the official training set.

    Returns NumPy arrays suitable for PCA/t-SNE fitting while keeping all
    sampling and flattening logic in the reusable data module.
    """

    if len(training_images) != len(training_labels):
        raise ValueError("training_images and training_labels must have the same length.")
    if not 0 < sample_size < len(training_labels):
        raise ValueError("sample_size must be positive and smaller than the training set size.")

    label_array = (
        training_labels.detach().cpu().numpy()
        if isinstance(training_labels, torch.Tensor)
        else np.asarray(training_labels)
    )
    sample_indices, _ = train_test_split(
        np.arange(len(label_array)),
        train_size=sample_size,
        random_state=random_state,
        stratify=label_array,
    )

    image_tensor = (
        training_images if isinstance(training_images, torch.Tensor) else torch.as_tensor(training_images)
    )
    flattened_images = flatten_images(image_tensor)
    index_tensor = torch.as_tensor(sample_indices, dtype=torch.int64)

    return {
        "indices": sample_indices,
        "images": flattened_images[index_tensor].numpy(),
        "labels": label_array[sample_indices],
    }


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
    """Summarize class counts for each split.

    This is a pipeline-verification helper (not an EDA plotting function).
    """

    resolved_mapping = get_class_mapping() if class_mapping is None else dict(class_mapping)
    rows: list[dict[str, Any]] = []
    for class_index, class_name in resolved_mapping.items():
        row: dict[str, Any] = {"class_index": class_index, "class_name": class_name}
        for split_name, labels in labels_by_split.items():
            row[split_name] = int((labels == class_index).sum().item())
        rows.append(row)
    return rows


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
            raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {expected_shape}.")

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
            raise ValueError(f"{name} contains labels outside [0, {FASHION_MNIST_NUM_CLASSES - 1}].")

    check_split_integrity(prepared_data["train_idx"], prepared_data["val_idx"], total_train_samples=60000)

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
        raise ValueError("Train and validation indices do not cover the full training set exactly once.")

    return True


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

    metadata_names = ("class_mapping", "random_state", "normalization", "input_dim", "num_classes")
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
