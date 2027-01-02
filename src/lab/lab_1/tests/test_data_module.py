"""Unit tests for reusable FashionMNIST data-preparation functions."""

from typing import Any

import numpy as np
import pytest
import torch

from src.lab.lab_1.src import data as data_pkg
from src.lab.lab_1.src.data.dataset import get_class_mapping
from src.lab.lab_1.src.data.eda import (
    compute_pixel_intensity_statistics,
    count_duplicate_images,
    sample_stratified_training_subset,
)
from src.lab.lab_1.src.data.preparation import (
    check_split_integrity,
    flatten_images,
    normalize_images,
    prepare_fashion_mnist_data,
    processed_dataset_matches,
    save_processed_dataset,
    split_train_validation,
    summarize_split_class_distribution,
    validate_prepared_tensors,
)


def test_normalize_images_scales_to_unit_interval() -> None:
    images = torch.tensor([[[0]], [[128]], [[255]]], dtype=torch.uint8)
    normalized = normalize_images(images)

    assert normalized.dtype == torch.float32
    assert torch.allclose(normalized.flatten(), torch.tensor([0.0, 128 / 255, 1.0]))


def test_flatten_images_produces_784_dimensions() -> None:
    images = torch.zeros((2, 28, 28), dtype=torch.float32)
    flattened = flatten_images(images)

    assert flattened.shape == (2, 784)


def test_count_duplicate_images_detects_exact_duplicates() -> None:
    images = torch.tensor(
        [
            [[0, 1], [2, 3]],
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
        ],
        dtype=torch.uint8,
    )

    summary = count_duplicate_images(images)

    assert summary == {
        "total_images": 3,
        "unique_images": 2,
        "duplicate_images": 1,
    }


def test_compute_pixel_intensity_statistics() -> None:
    images = torch.tensor(
        [
            [[0, 0], [255, 10]],
            [[0, 20], [30, 40]],
        ],
        dtype=torch.uint8,
    )

    statistics = compute_pixel_intensity_statistics(images)

    assert statistics["total_pixels"] == 8
    assert statistics["zero_pixels"] == 3
    assert statistics["positive_pixels"] == 5
    assert statistics["pixels_equal_255"] == 1
    assert round(statistics["zero_pixel_percentage"], 2) == 37.5
    assert round(statistics["positive_pixel_percentage"], 2) == 62.5
    assert round(statistics["pixels_equal_255_percentage"], 2) == 12.5
    assert len(statistics["non_zero_quantiles"]) == 4


def test_sample_stratified_training_subset_is_reproducible() -> None:
    labels = torch.tensor([0] * 500 + [1] * 500, dtype=torch.int64)
    images = torch.zeros((1000, 28, 28), dtype=torch.uint8)

    first = sample_stratified_training_subset(images, labels, sample_size=200)
    second = sample_stratified_training_subset(images, labels, sample_size=200)

    assert first["images"].shape == (200, 784)
    assert first["labels"].shape == (200,)
    assert np.array_equal(first["indices"], second["indices"])
    assert np.array_equal(first["labels"], second["labels"])
    assert int((first["labels"] == 0).sum()) == 100
    assert int((first["labels"] == 1).sum()) == 100


def test_prepare_fashion_mnist_data_preserves_contract() -> None:
    prepared_data = prepare_fashion_mnist_data()

    assert prepared_data["X_train"].shape == (48000, 784)
    assert prepared_data["X_val"].shape == (12000, 784)
    assert prepared_data["X_test"].shape == (10000, 784)
    assert prepared_data["random_state"] == 42
    assert prepared_data["input_dim"] == 784
    assert prepared_data["num_classes"] == 10
    assert prepared_data["X_train"].min() >= 0
    assert prepared_data["X_train"].max() <= 1
    assert prepared_data["y_train"].dtype == torch.int64
    assert prepared_data["X_train"].dtype == torch.float32
    assert validate_prepared_tensors(prepared_data)["metadata_valid"]


def test_split_train_validation_is_stratified_and_reproducible() -> None:
    labels = torch.tensor([0] * 1000 + [1] * 1000, dtype=torch.int64)
    images = torch.arange(2000).reshape(2000, 1, 1).float()

    first = split_train_validation(images, labels, validation_ratio=0.2, random_state=42)
    second = split_train_validation(images, labels, validation_ratio=0.2, random_state=42)

    assert first["X_train"].shape == (1600, 1, 1)
    assert first["X_val"].shape == (400, 1, 1)
    assert torch.equal(first["train_idx"], second["train_idx"])
    assert torch.equal(first["val_idx"], second["val_idx"])
    assert len(set(first["train_idx"].tolist()) & set(first["val_idx"].tolist())) == 0

    for class_index in (0, 1):
        train_count = int((first["y_train"] == class_index).sum().item())
        validation_count = int((first["y_val"] == class_index).sum().item())
        assert train_count == 800
        assert validation_count == 200


def test_check_split_integrity_detects_overlap() -> None:
    train_indices = torch.arange(48000, dtype=torch.int64)
    validation_indices = torch.arange(47999, 59999, dtype=torch.int64)

    try:
        check_split_integrity(train_indices, validation_indices)
    except ValueError as error:
        assert "overlap" in str(error).lower()
    else:
        raise AssertionError("Expected overlapping indices to be rejected.")


def _synthetic_payload() -> dict[str, Any]:
    return {
        "X_train": torch.zeros((2, 784), dtype=torch.float32),
        "y_train": torch.tensor([0, 1], dtype=torch.int64),
        "X_val": torch.ones((1, 784), dtype=torch.float32),
        "y_val": torch.tensor([1], dtype=torch.int64),
        "X_test": torch.ones((1, 784), dtype=torch.float32),
        "y_test": torch.tensor([0], dtype=torch.int64),
        "train_idx": torch.tensor([0, 1], dtype=torch.int64),
        "val_idx": torch.tensor([2], dtype=torch.int64),
        "class_mapping": {0: "A", 1: "B"},
        "random_state": 42,
        "normalization": "test scale",
        "input_dim": 784,
        "num_classes": 2,
    }


def test_save_processed_dataset_preserves_compatible_artifact(tmp_path) -> None:
    path = tmp_path / "processed.pt"
    payload = _synthetic_payload()
    save_processed_dataset(payload, path)
    original_mtime = path.stat().st_mtime_ns

    returned_path = save_processed_dataset(payload, path)

    assert returned_path == path
    assert path.stat().st_mtime_ns == original_mtime


def test_save_processed_dataset_rejects_incompatible_artifact(tmp_path) -> None:
    path = tmp_path / "processed.pt"
    payload = _synthetic_payload()
    save_processed_dataset(payload, path)

    incompatible = _synthetic_payload()
    incompatible["random_state"] = 7

    with pytest.raises(FileExistsError):
        save_processed_dataset(incompatible, path)


def test_processed_dataset_matches_detects_schema_mismatch() -> None:
    payload = _synthetic_payload()
    malformed = dict(payload)
    malformed.pop("val_idx")

    assert processed_dataset_matches(payload, payload)
    assert not processed_dataset_matches(payload, malformed)


def test_summarize_split_class_distribution() -> None:
    labels_by_split: dict[str, Any] = {
        "train": torch.tensor([0, 0, 1], dtype=torch.int64),
        "validation": torch.tensor([1], dtype=torch.int64),
    }
    class_mapping = {0: "Class A", 1: "Class B"}

    rows = summarize_split_class_distribution(labels_by_split, class_mapping)

    assert rows[0] == {
        "class_index": 0,
        "class_name": "Class A",
        "train": 2,
        "validation": 0,
    }
    assert rows[1]["train"] == 1
    assert rows[1]["validation"] == 1


def test_data_package_reexports_stage_symbols() -> None:
    assert data_pkg.get_class_mapping is get_class_mapping
    assert data_pkg.count_duplicate_images is count_duplicate_images
    assert data_pkg.prepare_fashion_mnist_data is prepare_fashion_mnist_data
