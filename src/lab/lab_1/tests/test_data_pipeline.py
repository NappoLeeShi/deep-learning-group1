"""Tests for the Lab 1 FashionMNIST processed-data contract."""

from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = PROJECT_ROOT / "src" / "lab" / "lab_1" / ".data" / "processed" / "fashionmnist_processed.pt"

@pytest.fixture(scope="module")
def processed_dataset() -> dict:
    assert DATA_PATH.exists(), f"Processed dataset not found: {DATA_PATH}"
    return torch.load(DATA_PATH, map_location="cpu", weights_only=True)


def test_tensor_shapes(processed_dataset: dict) -> None:
    expected_shapes = {
        "X_train": (48000, 784),
        "y_train": (48000,),
        "X_val": (12000, 784),
        "y_val": (12000,),
        "X_test": (10000, 784),
        "y_test": (10000,),
        "train_idx": (48000,),
        "val_idx": (12000,),
    }

    for name, shape in expected_shapes.items():
        assert name in processed_dataset
        assert tuple(processed_dataset[name].shape) == shape


def test_tensor_dtypes(processed_dataset: dict) -> None:
    for name in ("X_train", "X_val", "X_test"):
        assert processed_dataset[name].dtype == torch.float32

    for name in ("y_train", "y_val", "y_test", "train_idx", "val_idx"):
        assert processed_dataset[name].dtype == torch.int64


def test_input_value_range(processed_dataset: dict) -> None:
    for name in ("X_train", "X_val", "X_test"):
        images = processed_dataset[name]
        assert torch.isfinite(images).all()
        assert images.min() >= 0
        assert images.max() <= 1


def test_labels_are_valid(processed_dataset: dict) -> None:
    for name in ("y_train", "y_val", "y_test"):
        labels = processed_dataset[name]
        assert labels.min() >= 0
        assert labels.max() <= 9


def test_class_mapping(processed_dataset: dict) -> None:
    expected = {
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

    assert processed_dataset["class_mapping"] == expected
    assert processed_dataset["num_classes"] == 10
    assert processed_dataset["input_dim"] == 784


def test_split_indices_have_no_overlap(processed_dataset: dict) -> None:
    train_indices = processed_dataset["train_idx"]
    validation_indices = processed_dataset["val_idx"]

    assert train_indices.unique().numel() == 48000
    assert validation_indices.unique().numel() == 12000

    assert train_indices.min() >= 0
    assert validation_indices.min() >= 0
    assert train_indices.max() < 60000
    assert validation_indices.max() < 60000

    assert len(set(train_indices.tolist()) & set(validation_indices.tolist())) == 0

    all_indices = torch.sort(torch.cat([train_indices, validation_indices])).values
    assert torch.equal(all_indices, torch.arange(60000, dtype=torch.int64))


def test_preprocessing_metadata(processed_dataset: dict) -> None:
    assert processed_dataset["random_state"] == 42
    assert processed_dataset["normalization"] == (
        "pixel / 255.0 (linear scaling, no mean/std learned from data)"
    )
