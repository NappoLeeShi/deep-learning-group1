"""Training-only Exploratory Data Analysis (EDA) helpers for FashionMNIST."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .dataset import DEFAULT_RANDOM_SEED
from .preparation import flatten_images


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

    image_array = (
        images.detach().cpu().numpy()
        if isinstance(images, torch.Tensor)
        else np.asarray(images)
    )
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

    from sklearn.model_selection import train_test_split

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
        training_images
        if isinstance(training_images, torch.Tensor)
        else torch.as_tensor(training_images)
    )
    flattened_images = flatten_images(image_tensor)
    index_tensor = torch.as_tensor(sample_indices, dtype=torch.int64)

    return {
        "indices": sample_indices,
        "images": flattened_images[index_tensor].numpy(),
        "labels": label_array[sample_indices],
    }
