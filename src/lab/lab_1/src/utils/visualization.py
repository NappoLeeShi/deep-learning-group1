"""Reusable visualizations for Lab 1 FashionMNIST EDA.

All EDA plotting functions in this module accept training data only. Data
preparation and pipeline verification helpers belong in ``src/data``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _to_numpy(images: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert supported tensor inputs to NumPy arrays."""

    if isinstance(images, torch.Tensor):
        return images.detach().cpu().numpy()
    return np.asarray(images)


def _class_label_array(labels: torch.Tensor | np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert labels to a one-dimensional NumPy array."""

    if isinstance(labels, torch.Tensor):
        return labels.detach().cpu().numpy()
    return np.asarray(labels)


def _validate_training_inputs(
    images: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | Sequence[int],
) -> np.ndarray:
    """Validate that the supplied EDA inputs are aligned training arrays."""

    image_array = _to_numpy(images)
    label_array = _class_label_array(labels)
    if image_array.ndim not in (2, 3):
        raise ValueError("Training images must have shape [N, 28, 28] or [N, 784].")
    if label_array.ndim != 1:
        raise ValueError("Training labels must be one-dimensional.")
    if len(image_array) != len(label_array):
        raise ValueError("Training images and labels must have the same length.")
    return label_array


def plot_class_distribution(
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
    title: str = "FashionMNIST Class Distribution (Training Set)",
) -> Figure:
    """Plot the class distribution for the training labels."""

    label_array = _class_label_array(labels)
    counts = [int((label_array == class_index).sum()) for class_index in range(len(class_mapping))]
    class_names = [class_mapping[index] for index in range(len(class_mapping))]

    figure, axes = plt.subplots(figsize=(12, 5))
    axes.bar(class_names, counts, color="steelblue")
    axes.set_title(title)
    axes.set_xlabel("Class")
    axes.set_ylabel("Number of Images")
    axes.tick_params(axis="x", rotation=30)
    axes.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    return figure


def plot_sample_images(
    images: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
    samples_per_class: int = 10,
    random_state: int = 42,
) -> Figure:
    """Plot a grid of random training images grouped by class."""

    label_array = _validate_training_inputs(images, labels)
    image_array = _to_numpy(images)
    rng = np.random.default_rng(random_state)
    number_of_classes = len(class_mapping)

    figure, axes = plt.subplots(
        number_of_classes,
        samples_per_class,
        figsize=(1.5 * samples_per_class, 1.6 * number_of_classes),
    )
    axes_array = np.asarray(axes).reshape(number_of_classes, samples_per_class)

    for class_index in range(number_of_classes):
        class_indices = np.where(label_array == class_index)[0]
        if len(class_indices) < samples_per_class:
            raise ValueError(
                f"Class {class_index} has fewer than {samples_per_class} training images."
            )
        selected_indices = rng.choice(class_indices, size=samples_per_class, replace=False)
        for column, image_index in enumerate(selected_indices):
            image = image_array[image_index]
            if image.ndim != 2:
                image = image.reshape(28, 28)
            axis = axes_array[class_index, column]
            axis.imshow(image, cmap="gray")
            # Hide ticks and frame only; axis("off") would also hide the class ylabel.
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if class_index == 0:
                axes_array[class_index, column].set_title(f"Sample {column + 1}", fontsize=8)
        axes_array[class_index, 0].set_ylabel(
            class_mapping[class_index],
            fontsize=10,
            rotation=0,
            labelpad=55,
            va="center",
        )

    figure.suptitle("Random FashionMNIST Images by Class (Training Set)", fontsize=16)
    figure.tight_layout()
    return figure


def plot_pixel_intensity_distribution(
    images: torch.Tensor | np.ndarray,
    intensity_scale: str = "uint8",
) -> Figure:
    """Plot all-pixel and non-zero-pixel intensity histograms for training images."""

    image_array = _to_numpy(images)
    if intensity_scale not in {"uint8", "normalized"}:
        raise ValueError("intensity_scale must be 'uint8' or 'normalized'.")

    pixel_values = image_array.flatten()
    nonzero_values = pixel_values[pixel_values > 0]
    upper_bound = 255 if intensity_scale == "uint8" else 1.0
    lower_bound = 1 if intensity_scale == "uint8" else 0.0

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(pixel_values, bins=256, range=(0, upper_bound), log=True, color="steelblue")
    axes[0].set_title("All Pixels (Log Scale)")
    axes[0].set_xlabel("Pixel Intensity")
    axes[0].set_ylabel("Frequency (Log Scale)")
    axes[0].grid(alpha=0.3)

    axes[1].hist(
        nonzero_values,
        bins=255,
        range=(lower_bound, upper_bound),
        color="darkorange",
        edgecolor="none",
    )
    axes[1].set_title("Non-zero Pixels")
    axes[1].set_xlabel("Pixel Intensity")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(alpha=0.3)

    figure.suptitle("FashionMNIST Pixel Intensity Distribution (Training Set)")
    figure.tight_layout()
    return figure


def compute_image_statistics(images: torch.Tensor | np.ndarray) -> pd.DataFrame:
    """Compute per-image brightness, contrast, and sparsity."""

    image_tensor = images if isinstance(images, torch.Tensor) else torch.as_tensor(images)
    if image_tensor.ndim != 3:
        raise ValueError("Expected image tensors with shape [N, 28, 28].")

    image_tensor = image_tensor.float()
    statistics = pd.DataFrame(
        {
            "brightness": image_tensor.mean(dim=(1, 2)).numpy(),
            "contrast": image_tensor.std(dim=(1, 2)).numpy(),
            "sparsity_percent": (image_tensor == 0).float().mean(dim=(1, 2)).numpy() * 100.0,
        }
    )
    return statistics


def plot_statistic_distribution(
    values: torch.Tensor | np.ndarray | Sequence[float],
    column_name: str,
    color: str = "steelblue",
) -> Figure:
    """Plot a histogram for one training-derived image statistic."""

    value_array = np.asarray(values)
    figure, axes = plt.subplots(figsize=(10, 5))
    axes.hist(value_array, bins=50, color=color, edgecolor="none")
    axes.set_title(f"{column_name.replace('_', ' ').title()} Distribution (Training Set)")
    axes.set_xlabel(column_name.replace("_", " ").title())
    axes.set_ylabel("Number of Images")
    axes.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def plot_brightness_distribution(brightness: torch.Tensor | np.ndarray) -> Figure:
    """Plot the brightness distribution for training images."""

    return plot_statistic_distribution(brightness, "brightness", color="steelblue")


def plot_contrast_distribution(contrast: torch.Tensor | np.ndarray) -> Figure:
    """Plot the contrast distribution for training images."""

    return plot_statistic_distribution(contrast, "contrast", color="darkorange")


def plot_sparsity_distribution(sparsity_percent: torch.Tensor | np.ndarray) -> Figure:
    """Plot the sparsity distribution for training images."""

    return plot_statistic_distribution(sparsity_percent, "sparsity_percent", color="seagreen")


def summarize_classwise_statistics(
    statistics: pd.DataFrame,
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
) -> pd.DataFrame:
    """Aggregate image statistics by class for training data."""

    label_array = _class_label_array(labels)
    if len(statistics) != len(label_array):
        raise ValueError("statistics and labels must have the same length.")

    rows: list[dict[str, object]] = []
    for class_index, class_name in class_mapping.items():
        mask = label_array == class_index
        rows.append(
            {
                "class_index": class_index,
                "class_name": class_name,
                "brightness": float(statistics.loc[mask, "brightness"].mean()),
                "contrast": float(statistics.loc[mask, "contrast"].mean()),
                "sparsity_percent": float(statistics.loc[mask, "sparsity_percent"].mean()),
            }
        )
    return pd.DataFrame(rows).round(2)


def plot_classwise_statistics(class_statistics: pd.DataFrame) -> Figure:
    """Plot class-wise brightness, contrast, and sparsity."""

    required_columns = {"class_name", "brightness", "contrast", "sparsity_percent"}
    if not required_columns.issubset(class_statistics.columns):
        raise ValueError(
            "class_statistics must include class_name, brightness, contrast, and sparsity_percent."
        )

    figure, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    columns = ("brightness", "contrast", "sparsity_percent")
    colors = ("steelblue", "darkorange", "seagreen")
    for axis, column, color in zip(axes, columns, colors):
        axis.bar(class_statistics["class_name"], class_statistics[column], color=color)
        axis.set_ylabel(column.replace("_", " ").title())
        axis.grid(axis="y", alpha=0.3)
    axes[-1].tick_params(axis="x", rotation=30)
    axes[0].set_title("Class-wise Image Statistics (Training Set)")
    figure.tight_layout()
    return figure


def plot_projection_scatter(
    projected_data: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
    method_name: str,
    explained_variance: Sequence[float] | None = None,
) -> Figure:
    """Plot a 2D PCA/t-SNE projection of training samples."""

    projected_array = _to_numpy(torch.as_tensor(projected_data))
    label_array = _class_label_array(labels)
    if projected_array.ndim != 2 or projected_array.shape[1] != 2:
        raise ValueError("projected_data must have shape [N, 2].")
    if len(projected_array) != len(label_array):
        raise ValueError("projected_data and labels must have the same length.")

    figure, axes = plt.subplots(figsize=(12, 8))
    for class_index, class_name in class_mapping.items():
        mask = label_array == class_index
        axes.scatter(
            projected_array[mask, 0],
            projected_array[mask, 1],
            s=12,
            alpha=0.6,
            label=class_name,
        )
    axes.set_xlabel("Component 1")
    axes.set_ylabel("Component 2")
    title = f"FashionMNIST {method_name} Projection (Training Set)"
    if explained_variance is not None:
        percentage = np.asarray(explained_variance) * 100.0
        title += " — " + ", ".join(f"PC{i + 1}: {value:.2f}%" for i, value in enumerate(percentage))
    axes.set_title(title)
    axes.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    return figure


def plot_pca_projection(
    projected_data: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
    explained_variance: Sequence[float] | None = None,
) -> Figure:
    """Plot a PCA projection computed from training samples."""

    return plot_projection_scatter(
        projected_data,
        labels,
        class_mapping,
        method_name="PCA",
        explained_variance=explained_variance,
    )


def plot_tsne_projection(
    projected_data: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | Sequence[int],
    class_mapping: Mapping[int, str],
) -> Figure:
    """Plot a t-SNE projection computed from training samples."""

    return plot_projection_scatter(
        projected_data,
        labels,
        class_mapping,
        method_name="t-SNE",
    )
