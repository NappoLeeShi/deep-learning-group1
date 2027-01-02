"""Smoke tests for reusable Lab 1 visualization functions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.lab.lab_1.src.utils.visualization import (  # noqa: E402
    compute_image_statistics,
    plot_brightness_distribution,
    plot_class_distribution,
    plot_classwise_statistics,
    plot_contrast_distribution,
    plot_pca_projection,
    plot_pixel_intensity_distribution,
    plot_sample_images,
    plot_sparsity_distribution,
    plot_tsne_projection,
    summarize_classwise_statistics,
)

CLASS_MAPPING = {index: f"Class {index}" for index in range(10)}


def _synthetic_training_data() -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(10, dtype=torch.int64).repeat(10)
    images = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8)
    return images, labels


def test_plot_class_distribution_returns_figure() -> None:
    _, labels = _synthetic_training_data()
    figure = plot_class_distribution(labels, CLASS_MAPPING)
    assert figure.axes[0].get_title().endswith("(Training Set)")
    plt.close(figure)


def test_plot_sample_images_creates_class_grid() -> None:
    images, labels = _synthetic_training_data()
    figure = plot_sample_images(
        images,
        labels,
        CLASS_MAPPING,
        samples_per_class=10,
        random_state=42,
    )
    assert len(figure.axes) == 100
    plt.close(figure)


def test_plot_pixel_intensity_distribution_accepts_uint8_images() -> None:
    images, _ = _synthetic_training_data()
    figure = plot_pixel_intensity_distribution(images, intensity_scale="uint8")
    assert len(figure.axes) == 2
    plt.close(figure)


def test_image_statistics_and_distribution_plots() -> None:
    images, labels = _synthetic_training_data()
    statistics = compute_image_statistics(images)

    assert isinstance(statistics, pd.DataFrame)
    assert list(statistics.columns) == ["brightness", "contrast", "sparsity_percent"]
    assert len(statistics) == len(labels)

    for plot_function, column in (
        (plot_brightness_distribution, "brightness"),
        (plot_contrast_distribution, "contrast"),
        (plot_sparsity_distribution, "sparsity_percent"),
    ):
        figure = plot_function(statistics[column].to_numpy())
        assert figure.axes[0].get_ylabel() == "Number of Images"
        plt.close(figure)

    class_statistics = summarize_classwise_statistics(statistics, labels, CLASS_MAPPING)
    figure = plot_classwise_statistics(class_statistics)
    assert len(figure.axes) == 3
    plt.close(figure)


def test_projection_plots_accept_training_samples() -> None:
    _, labels = _synthetic_training_data()
    projected = np.random.default_rng(42).normal(size=(100, 2))

    pca_figure = plot_pca_projection(
        projected,
        labels,
        CLASS_MAPPING,
        explained_variance=[0.4, 0.3],
    )
    tsne_figure = plot_tsne_projection(projected, labels, CLASS_MAPPING)

    assert "PC1" in pca_figure.axes[0].get_title()
    assert "t-SNE" in tsne_figure.axes[0].get_title()
    plt.close(pca_figure)
    plt.close(tsne_figure)
