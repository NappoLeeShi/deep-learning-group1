"""Data loading, EDA helpers, preparation, and DataLoader utilities for Lab 1."""

from .dataloaders import create_dataloaders, create_tensor_dataloader
from .dataset import (
    DEFAULT_NORMALIZATION_DESCRIPTION,
    DEFAULT_RANDOM_SEED,
    FASHION_MNIST_CLASS_MAPPING,
    FASHION_MNIST_INPUT_DIM,
    FASHION_MNIST_NUM_CLASSES,
    get_class_mapping,
    get_project_root,
    is_fashion_mnist_downloaded,
    load_fashion_mnist_datasets,
    resolve_data_directory,
)
from .eda import (
    compute_pixel_intensity_statistics,
    count_duplicate_images,
    sample_stratified_training_subset,
)
from .preparation import (
    check_split_integrity,
    flatten_images,
    load_processed_dataset,
    normalize_images,
    prepare_fashion_mnist_data,
    processed_dataset_matches,
    save_processed_dataset,
    split_train_validation,
    summarize_split_class_distribution,
    validate_prepared_tensors,
)

__all__ = [
    "DEFAULT_NORMALIZATION_DESCRIPTION",
    "DEFAULT_RANDOM_SEED",
    "FASHION_MNIST_CLASS_MAPPING",
    "FASHION_MNIST_INPUT_DIM",
    "FASHION_MNIST_NUM_CLASSES",
    "check_split_integrity",
    "compute_pixel_intensity_statistics",
    "count_duplicate_images",
    "create_dataloaders",
    "create_tensor_dataloader",
    "flatten_images",
    "get_class_mapping",
    "get_project_root",
    "is_fashion_mnist_downloaded",
    "load_fashion_mnist_datasets",
    "load_processed_dataset",
    "normalize_images",
    "prepare_fashion_mnist_data",
    "processed_dataset_matches",
    "resolve_data_directory",
    "sample_stratified_training_subset",
    "save_processed_dataset",
    "split_train_validation",
    "summarize_split_class_distribution",
    "validate_prepared_tensors",
]
