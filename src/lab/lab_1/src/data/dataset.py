"""Dataset constants, path resolution, and raw FashionMNIST loading."""

from __future__ import annotations

from pathlib import Path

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
    """Resolve the repository root from ``start_path`` or this module's path."""
    start = Path(__file__).resolve() if start_path is None else Path(start_path).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return Path(__file__).resolve().parents[5] if start_path is None else start


def resolve_data_directory(project_root: str | Path | None = None) -> Path:
    """Return the Lab 1 data directory."""
    root = get_project_root() if project_root is None else Path(project_root).resolve()
    return (root / "src" / "lab" / "lab_1" / ".data").resolve()


def is_fashion_mnist_downloaded(data_dir: str | Path) -> bool:
    """Return True if ``FashionMNIST/raw`` and all torchvision resource files exist and are non-empty."""
    raw_dir = Path(data_dir) / datasets.FashionMNIST.__name__ / "raw"
    if not raw_dir.is_dir():
        return False
    expected_files = (
        filename.removesuffix(".gz")
        for filename, _ in datasets.FashionMNIST.resources
    )
    return all(
        (raw_dir / filename).is_file() and (raw_dir / filename).stat().st_size > 0
        for filename in expected_files
    )


def load_fashion_mnist_datasets(
    data_dir: str | Path | None = None,
    download: bool | None = None,
) -> tuple[datasets.FashionMNIST, datasets.FashionMNIST, Path]:
    """Load official FashionMNIST training and test datasets.

    Args:
        data_dir: Directory where torchvision stores/reads FashionMNIST data.
        download: Whether to download missing raw files. When ``None``, skip
            downloading if ``/raw`` and all expected IDX files are
            already present; otherwise download.

    Returns:
        A tuple of ``(train_dataset, test_dataset, resolved_data_dir)``.
    """
    resolved_data_dir = (
        resolve_data_directory() if data_dir is None else Path(data_dir).resolve()
    )
    resolved_data_dir.mkdir(parents=True, exist_ok=True)

    should_download = (
        (not is_fashion_mnist_downloaded(resolved_data_dir))
        if download is None
        else download
    )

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
