"""Unit tests for raw FashionMNIST dataset download detection."""

from pathlib import Path

from torchvision import datasets

from src.lab.lab_1.src.data.dataset import (
    get_project_root,
    is_fashion_mnist_downloaded,
    load_fashion_mnist_datasets,
)

EXPECTED_FILES = tuple(
    filename.removesuffix(".gz") for filename, _ in datasets.FashionMNIST.resources
)


def test_is_fashion_mnist_downloaded_false_when_missing_or_incomplete(
    tmp_path: Path,
) -> None:
    assert not is_fashion_mnist_downloaded(tmp_path)

    raw_dir = tmp_path / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True)
    assert not is_fashion_mnist_downloaded(tmp_path)

    # Create only 3 of the 4 expected files.
    for filename in EXPECTED_FILES[:-1]:
        (raw_dir / filename).write_bytes(b"data")
    assert not is_fashion_mnist_downloaded(tmp_path)

    # Create the 4th file, but leave it empty (0 bytes).
    (raw_dir / EXPECTED_FILES[-1]).write_bytes(b"")
    assert not is_fashion_mnist_downloaded(tmp_path)


def test_is_fashion_mnist_downloaded_true_when_all_files_present(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True)

    for filename in EXPECTED_FILES:
        (raw_dir / filename).write_bytes(b"non-empty")

    assert is_fashion_mnist_downloaded(tmp_path)


def test_load_fashion_mnist_datasets_skips_download_when_present(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw_dir = tmp_path / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True)
    for filename in EXPECTED_FILES:
        (raw_dir / filename).write_bytes(b"non-empty")

    download_flags: list[bool] = []

    class FashionMNIST:
        resources = datasets.FashionMNIST.resources

        def __init__(self, root: str, train: bool, download: bool) -> None:
            download_flags.append(download)

    monkeypatch.setattr(
        "src.lab.lab_1.src.data.dataset.datasets.FashionMNIST",
        FashionMNIST,
    )

    _, _, resolved_dir = load_fashion_mnist_datasets(data_dir=tmp_path)

    assert resolved_dir == tmp_path.resolve()
    assert download_flags == [False, False]


def test_load_fashion_mnist_datasets_triggers_download_when_incomplete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw_dir = tmp_path / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True)
    # Only one file exists -> incomplete.
    (raw_dir / EXPECTED_FILES[0]).write_bytes(b"partial")

    download_flags: list[bool] = []

    class FashionMNIST:
        resources = datasets.FashionMNIST.resources

        def __init__(self, root: str, train: bool, download: bool) -> None:
            download_flags.append(download)

    monkeypatch.setattr(
        "src.lab.lab_1.src.data.dataset.datasets.FashionMNIST",
        FashionMNIST,
    )

    load_fashion_mnist_datasets(data_dir=tmp_path)

    assert download_flags == [True, True]


def test_get_project_root_finds_git_root_from_nested_path(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)

    assert get_project_root(nested) == tmp_path.resolve()
    assert (get_project_root() / ".git").exists()
