"""Tests for Lab 2 data preparation: transforms, manifest parsing, and DataLoaders."""

import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.lab.lab_2.src.data.dataset import ManifestImageDataset, build_dataloaders
from src.lab.lab_2.src.data.preprocessing import IMAGE_SIZE, build_transforms
from src.lab.lab_2.src.data.splitting import CLASS_NAMES, DEFAULT_MANIFEST, read_manifest, rows_for_split

REPO_ROOT = Path(__file__).resolve().parents[4]


def _make_fake_repo(tmp_path: Path) -> Path:
    rows = [
        ("train", "forest", "train_forest.jpg"),
        ("train", "sea", "train_sea.jpg"),
        ("val", "glacier", "val_glacier.jpg"),
        ("test", "street", "test_street.jpg"),
        ("excluded", "mountain", "excluded_mountain.jpg"),
    ]
    manifest_dir = tmp_path / "src/lab/lab_2/data/processed"
    manifest_dir.mkdir(parents=True)
    img_dir = tmp_path / "src/lab/lab_2/data/raw/fake"
    img_dir.mkdir(parents=True)
    with (manifest_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "status"])
        writer.writeheader()
        for split, label, name in rows:
            img_path = img_dir / name
            Image.new("RGB", (150, 120), color=(10, 200, 30)).save(img_path)
            writer.writerow({
                "path": str(img_path.relative_to(tmp_path)),
                "label": label,
                "split": split,
                "status": "candidate" if split != "excluded" else "excluded_label_conflict",
            })
    return tmp_path


def test_eval_transform_outputs_normalized_224_tensor():
    img = Image.new("RGB", (150, 150), color=(128, 128, 128))
    out = build_transforms(train=False)(img)
    assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == torch.float32


def test_train_transform_outputs_224_tensor():
    img = Image.new("RGB", (150, 150), color=(50, 50, 50))
    out = build_transforms(train=True)(img)
    assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)


def test_manifest_rows_filter_by_split(tmp_path):
    repo = _make_fake_repo(tmp_path)
    rows = read_manifest(repo / DEFAULT_MANIFEST)
    assert len(rows_for_split(rows, "train")) == 2
    assert len(rows_for_split(rows, "val")) == 1
    assert len(rows_for_split(rows, "test")) == 1


def test_excluded_rows_never_reach_any_split(tmp_path):
    repo = _make_fake_repo(tmp_path)
    rows = read_manifest(repo / DEFAULT_MANIFEST)
    selected = [r["path"] for s in ("train", "val", "test") for r in rows_for_split(rows, s)]
    assert not any("excluded_mountain" in p for p in selected)


def test_unknown_split_raises(tmp_path):
    repo = _make_fake_repo(tmp_path)
    with pytest.raises(ValueError):
        rows_for_split(read_manifest(repo / DEFAULT_MANIFEST), "excluded")


def test_dataset_returns_rgb_tensor_and_label_index(tmp_path):
    repo = _make_fake_repo(tmp_path)
    ds = ManifestImageDataset(repo / DEFAULT_MANIFEST, repo, "train", transform=build_transforms(False))
    assert len(ds) == 2
    x, y = ds[0]
    assert x.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert y in {CLASS_NAMES.index("forest"), CLASS_NAMES.index("sea")}


def test_dataloaders_shuffle_only_train(tmp_path):
    repo = _make_fake_repo(tmp_path)
    loaders = build_dataloaders(repo, manifest_path=DEFAULT_MANIFEST, batch_size=32)
    assert loaders["train"].batch_size == 32
    assert type(loaders["train"].sampler).__name__ == "RandomSampler"
    assert type(loaders["val"].sampler).__name__ == "SequentialSampler"
    assert type(loaders["test"].sampler).__name__ == "SequentialSampler"


def test_real_manifest_split_sizes_match_notebook():
    manifest = REPO_ROOT / DEFAULT_MANIFEST
    if not manifest.exists():
        pytest.skip("split_manifest.csv not generated; run notebooks/lab02_eda.ipynb section 5")
    rows = read_manifest(manifest)
    assert len(rows_for_split(rows, "train")) == 11208
    assert len(rows_for_split(rows, "val")) == 2803
    assert len(rows_for_split(rows, "test")) == 3000
