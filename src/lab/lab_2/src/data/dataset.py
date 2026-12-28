"""Manifest-driven image dataset and DataLoaders for Lab 2.

Files in data/raw/ are never modified or deleted; the manifest selects which
images belong to each split.
"""

from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .preprocessing import build_transforms
from .splitting import class_to_index, read_manifest, rows_for_split, DEFAULT_MANIFEST


class ManifestImageDataset(Dataset):
    def __init__(self, manifest_path: Path, repo_root: Path, split: str, transform=None):
        rows = rows_for_split(read_manifest(manifest_path), split)
        self.samples = [
            (Path(repo_root) / r["path"], class_to_index()[r["label"]]) for r in rows
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_dataloaders(
    repo_root: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    manifest_path = Path(repo_root) / manifest_path
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = ManifestImageDataset(
            manifest_path, repo_root, split, transform=build_transforms(train=(split == "train"))
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
    return loaders
