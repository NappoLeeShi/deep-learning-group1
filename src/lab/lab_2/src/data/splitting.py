"""Read the split manifest written by notebooks/lab02_eda.ipynb (section 5).

Manifest columns: path (relative to repo root), label, split (train|val|test|excluded), status.
"""

import csv
from pathlib import Path

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
DEFAULT_MANIFEST = Path("src/lab/lab_2/data/processed/split_manifest.csv")
VALID_SPLITS = ("train", "val", "test")


def class_to_index() -> dict[str, int]:
    return {name: i for i, name in enumerate(CLASS_NAMES)}


def read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with Path(manifest_path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows_for_split(rows: list[dict[str, str]], split: str) -> list[dict[str, str]]:
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    selected = [r for r in rows if r["split"] == split]
    unknown = {r["label"] for r in selected} - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"unknown labels in manifest: {sorted(unknown)}")
    return selected
