"""Shared fixtures for Lab 2 tests (offline, sequential, tmp_path-only artifacts)."""

import gc
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _cleanup_after_test():
    """Free model/optimizer memory after each test so sequential runs stay RAM-safe."""
    yield
    gc.collect()


@pytest.fixture
def synthetic_loaders() -> tuple[DataLoader, DataLoader]:
    """Small deterministic synthetic train/val loaders (labels 0..5, no test loader)."""
    generator = torch.Generator().manual_seed(123)
    train_x = torch.randn(8, 3, 64, 64, generator=generator)
    train_y = torch.randint(0, 6, (8,), generator=generator)
    val_x = torch.randn(12, 3, 64, 64, generator=generator)
    val_y = torch.randint(0, 6, (12,), generator=generator)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=False)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=4, shuffle=False)
    return train_loader, val_loader
