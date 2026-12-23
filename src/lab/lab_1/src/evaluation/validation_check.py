"""Recompute validation metrics for a checkpoint to confirm it loads correctly.

Usage (from repo root):
    python -m src.lab.lab_1.src.evaluation.validation_check <checkpoint_path>
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

from src.lab.lab_1.src.data.dataloaders import create_tensor_dataloader
from src.lab.lab_1.src.training.trainer import evaluate

from .common import get_device, load_data, load_model


def main() -> None:
    ckpt_path = Path(sys.argv[1])
    device = get_device()
    data = load_data()
    model, _ = load_model(ckpt_path, device)

    val_loader = create_tensor_dataloader(
        data["X_val"], data["y_val"], batch_size=256, shuffle=False
    )
    val_loss, val_acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), device=device)

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    print(f"file={ckpt_path}")
    print(f"device={device} | recomputed val_loss={val_loss:.6f} | val_acc={val_acc:.6f}")
    print(f"saved epoch={saved.get('epoch')} | saved val_loss={saved.get('val_loss')}")


if __name__ == "__main__":
    main()
