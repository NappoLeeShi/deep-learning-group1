"""Shared helpers for loading a checkpoint and running predictions."""

from pathlib import Path

import torch

from src.lab.lab_1.src.data.preparation import load_processed_dataset
from src.lab.lab_1.src.models import MLP
from src.lab.lab_1.src.training.checkpoint import load_checkpoint

PROCESSED_DATA_PATH = Path("src/lab/lab_1/.data/processed/fashionmnist_processed.pt")
FIGURE_DIR = Path("src/lab/lab_1/outputs/figures/final")
RESULT_DIR = Path("src/lab/lab_1/outputs/results/final")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt_path: Path, device: torch.device) -> tuple[MLP, dict]:
    """Build an MLP from the config stored in the checkpoint and load its weights."""
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    model = MLP(
        input_dim=cfg["input_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]),
        output_dim=cfg["output_dim"],
        activation=cfg["activation"],
    )
    load_checkpoint(ckpt_path, model=model, device=device)
    model.eval()
    return model, cfg


def load_data() -> dict:
    return load_processed_dataset(PROCESSED_DATA_PATH)


def predict(model: MLP, images: torch.Tensor, device: torch.device, batch_size: int = 256) -> torch.Tensor:
    """Return predicted class indices for a tensor of flattened images."""
    preds = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size].to(device)
            preds.append(model(batch).argmax(dim=1).cpu())
    return torch.cat(preds)
