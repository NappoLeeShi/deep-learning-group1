"""Device resolution helper for Lab 2."""

import torch


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', 'cuda', or torch.device to a concrete torch.device."""
    if isinstance(device, torch.device):
        return device
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
