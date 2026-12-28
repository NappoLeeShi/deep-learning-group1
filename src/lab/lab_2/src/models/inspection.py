"""Model inspection summary API (D-10) using only PyTorch built-ins."""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.lab.lab_2.src.configs.training_config import SUPPORTED_MODEL_NAMES
from src.lab.lab_2.src.models.strategies import get_head_module


def _infer_model_name(model: nn.Module) -> str | None:
    meta = getattr(model, "_lab2_meta", None)
    if isinstance(meta, dict) and meta.get("model_name") in SUPPORTED_MODEL_NAMES:
        return meta["model_name"]
    if all(hasattr(model, attr) for attr in ("fc", "layer1", "layer4")):
        return "resnet18"
    if isinstance(getattr(model, "features", None), nn.Sequential) and isinstance(getattr(model, "classifier", None), nn.Sequential):
        return "vgg16"
    if hasattr(getattr(model, "features", None), "denseblock4"):
        return "densenet121"
    return None


def format_model_summary(summary: dict[str, Any]) -> str:
    """Format an inspection summary dictionary as readable terminal text."""
    clf = summary["classifier"]
    lines = [
        "=" * 72,
        f"Model Inspection: {summary['model_name']} ({summary['strategy']})",
        "=" * 72,
        f"Pretrained weights loaded : {summary['pretrained']}",
        f"Input shape               : {tuple(summary['input_shape'])}",
        f"Output shape              : {tuple(summary['output_shape'])}",
        f"Number of classes         : {summary['num_classes']}",
        f"Total parameters          : {summary['total_parameters']:,}",
        f"Trainable parameters      : {summary['trainable_parameters']:,} ({summary['trainable_ratio']:.2%})",
        f"Frozen parameters         : {summary['frozen_parameters']:,}",
        f"BatchNorm modules         : {summary['batchnorm_count']} (in train mode now: {summary['batchnorm_train_mode_count']})",
        f"Classifier head           : {clf['attribute']} -> {clf['repr']}",
        f"Head in_features          : {clf['in_features']}",
        "-" * 72,
        "Top-level modules (name | type | trainable params / total params):",
    ]
    for child in summary["top_level_modules"]:
        lines.append(
            f"  {child['name']:<14} | {child['type']:<22} | "
            f"{child['trainable_parameters']:>12,} / {child['total_parameters']:,}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def save_model_summary(summary: dict[str, Any], save_path: str | Path) -> Path:
    """Explicitly save an inspection summary dictionary to JSON."""
    if not isinstance(summary, dict):
        raise TypeError("summary must be a dict")
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return path


def inspect_model(
    model: nn.Module,
    *,
    model_name: str | None = None,
    input_shape: tuple[int, ...] = (1, 3, 224, 224),
    verbose: bool = True,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a model, print its summary, and optionally save it to JSON.

    Runs a side-effect-free dummy forward pass (eval + no_grad, then restores every
    module's previous training flag and never touches global RNG or BN buffers).

    Args:
        model: Model instance to inspect.
        model_name: Optional explicit name override (inferred otherwise).
        input_shape: Dummy input shape (default ``(1, 3, 224, 224)``).
        verbose: Print summary to terminal when True (default True).
        save_path: Only writes a JSON summary file when explicitly provided.
    """
    resolved_name = model_name or _infer_model_name(model)
    if resolved_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(f"model_name must be one of {SUPPORTED_MODEL_NAMES}, got {resolved_name!r}")

    if len(input_shape) != 4 or input_shape[1] != 3 or any(int(d) <= 0 for d in input_shape):
        raise ValueError(f"input_shape must be (N, 3, H, W) with positive dims, got {input_shape!r}")
    normalized_shape = tuple(int(d) for d in input_shape)

    head = get_head_module(model, resolved_name)
    meta = getattr(model, "_lab2_meta", {})
    strategy = meta.get("strategy", "unknown") if isinstance(meta, dict) else "unknown"
    pretrained = meta.get("pretrained") if isinstance(meta, dict) else None

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_parameters = total_parameters - trainable_parameters

    module_modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        first_param = next(model.parameters())
        generator = torch.Generator(device="cpu").manual_seed(0)
        dummy = torch.randn(*normalized_shape, generator=generator, dtype=torch.float32).to(first_param.device)
        with torch.no_grad():
            logits = model(dummy)
    finally:
        for module, was_training in module_modes.items():
            module.training = was_training

    clf_attribute = {
        "resnet18": "model.fc",
        "vgg16": "model.classifier[6]",
        "densenet121": "model.classifier",
    }[resolved_name]

    bn_modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    top_level_modules = []
    for name, child in model.named_children():
        child_total = sum(p.numel() for p in child.parameters())
        child_trainable = sum(p.numel() for p in child.parameters() if p.requires_grad)
        top_level_modules.append(
            {
                "name": name,
                "type": type(child).__name__,
                "total_parameters": child_total,
                "trainable_parameters": child_trainable,
            }
        )

    summary: dict[str, Any] = {
        "model_name": resolved_name,
        "strategy": strategy,
        "pretrained": bool(pretrained) if pretrained is not None else None,
        "input_shape": list(normalized_shape),
        "output_shape": list(logits.shape),
        "num_classes": int(head.out_features),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": frozen_parameters,
        "trainable_ratio": (trainable_parameters / total_parameters) if total_parameters else 0.0,
        "classifier": {
            "attribute": clf_attribute,
            "type": type(head).__name__,
            "in_features": int(head.in_features),
            "out_features": int(head.out_features),
            "repr": repr(head),
        },
        "batchnorm_count": len(bn_modules),
        "batchnorm_train_mode_count": sum(1 for m in bn_modules if m.training),
        "top_level_modules": top_level_modules,
    }

    if verbose:
        print(format_model_summary(summary))

    if save_path is not None:
        save_model_summary(summary, save_path)

    return summary
