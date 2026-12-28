"""Model factory and 6-class classifier replacement for Lab 2 (ResNet18, VGG16, DenseNet121)."""

from typing import Any

import torch.nn as nn
from torchvision import models
from torchvision.models import (
    DenseNet121_Weights,
    ResNet18_Weights,
    VGG16_Weights,
)

from src.lab.lab_2.src.configs.training_config import (
    SUPPORTED_MODEL_NAMES,
    SUPPORTED_STRATEGIES,
)
from src.lab.lab_2.src.models.strategies import apply_strategy

_WEIGHTS_ENUMS = {
    "resnet18": ResNet18_Weights,
    "vgg16": VGG16_Weights,
    "densenet121": DenseNet121_Weights,
}

_CONSTRUCTORS = {
    "resnet18": models.resnet18,
    "vgg16": models.vgg16,
    "densenet121": models.densenet121,
}

_UNSET = object()


def replace_classifier(model: nn.Module, model_name: str, num_classes: int = 6) -> nn.Linear:
    """Replace the 1000-way classifier with an nn.Linear(num_classes) head (D-3).

    - resnet18: model.fc -> nn.Linear(512, num_classes)
    - vgg16: model.classifier[6] -> nn.Linear(4096, num_classes) (other layers untouched)
    - densenet121: model.classifier -> nn.Linear(1024, num_classes)

    No Dropout or Softmax is added; output is raw logits for CrossEntropyLoss.
    """
    if model_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(f"model_name must be one of {SUPPORTED_MODEL_NAMES}, got {model_name!r}")
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError(f"num_classes must be a positive integer, got {num_classes!r}")

    if model_name == "resnet18":
        old_head = getattr(model, "fc", None)
        if not isinstance(old_head, nn.Linear):
            raise ValueError("Expected ResNet18 model with nn.Linear model.fc")
        model.fc = nn.Linear(old_head.in_features, num_classes)
        return model.fc

    if model_name == "vgg16":
        classifier = getattr(model, "classifier", None)
        if not isinstance(classifier, nn.Sequential) or len(classifier) <= 6 or not isinstance(classifier[6], nn.Linear):
            raise ValueError("Expected VGG16 model with nn.Linear at model.classifier[6]")
        old_head = classifier[6]
        model.classifier[6] = nn.Linear(old_head.in_features, num_classes)
        return model.classifier[6]

    old_head = getattr(model, "classifier", None)
    if not isinstance(old_head, nn.Linear):
        raise ValueError("Expected DenseNet121 model with nn.Linear model.classifier")
    model.classifier = nn.Linear(old_head.in_features, num_classes)
    return model.classifier


def build_model(
    model_name: str,
    *,
    num_classes: int = 6,
    strategy: str = "feature_extraction",
    pretrained: bool = True,
    weights: Any = _UNSET,
) -> nn.Module:
    """Build a pretrained (or random-init) backbone, replace head, apply strategy.

    Args:
        model_name: One of ``resnet18``, ``vgg16``, ``densenet121``.
        num_classes: Classifier output size (6 for Intel).
        strategy: ``feature_extraction`` or ``fine_tuning``.
        pretrained: If True and ``weights`` is not explicitly given, loads ImageNet1K_V1.
        weights: Explicit torchvision weights enum or ``None`` to force random init
            (e.g. ``build_model("resnet18", weights=None)`` for offline tests). Passing
            ``weights=None`` overrides ``pretrained=True`` for offline builds.

    Note:
        ``num_classes`` is never passed to the torchvision constructor alongside
        pretrained weights; weights are loaded first, then the classifier replaced.
    """
    if not isinstance(model_name, str):
        raise ValueError(f"model_name must be a string, got {type(model_name).__name__}")
    canonical_name = model_name.strip().lower()
    if canonical_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(f"model_name must be one of {SUPPORTED_MODEL_NAMES}, got {model_name!r}")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"strategy must be one of {SUPPORTED_STRATEGIES}, got {strategy!r}")

    if weights is not _UNSET:
        resolved_weights = weights
    elif pretrained:
        resolved_weights = _WEIGHTS_ENUMS[canonical_name].IMAGENET1K_V1
    else:
        resolved_weights = None

    # Never pass num_classes here: torchvision raises ValueError when combined with weights.
    model = _CONSTRUCTORS[canonical_name](weights=resolved_weights)
    replace_classifier(model, canonical_name, num_classes=num_classes)

    model._lab2_meta = {
        "model_name": canonical_name,
        "pretrained": resolved_weights is not None,
        "weights": str(resolved_weights) if resolved_weights is not None else None,
        "strategy": strategy,
        "num_classes": num_classes,
    }

    apply_strategy(model, canonical_name, strategy)
    return model
