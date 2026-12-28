"""Feature Extraction and Fine-tuning strategies for Lab 2 backbones.

Unfreezing uses direct module references (never loose string-prefix matching),
and BatchNorm behavior follows the approved D-5 policy.
"""

import torch.nn as nn

from src.lab.lab_2.src.configs.training_config import (
    SUPPORTED_MODEL_NAMES,
    SUPPORTED_STRATEGIES,
)


def _validate_names(model_name: str, strategy: str | None = None) -> None:
    if model_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(f"model_name must be one of {SUPPORTED_MODEL_NAMES}, got {model_name!r}")
    if strategy is not None and strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"strategy must be one of {SUPPORTED_STRATEGIES}, got {strategy!r}")


def get_head_module(model: nn.Module, model_name: str) -> nn.Linear:
    """Return the 6-class head module (only this classifier layer trains in FE)."""
    _validate_names(model_name)
    if model_name == "resnet18":
        head = model.fc
    elif model_name == "vgg16":
        if not isinstance(getattr(model, "classifier", None), nn.Sequential) or len(model.classifier) <= 6:
            raise ValueError("Expected VGG16 model with nn.Sequential classifier[0..6]")
        head = model.classifier[6]
    else:  # densenet121
        head = model.classifier

    if not isinstance(head, nn.Linear):
        raise ValueError(f"Expected nn.Linear classifier head for {model_name}, got {type(head).__name__}")
    return head


def get_finetune_backbone_modules(model: nn.Module, model_name: str) -> list[nn.Module]:
    """Return the exact backbone modules fine-tuned in Fine-tuning (D-4)."""
    _validate_names(model_name)
    if model_name == "resnet18":
        if not hasattr(model, "layer4"):
            raise ValueError("Expected ResNet18 model with layer4")
        return [model.layer4]
    if model_name == "vgg16":
        if not isinstance(getattr(model, "features", None), nn.Sequential) or len(model.features) <= 24:
            raise ValueError("Expected VGG16 model with features[24:] present")
        # Direct Sequential slice: indices 24..30 inclusive (never matches features.2/21).
        return list(model.features[24:])

    features = getattr(model, "features", None)
    if features is None or not hasattr(features, "denseblock4") or not hasattr(features, "norm5"):
        raise ValueError("Expected DenseNet121 model with features.denseblock4 and features.norm5")
    # norm5 is part of the fine-tuned block (D-4/D-5).
    return [features.denseblock4, features.norm5]


def apply_batchnorm_policy(model: nn.Module, training: bool = True) -> None:
    """Apply D-5 BatchNorm mode policy.

    In training mode, BatchNorm layers whose own affine parameters are frozen are
    forced into eval mode so running statistics never drift. Only BatchNorm layers
    belonging to unfrozen (trainable) stages stay in train mode. In eval mode all
    BatchNorm layers are in eval mode.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            has_trainable_params = any(p.requires_grad for p in module.parameters(recurse=False))
            if training and has_trainable_params:
                module.train()
            else:
                module.eval()


def apply_strategy(model: nn.Module, model_name: str, strategy: str) -> nn.Module:
    """Freeze/unfreeze parameters in place for Feature Extraction or Fine-tuning.

    - Feature Extraction: only the 6-class head trains; backbone frozen; all BN in eval.
    - Fine-tuning: head plus approved backbone blocks train; frozen BN in eval,
      fine-tuned BN in train (while the model itself is in train mode).

    Rebuild the optimizer after calling this so param_groups only contain trainable params.
    """
    _validate_names(model_name, strategy)
    get_head_module(model, model_name)  # validates architecture matches model_name

    for param in model.parameters():
        param.requires_grad_(False)

    for param in get_head_module(model, model_name).parameters():
        param.requires_grad_(True)

    if strategy == "fine_tuning":
        for module in get_finetune_backbone_modules(model, model_name):
            for param in module.parameters():
                param.requires_grad_(True)

    apply_batchnorm_policy(model, training=model.training)

    meta = getattr(model, "_lab2_meta", None)
    if isinstance(meta, dict):
        meta["strategy"] = strategy

    return model
