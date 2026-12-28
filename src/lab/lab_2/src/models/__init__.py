"""Model factory, strategies, and inspection API for Lab 2."""

from src.lab.lab_2.src.models.inspection import (
    format_model_summary,
    inspect_model,
    save_model_summary,
)
from src.lab.lab_2.src.models.model import build_model, replace_classifier
from src.lab.lab_2.src.models.strategies import (
    apply_batchnorm_policy,
    apply_strategy,
    get_finetune_backbone_modules,
    get_head_module,
)

__all__ = [
    "apply_batchnorm_policy",
    "apply_strategy",
    "build_model",
    "format_model_summary",
    "get_finetune_backbone_modules",
    "get_head_module",
    "inspect_model",
    "replace_classifier",
    "save_model_summary",
]
