"""Configuration subpackage for Lab 2."""

from src.lab.lab_2.src.configs.training_config import (
    DEFAULT_LEARNING_RATES,
    SUPPORTED_MODEL_NAMES,
    SUPPORTED_STRATEGIES,
    TrainingConfig,
    load_config,
    save_config,
)

__all__ = [
    "DEFAULT_LEARNING_RATES",
    "SUPPORTED_MODEL_NAMES",
    "SUPPORTED_STRATEGIES",
    "TrainingConfig",
    "load_config",
    "save_config",
]
