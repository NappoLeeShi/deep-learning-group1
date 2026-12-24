"""Evaluation and inference utilities for the Lab 1 MLP."""

from .evaluator import (
    discover_saved_runs,
    load_trained_mlp,
    predict,
    predict_probabilities,
    resolve_device,
)

__all__ = [
    "discover_saved_runs",
    "load_trained_mlp",
    "predict",
    "predict_probabilities",
    "resolve_device",
]
