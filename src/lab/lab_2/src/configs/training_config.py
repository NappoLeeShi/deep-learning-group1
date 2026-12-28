"""Training configuration and YAML config loading for Lab 2."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_MODEL_NAMES = ("resnet18", "vgg16", "densenet121")
SUPPORTED_STRATEGIES = ("feature_extraction", "fine_tuning")
SUPPORTED_CHECKPOINT_METRICS = ("val_macro_f1", "val_accuracy", "val_loss")

# Approved per-strategy learning rates (D-6).
DEFAULT_LEARNING_RATES = {
    "feature_extraction": 1e-3,
    "fine_tuning": 1e-4,
}


@dataclass(frozen=True)
class TrainingConfig:
    """Validated hyperparameters for Lab 2 transfer-learning runs."""

    model_name: str
    strategy: str
    num_classes: int = 6
    pretrained: bool = True

    batch_size: int = 32
    epochs: int = 10
    learning_rate: float | None = None
    weight_decay: float = 1e-4
    optimizer_name: str = "adamw"
    early_stopping_patience: int = 3

    seed: int = 42
    device: str = "auto"
    num_workers: int = 0

    checkpoint_metric: str = "val_macro_f1"
    checkpoint_mode: str = "max"

    def __post_init__(self) -> None:
        if self.model_name not in SUPPORTED_MODEL_NAMES:
            raise ValueError(
                f"model_name must be one of {SUPPORTED_MODEL_NAMES}, got {self.model_name!r}"
            )
        if self.strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {SUPPORTED_STRATEGIES}, got {self.strategy!r}"
            )
        if isinstance(self.num_classes, bool) or self.num_classes != 6:
            raise ValueError(f"num_classes must be 6 for Lab 2, got {self.num_classes!r}")
        if not isinstance(self.pretrained, bool):
            raise ValueError("pretrained must be a boolean")

        for name in ("batch_size", "epochs", "early_stopping_patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError(f"num_workers must be a non-negative integer, got {self.num_workers!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")

        learning_rate = self.learning_rate
        if learning_rate is None:
            learning_rate = DEFAULT_LEARNING_RATES[self.strategy]
            object.__setattr__(self, "learning_rate", learning_rate)
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate!r}")
        if isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float)) or self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay!r}")

        if not isinstance(self.optimizer_name, str) or self.optimizer_name.lower() != "adamw":
            raise ValueError(f"optimizer_name must be 'adamw' (D-6), got {self.optimizer_name!r}")
        object.__setattr__(self, "optimizer_name", "adamw")

        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {self.device!r}")
        if self.checkpoint_metric not in SUPPORTED_CHECKPOINT_METRICS:
            raise ValueError(
                f"checkpoint_metric must be one of {SUPPORTED_CHECKPOINT_METRICS}, "
                f"got {self.checkpoint_metric!r}"
            )
        if self.checkpoint_mode not in ("min", "max"):
            raise ValueError(f"checkpoint_mode must be 'min' or 'max', got {self.checkpoint_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable dictionary of all fields."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingConfig":
        """Build a TrainingConfig from a flat mapping of field names."""
        if not isinstance(data, Mapping):
            raise ValueError("TrainingConfig data must be a mapping")
        valid_names = {f.name for f in fields(cls)}
        unknown = set(data) - valid_names
        if unknown:
            raise ValueError(f"Unknown TrainingConfig keys: {sorted(unknown)}")
        return cls(**{k: data[k] for k in data if k in valid_names})


_MODEL_KEY_MAP = {
    "name": "model_name",
    "strategy": "strategy",
    "num_classes": "num_classes",
    "pretrained": "pretrained",
}
_TRAINING_KEY_MAP = {
    "optimizer": "optimizer_name",
    "learning_rate": "learning_rate",
    "weight_decay": "weight_decay",
    "batch_size": "batch_size",
    "epochs": "epochs",
    "early_stopping_patience": "early_stopping_patience",
    "num_workers": "num_workers",
    "seed": "seed",
    "device": "device",
}
_EVALUATION_KEY_MAP = {
    "monitor": "checkpoint_metric",
    "mode": "checkpoint_mode",
}


def _check_section_keys(section_name: str, section: Any, allowed: Mapping[str, str], required: set[str]) -> None:
    if not isinstance(section, Mapping):
        raise ValueError(f"Section '{section_name}' must be a YAML mapping")
    unknown = set(section) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown keys in section '{section_name}': {sorted(unknown)}")
    missing = required - set(section)
    if missing:
        raise ValueError(f"Missing required keys in section '{section_name}': {sorted(missing)}")


def load_config(config_path: str | Path) -> TrainingConfig:
    """Load a Lab 2 YAML config file and validate it into TrainingConfig."""
    path = Path(config_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    allowed_sections = {"model", "training", "evaluation"}
    unknown_sections = set(raw) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Unknown top-level config sections: {sorted(unknown_sections)}")

    _check_section_keys(
        "model",
        raw.get("model"),
        _MODEL_KEY_MAP,
        required={"name", "strategy"},
    )
    _check_section_keys(
        "training",
        raw.get("training"),
        _TRAINING_KEY_MAP,
        required={
            "optimizer",
            "learning_rate",
            "weight_decay",
            "batch_size",
            "epochs",
            "early_stopping_patience",
        },
    )
    if "evaluation" in raw:
        _check_section_keys(
            "evaluation",
            raw["evaluation"],
            _EVALUATION_KEY_MAP,
            required={"monitor", "mode"},
        )

    kwargs: dict[str, Any] = {}
    for section, mapping in (
        ("model", _MODEL_KEY_MAP),
        ("training", _TRAINING_KEY_MAP),
        ("evaluation", _EVALUATION_KEY_MAP),
    ):
        values = raw.get(section) or {}
        for yaml_key, value in values.items():
            kwargs[mapping[yaml_key]] = value

    return TrainingConfig.from_dict(kwargs)


def save_config(config: TrainingConfig, config_path: str | Path) -> Path:
    """Write a TrainingConfig to YAML in the sectioned layout used by load_config."""
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance")
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {
            "name": config.model_name,
            "strategy": config.strategy,
            "num_classes": config.num_classes,
            "pretrained": config.pretrained,
        },
        "training": {
            "optimizer": config.optimizer_name,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "early_stopping_patience": config.early_stopping_patience,
            "num_workers": config.num_workers,
            "seed": config.seed,
            "device": config.device,
        },
        "evaluation": {
            "monitor": config.checkpoint_metric,
            "mode": config.checkpoint_mode,
        },
    }
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return path
