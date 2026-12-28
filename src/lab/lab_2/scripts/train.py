"""Train one Lab 2 model/strategy from a YAML config (train/val only; never test).

Usage from the repository root (using the Lab 2 venv):
    .venv/bin/python src/lab/lab_2/scripts/train.py --config src/lab/lab_2/configs/resnet18_feature_extraction.yaml
    .venv/bin/python src/lab/lab_2/scripts/train.py --config src/lab/lab_2/configs/resnet18_fine_tuning.yaml --experiment-id resnet18_ft_run1

Pretrained ImageNet weights are downloaded automatically on first use by torchvision.
If a download fails, the run stops with a non-zero exit and explicit error (never falls back silently).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution from the repository root without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = LAB_ROOT / "outputs"

from src.lab.lab_2.src.configs.training_config import TrainingConfig, load_config
from src.lab.lab_2.src.data.dataset import build_dataloaders
from src.lab.lab_2.src.models.model import build_model
from src.lab.lab_2.src.training.trainer import Trainer
from src.lab.lab_2.src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a Lab 2 model (ResNet18/VGG16/DenseNet121) on Intel train/val splits only."
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to a Lab 2 YAML config.")
    parser.add_argument("--experiment-id", type=str, default=None, help="Optional snake_case experiment_id for run_id.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Root directory for logs/ and checkpoints/.")
    parser.add_argument("--device", type=str, choices=("auto", "cpu", "cuda"), default=None, help="Optional device override.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.device is not None:
        config = TrainingConfig.from_dict({**config.to_dict(), "device": args.device})

    set_seed(config.seed)

    loaders = build_dataloaders(
        repo_root=REPO_ROOT,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    set_seed(config.seed)
    try:
        model = build_model(
            config.model_name,
            num_classes=config.num_classes,
            strategy=config.strategy,
            pretrained=config.pretrained,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize model '{config.model_name}' with pretrained={config.pretrained}. "
            f"If pretrained=True, check network access for torchvision ImageNet weight download. "
            f"Original error: {exc}"
        ) from exc

    # Only train and validation loaders are passed to Trainer (never loaders["test"]).
    trainer = Trainer(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config,
        output_dir=args.output_dir,
        experiment_id=args.experiment_id,
    )
    history = trainer.fit()

    print(f"Run ID: {trainer.run_id}")
    print(f"Best epoch: {history.best_epoch} | best {config.checkpoint_metric}: {history.best_metric}")
    print(f"Logs: {trainer.log_dir} (TensorBoard: {trainer.tensorboard_dir})")
    print(f"Checkpoints: {trainer.checkpoint_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
