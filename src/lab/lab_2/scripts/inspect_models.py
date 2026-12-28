"""Inspect Lab 2 pretrained models sequentially and print structured summaries (D-10).

Usage from the repository root (using the Lab 2 venv):
    .venv/bin/python src/lab/lab_2/scripts/inspect_models.py
    .venv/bin/python src/lab/lab_2/scripts/inspect_models.py --models resnet18 vgg16
    .venv/bin/python src/lab/lab_2/scripts/inspect_models.py --no-pretrained

Models are built one at a time and freed before the next so RAM stays bounded.
Summaries are saved to JSON only when --save-dir is explicitly provided.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

# Allow direct execution from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lab.lab_2.src.configs.training_config import SUPPORTED_MODEL_NAMES, SUPPORTED_STRATEGIES
from src.lab.lab_2.src.models.inspection import inspect_model
from src.lab.lab_2.src.models.model import build_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequentially inspect Lab 2 CNN models and print summaries.")
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODEL_NAMES, default=list(SUPPORTED_MODEL_NAMES))
    parser.add_argument("--strategies", nargs="+", choices=SUPPORTED_STRATEGIES, default=list(SUPPORTED_STRATEGIES))
    parser.add_argument("--no-pretrained", action="store_true", help="Use weights=None (offline, random init).")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional directory to write summary JSON files.")
    args = parser.parse_args(argv)

    summaries: list[dict] = []
    for model_name in args.models:
        for strategy in args.strategies:
            print(f"\n>>> Building {model_name} (pretrained={not args.no_pretrained}) - strategy={strategy}")
            try:
                model = build_model(
                    model_name,
                    num_classes=6,
                    strategy=strategy,
                    pretrained=not args.no_pretrained,
                )
            except Exception as exc:
                print(
                    f"ERROR: failed to build {model_name} (pretrained={not args.no_pretrained}) for "
                    f"strategy={strategy}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                raise

            save_path = None
            if args.save_dir is not None:
                save_path = args.save_dir / f"{model_name}_{strategy}_summary.json"
            summary = inspect_model(model, model_name=model_name, verbose=True, save_path=save_path)
            summaries.append(summary)

            del model
            gc.collect()

    print(f"\nInspected {len(summaries)} model/strategy combinations successfully (sequentially, one at a time).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
