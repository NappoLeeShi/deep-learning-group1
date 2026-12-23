"""Run the official test-set evaluation once and save metrics and confusion matrix.

The script refuses to overwrite an existing result, so the test set is evaluated
once per run name.

Usage (from repo root):
    python -m src.lab.lab_1.src.evaluation.final_test_evaluation <checkpoint_path> <run_name>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch

from .common import FIGURE_DIR, RESULT_DIR, get_device, load_data, load_model, predict


def main() -> None:
    ckpt_path = Path(sys.argv[1])
    run_name = sys.argv[2]
    results_path = RESULT_DIR / f"{run_name}_test_metrics.json"
    figure_path = FIGURE_DIR / f"{run_name}_confusion_matrix_test.png"

    if results_path.exists():
        raise SystemExit(f"Refusing to overwrite existing test result: {results_path}")

    device = get_device()
    data = load_data()
    model, cfg = load_model(ckpt_path, device)

    y_pred = predict(model, data["X_test"], device).numpy()
    y_true = data["y_test"].numpy()

    accuracy = float((y_pred == y_true).mean())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    labels = list(range(10))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    class_names = [data["class_mapping"][i] for i in labels]
    per_class = {
        name: {
            "precision": float(p_c[i]),
            "recall": float(r_c[i]),
            "f1": float(f_c[i]),
            "support": int(s_c[i]),
        }
        for i, name in enumerate(class_names)
    }

    results = {
        "run": run_name,
        "checkpoint": str(ckpt_path),
        "split": "test (10000, official FashionMNIST test set)",
        "test_accuracy": accuracy,
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "config": cfg,
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title(f"{run_name} - confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=120)

    print(f"test_accuracy={accuracy:.4f}")
    print(f"precision_macro={precision:.4f} recall_macro={recall:.4f} f1_macro={f1:.4f}")
    print(f"saved: {results_path}")
    print(f"saved: {figure_path}")


if __name__ == "__main__":
    main()
