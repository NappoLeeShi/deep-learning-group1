"""Plot the first 12 misclassified test images and count all errors.

Usage (from repo root):
    python -m src.lab.lab_1.src.evaluation.demo_wrong_predictions <checkpoint_path> <run_name>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from .common import FIGURE_DIR, get_device, load_data, load_model, predict


def main() -> None:
    ckpt_path = Path(sys.argv[1])
    run_name = sys.argv[2]
    figure_path = FIGURE_DIR / f"{run_name}_demo_test_wrong_predictions.png"

    if figure_path.exists():
        raise SystemExit(f"Refusing to overwrite existing figure: {figure_path}")

    device = get_device()
    data = load_data()
    class_names = [data["class_mapping"][i] for i in range(10)]
    model, _ = load_model(ckpt_path, device)

    X = data["X_test"]
    y = data["y_test"]
    preds = predict(model, X, device)

    wrong_idx = torch.nonzero(preds != y).flatten()[:12]

    fig, axes = plt.subplots(3, 4, figsize=(10, 9))
    for ax, idx in zip(axes.flat, wrong_idx):
        true = int(y[idx])
        pred = int(preds[idx])
        ax.imshow(X[idx].reshape(28, 28), cmap="gray")
        ax.set_title(
            f"Thật: {class_names[true]}\nDự đoán: {class_names[pred]}",
            color="red",
            fontsize=9,
        )
        ax.axis("off")
    fig.suptitle(f"{run_name} - 12 ảnh test bị đoán sai", fontsize=12)
    fig.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=120)

    print(f"tổng số ảnh đoán sai trên test: {int((preds != y).sum())}/{len(y)}")
    print(f"saved: {figure_path}")


if __name__ == "__main__":
    main()
