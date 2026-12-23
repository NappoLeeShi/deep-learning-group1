"""Plot the first 12 test images with true and predicted labels.

Usage (from repo root):
    python -m src.lab.lab_1.src.evaluation.demo_samples <checkpoint_path> <run_name>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .common import FIGURE_DIR, get_device, load_data, load_model, predict


def main() -> None:
    ckpt_path = Path(sys.argv[1])
    run_name = sys.argv[2]
    figure_path = FIGURE_DIR / f"{run_name}_demo_test_samples.png"

    if figure_path.exists():
        raise SystemExit(f"Refusing to overwrite existing figure: {figure_path}")

    device = get_device()
    data = load_data()
    class_names = [data["class_mapping"][i] for i in range(10)]
    model, _ = load_model(ckpt_path, device)

    X = data["X_test"][:12]
    y = data["y_test"][:12]
    preds = predict(model, X, device)

    fig, axes = plt.subplots(3, 4, figsize=(10, 9))
    for ax, img, true, pred in zip(axes.flat, X, y, preds):
        ok = int(true) == int(pred)
        ax.imshow(img.reshape(28, 28), cmap="gray")
        ax.set_title(
            f"Thật: {class_names[int(true)]}\nDự đoán: {class_names[int(pred)]}",
            color="green" if ok else "red",
            fontsize=9,
        )
        ax.axis("off")
    fig.suptitle(f"{run_name} - 12 ảnh đầu của tập test", fontsize=12)
    fig.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=120)

    print(f"đúng {int((preds == y).sum())}/12 ảnh")
    print(f"saved: {figure_path}")


if __name__ == "__main__":
    main()
