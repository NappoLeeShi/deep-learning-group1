
"""Plot training and validation metrics."""

from pathlib import Path

from .metrics import TrainingHistory


def plot_training_history(
    history: TrainingHistory,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save loss and accuracy curves as PNG files."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to plot training history. "
            "Install it with: python -m pip install matplotlib"
        ) from exc

    if len(history) == 0:
        raise ValueError("Training history is empty")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs = [record.epoch for record in history.records]

    # Plot training and validation loss.
    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history.train_losses,
        label="Training Loss",
        marker="o",
    )

    if any(value is not None for value in history.val_losses):
        val_epochs = [
            record.epoch
            for record in history.records
            if record.val_loss is not None
        ]
        val_losses = [
            record.val_loss
            for record in history.records
            if record.val_loss is not None
        ]

        plt.plot(
            val_epochs,
            val_losses,
            label="Validation Loss",
            marker="o",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    loss_path = output_path / "train_val_loss.png"
    plt.savefig(loss_path, dpi=150)
    plt.close()

    # Plot training and validation accuracy.
    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history.train_accuracies,
        label="Training Accuracy",
        marker="o",
    )

    if any(value is not None for value in history.val_accuracies):
        val_epochs = [
            record.epoch
            for record in history.records
            if record.val_accuracy is not None
        ]
        val_accuracies = [
            record.val_accuracy
            for record in history.records
            if record.val_accuracy is not None
        ]

        plt.plot(
            val_epochs,
            val_accuracies,
            label="Validation Accuracy",
            marker="o",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    accuracy_path = output_path / "train_val_accuracy.png"
    plt.savefig(accuracy_path, dpi=150)
    plt.close()

    return loss_path, accuracy_path
