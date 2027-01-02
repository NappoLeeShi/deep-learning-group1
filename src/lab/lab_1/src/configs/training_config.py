
from dataclasses import dataclass



@dataclass(frozen=True)
class TrainingConfig:
    # MLP architecture
    input_dim: int = 784
    hidden_dims: tuple[int, ...] = (128, 64)
    output_dim: int = 10
    activation: str = "relu"
    dropout: float = 0.0

    # Training settings
    batch_size: int = 64
    eval_batch_size: int | None = None
    epochs: int = 10

    # Optimization settings
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer_name: str = "adam"

    # Reproducibility
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 0
    shuffle_train: bool = True

    # Logging and checkpoint
    log_every_n_epochs: int = 5
    checkpoint_metric: str = "val_loss"
    checkpoint_mode: str = "min"

    def __post_init__(self):
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive")

        if not self.hidden_dims or any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive values")

        if self.activation.lower() not in ("relu", "tanh"):
            raise ValueError("activation must be relu or tanh")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")

        if self.eval_batch_size is not None and self.eval_batch_size <= 0:
            raise ValueError("eval_batch_size must be positive")

        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimization parameters")

        if self.optimizer_name.lower() not in ("adam", "sgd"):
            raise ValueError("optimizer_name must be adam or sgd")

        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda")

        if self.log_every_n_epochs <= 0:
            raise ValueError("log_every_n_epochs must be positive")

        if self.checkpoint_metric not in ("val_loss", "val_accuracy"):
            raise ValueError("Unsupported checkpoint metric")

        if self.checkpoint_mode not in ("min", "max"):
            raise ValueError("checkpoint_mode must be min or max")
