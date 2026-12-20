
"""MLP model for FashionMNIST classification."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-Layer Perceptron for FashionMNIST."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple[int, ...] = (128, 64),
        output_dim: int = 10,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        # Kiểm tra kích thước đầu vào và đầu ra
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive")

        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        # Chọn hàm kích hoạt
        if activation.lower() == "relu":
            activation_layer = nn.ReLU
        elif activation.lower() == "tanh":
            activation_layer = nn.Tanh
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Xây dựng các layer của MLP
        layers = []
        dimensions = (input_dim, *hidden_dims, output_dim)

        for i in range(len(dimensions) - 1):
            layers.append(
                nn.Linear(dimensions[i], dimensions[i + 1])
            )

            # Chỉ thêm activation sau hidden layers
            if i < len(dimensions) - 2:
                layers.append(activation_layer())

        self.network = nn.Sequential(*layers)

        # Lưu thông tin mô hình
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward propagation."""

        # Kiểm tra số chiều đầu vào
        if x.ndim != 2:
            raise ValueError(
                "Input must have shape (batch_size, input_dim)"
            )

        # Kiểm tra số đặc trưng đầu vào
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, "
                f"got {x.shape[1]}"
            )

        return self.network(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices."""

        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
