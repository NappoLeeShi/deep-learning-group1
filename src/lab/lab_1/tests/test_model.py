
"""Unit tests for the MLP model."""

import pytest
import torch
import torch.nn as nn

from src.lab.lab_1.src.models import MLP


def test_model_initialization():
    """Test default model initialization."""

    model = MLP()

    assert model.input_dim == 784
    assert model.output_dim == 10


def test_model_architecture():
    """Test default model architecture."""

    model = MLP()

    linear_layers = [
        layer for layer in model.network
        if isinstance(layer, nn.Linear)
    ]

    assert len(linear_layers) == 3
    assert linear_layers[0].in_features == 784
    assert linear_layers[0].out_features == 128
    assert linear_layers[1].out_features == 64
    assert linear_layers[2].out_features == 10


def test_custom_architecture():
    """Test custom hidden layer dimensions."""

    model = MLP(hidden_dims=(256, 128, 64))

    linear_layers = [
        layer for layer in model.network
        if isinstance(layer, nn.Linear)
    ]

    assert len(linear_layers) == 4


def test_activation_function():
    """Test activation function selection."""

    relu_model = MLP(activation="relu")
    tanh_model = MLP(activation="tanh")

    assert isinstance(relu_model.network[1], nn.ReLU)
    assert isinstance(tanh_model.network[1], nn.Tanh)


def test_invalid_activation():
    """Test unsupported activation function."""

    with pytest.raises(ValueError):
        MLP(activation="sigmoid")


def test_invalid_dimensions():
    """Test invalid model dimensions."""

    with pytest.raises(ValueError):
        MLP(input_dim=0)

    with pytest.raises(ValueError):
        MLP(hidden_dims=(128, 0))


def test_forward_output_shape():
    """Test forward output dimensions."""

    model = MLP()

    X = torch.randn(32, 784)
    output = model(X)

    assert output.shape == (32, 10)


def test_forward_invalid_input():
    """Test invalid input dimensions."""

    model = MLP()

    with pytest.raises(ValueError):
        model(torch.randn(32, 100))

    with pytest.raises(ValueError):
        model(torch.randn(784))


def test_autograd_backward():
    """Test automatic gradient calculation."""

    model = MLP()

    X = torch.randn(32, 784)
    y = torch.randint(0, 10, (32,))

    criterion = nn.CrossEntropyLoss()

    output = model(X)
    loss = criterion(output, y)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_optimizer_updates_parameters():
    """Test optimizer parameter updates."""

    model = MLP()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01
    )

    criterion = nn.CrossEntropyLoss()

    X = torch.randn(32, 784)
    y = torch.randint(0, 10, (32,))

    old_weight = model.network[0].weight.detach().clone()

    optimizer.zero_grad()

    output = model(X)
    loss = criterion(output, y)

    loss.backward()
    optimizer.step()

    new_weight = model.network[0].weight.detach()

    assert not torch.equal(old_weight, new_weight)


def test_dropout_layers_and_train_eval_modes():
    """Dropout should only appear on hidden layers when dropout > 0 and disable in eval mode."""
    no_drop = MLP(hidden_dims=(128, 64), dropout=0.0)
    assert not any(isinstance(layer, nn.Dropout) for layer in no_drop.network)

    with_drop = MLP(hidden_dims=(128, 64), dropout=0.2)
    dropout_layers = [layer for layer in with_drop.network if isinstance(layer, nn.Dropout)]
    assert len(dropout_layers) == 2
    assert all(layer.p == pytest.approx(0.2) for layer in dropout_layers)
    assert isinstance(with_drop.network[-1], nn.Linear)

    x = torch.ones(8, 784)
    with_drop.train()
    torch.manual_seed(0)
    out_train_1 = with_drop(x)
    out_train_2 = with_drop(x)
    assert not torch.equal(out_train_1, out_train_2)

    with_drop.eval()
    assert torch.equal(with_drop(x), with_drop(x))


def test_invalid_dropout_rejected():
    """Dropout outside [0.0, 1.0) should raise ValueError."""
    with pytest.raises(ValueError, match="dropout"):
        MLP(dropout=-0.1)

    with pytest.raises(ValueError, match="dropout"):
        MLP(dropout=1.0)
