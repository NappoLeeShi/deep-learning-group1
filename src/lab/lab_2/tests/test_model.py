"""Tests for Lab 2 model factory, 6-class heads, FE/FT strategies, BN policy, inspection."""

import gc
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import src.lab.lab_2.src.models.model as model_module
from src.lab.lab_2.src.configs.training_config import TrainingConfig
from src.lab.lab_2.src.models.inspection import inspect_model, save_model_summary
from src.lab.lab_2.src.models.model import build_model, replace_classifier
from src.lab.lab_2.src.models.strategies import (
    apply_batchnorm_policy,
    apply_strategy,
    get_finetune_backbone_modules,
    get_head_module,
)
from src.lab.lab_2.src.training.trainer import build_optimizer, train_one_epoch

MODEL_NAMES = ("resnet18", "vgg16", "densenet121")
STRATEGIES = ("feature_extraction", "fine_tuning")

EXPECTED_HEAD_IN_FEATURES = {"resnet18": 512, "vgg16": 4096, "densenet121": 1024}
EXPECTED_BN_COUNTS = {"resnet18": 20, "vgg16": 0, "densenet121": 121}

# (total_parameters, trainable_parameters) verified from build_model(weights=None).
EXPECTED_PARAM_COUNTS = {
    ("resnet18", "feature_extraction"): (11_179_590, 3_078),
    ("resnet18", "fine_tuning"): (11_179_590, 8_396_806),
    ("vgg16", "feature_extraction"): (134_285_126, 24_582),
    ("vgg16", "fine_tuning"): (134_285_126, 7_104_006),
    ("densenet121", "feature_extraction"): (6_960_006, 6_150),
    ("densenet121", "fine_tuning"): (6_960_006, 2_166_278),
}

EXPECTED_LR = {"feature_extraction": 1e-3, "fine_tuning": 1e-4}


def _bn_modules(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def _expected_trainable_names(model: nn.Module, model_name: str, strategy: str) -> set[str]:
    head = get_head_module(model, model_name)
    expected = {name for name, _ in head.named_parameters()}
    # Prefix for head named_parameters inside full model:
    if model_name == "resnet18":
        head_prefix = "fc."
    elif model_name == "vgg16":
        head_prefix = "classifier.6."
    else:
        head_prefix = "classifier."
    expected = {head_prefix + n for n in expected}

    if strategy == "fine_tuning":
        if model_name == "resnet18":
            expected |= {
                name for name, p in model.named_parameters()
                if name.startswith("layer4.") and p.numel() > 0
            }
        elif model_name == "vgg16":
            for idx in range(24, 31):
                module = model.features[idx]
                expected |= {f"features.{idx}.{n}" for n, _ in module.named_parameters()}
        else:
            expected |= {
                f"features.denseblock4.{n}"
                for n, _ in model.features.denseblock4.named_parameters()
            }
            expected |= {
                f"features.norm5.{n}"
                for n, _ in model.features.norm5.named_parameters()
            }
    return expected


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_build_three_models_weights_none_output_shape_224_and_head(model_name):
    """All three models build offline with weights=None, output (B, 6) raw logits, correct head."""
    model = build_model(model_name, num_classes=6, strategy="feature_extraction", weights=None)
    try:
        assert model._lab2_meta["pretrained"] is False
        assert model._lab2_meta["weights"] is None

        head = get_head_module(model, model_name)
        assert isinstance(head, nn.Linear)
        assert head.out_features == 6
        assert head.in_features == EXPECTED_HEAD_IN_FEATURES[model_name]

        if model_name == "resnet18":
            assert isinstance(model.fc, nn.Linear) and model.fc.out_features == 6
        elif model_name == "vgg16":
            assert isinstance(model.classifier[6], nn.Linear)
            assert model.classifier[6].in_features == 4096 and model.classifier[6].out_features == 6
            # Option A (D-3): classifier[0] and classifier[3] are preserved untouched.
            assert isinstance(model.classifier[0], nn.Linear)
            assert model.classifier[0].in_features == 25088 and model.classifier[0].out_features == 4096
            assert isinstance(model.classifier[3], nn.Linear)
            assert model.classifier[3].in_features == 4096 and model.classifier[3].out_features == 4096
        else:
            assert isinstance(model.classifier, nn.Linear)
            assert model.classifier.in_features == 1024 and model.classifier.out_features == 6

        # Raw logits (no Softmax added anywhere in the model).
        assert not any(isinstance(m, nn.Softmax) for m in model.modules())

        model.eval()
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 224, 224))
        assert logits.shape == (2, 6)
    finally:
        del model
        gc.collect()


def test_pretrained_factory_uses_imagenet_weights_and_never_passes_num_classes(monkeypatch):
    """Default build_model() resolves IMAGENET1K_V1 and never passes num_classes to constructor."""
    recorded_kwargs: list[dict] = []
    original_constructors = dict(model_module._CONSTRUCTORS)

    for name, ctor in original_constructors.items():
        def make_spy(ctor_fn):
            def spy(*args, **kwargs):
                recorded_kwargs.append(dict(kwargs))
                # Force offline build inside the spy so unit tests never hit the network.
                offline_kwargs = {**kwargs, "weights": None}
                return ctor_fn(*args, **offline_kwargs)
            return spy
        monkeypatch.setitem(model_module._CONSTRUCTORS, name, make_spy(ctor))

    from torchvision.models import DenseNet121_Weights, ResNet18_Weights, VGG16_Weights

    expected_enum = {
        "resnet18": ResNet18_Weights.IMAGENET1K_V1,
        "vgg16": VGG16_Weights.IMAGENET1K_V1,
        "densenet121": DenseNet121_Weights.IMAGENET1K_V1,
    }

    for model_name in MODEL_NAMES:
        recorded_kwargs.clear()
        model = build_model(model_name, num_classes=6, strategy="feature_extraction", pretrained=True)
        try:
            assert len(recorded_kwargs) == 1
            assert recorded_kwargs[0]["weights"] == expected_enum[model_name]
            assert "num_classes" not in recorded_kwargs[0]
            assert model._lab2_meta["pretrained"] is True
        finally:
            del model
            gc.collect()

    # Explicit weights=None overrides pretrained=True for offline smoke tests.
    recorded_kwargs.clear()
    model = build_model("resnet18", pretrained=True, weights=None)
    try:
        assert recorded_kwargs[0]["weights"] is None
        assert model._lab2_meta["pretrained"] is False
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_parameter_counts_and_exact_unfreeze_scope(model_name, strategy):
    """Total/trainable/frozen counts match approved values and only approved modules train."""
    model = build_model(model_name, strategy=strategy, weights=None)
    try:
        total, trainable = EXPECTED_PARAM_COUNTS[(model_name, strategy)]
        actual_total = sum(p.numel() for p in model.parameters())
        actual_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        actual_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

        assert actual_total == total
        assert actual_trainable == trainable
        assert actual_frozen == total - trainable

        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        assert trainable_names == _expected_trainable_names(model, model_name, strategy)

        if model_name == "vgg16" and strategy == "fine_tuning":
            # Regression check for string-prefix trap: "features.2" must not match 2 or 21.
            assert not any(n.startswith("features.2.") for n in trainable_names)
            assert not any(n.startswith("features.21.") for n in trainable_names)
            assert any(n.startswith("features.24.") for n in trainable_names)
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_apply_strategy_switch_resets_freeze_scope(model_name):
    """Switching FT -> FE re-freezes previously fine-tuned backbone parameters."""
    model = build_model(model_name, strategy="feature_extraction", weights=None)
    try:
        apply_strategy(model, model_name, "fine_tuning")
        ft_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert ft_trainable == EXPECTED_PARAM_COUNTS[(model_name, "fine_tuning")][1]

        apply_strategy(model, model_name, "feature_extraction")
        fe_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert fe_trainable == EXPECTED_PARAM_COUNTS[(model_name, "feature_extraction")][1]
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_batchnorm_behavior_fe_ft_and_frozen_running_stats(model_name, strategy):
    """D-5: frozen BN stays in eval (no running-stat updates); only FT backbone BN trains."""
    model = build_model(model_name, strategy=strategy, weights=None)
    try:
        config = TrainingConfig(
            model_name=model_name, strategy=strategy, pretrained=False, learning_rate=1e-3
        )
        optimizer = build_optimizer(model, config)

        bns = _bn_modules(model)
        assert len(bns) == EXPECTED_BN_COUNTS[model_name]

        ft_bn_ids = (
            {
                id(m)
                for ft_module in get_finetune_backbone_modules(model, model_name)
                for m in ft_module.modules()
                if isinstance(m, nn.modules.batchnorm._BatchNorm)
            }
            if strategy == "fine_tuning"
            else set()
        )
        if strategy == "feature_extraction":
            assert ft_bn_ids == set()
        elif model_name == "resnet18":
            assert len(ft_bn_ids) == 5  # layer4: 2 blocks x 2 BNs + downsample BN
        elif model_name == "densenet121":
            assert len(ft_bn_ids) == 33  # denseblock4 (32 BNs) + norm5 (1 BN)

        before_buffers = {
            id(m): (
                m.running_mean.clone() if m.running_mean is not None else None,
                m.running_var.clone() if m.running_var is not None else None,
                m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
            )
            for m in bns
        }

        observed_bn_training: dict[int, list[bool]] = {id(m): [] for m in bns}
        hooks = []
        for m in bns:
            def make_hook(module_id):
                def hook(module, inputs):
                    observed_bn_training[module_id].append(module.training)
                return hook
            hooks.append(m.register_forward_pre_hook(make_hook(id(m))))

        head_before = {k: v.clone() for k, v in get_head_module(model, model_name).state_dict().items()}

        try:
            loader_x = torch.randn(8, 3, 64, 64)
            loader_y = torch.randint(0, 6, (8,))
            from torch.utils.data import DataLoader, TensorDataset

            loader = DataLoader(TensorDataset(loader_x, loader_y), batch_size=4)
            loss, acc = train_one_epoch(
                model, loader, nn.CrossEntropyLoss(), optimizer, device="cpu"
            )
        finally:
            for h in hooks:
                h.remove()

        assert loss >= 0 and 0.0 <= acc <= 1.0

        for m in bns:
            seen_modes = observed_bn_training[id(m)]
            assert len(seen_modes) == 2  # two batches per epoch, hook ran for every BN
            should_be_train = strategy == "fine_tuning" and id(m) in ft_bn_ids
            assert all(mode == should_be_train for mode in seen_modes)

            mean_before, var_before, nbt_before = before_buffers[id(m)]
            if mean_before is not None and not should_be_train:
                assert torch.equal(m.running_mean, mean_before)
                assert torch.equal(m.running_var, var_before)
                assert torch.equal(m.num_batches_tracked, nbt_before)
            elif mean_before is not None and should_be_train:
                assert torch.equal(m.num_batches_tracked, nbt_before + 2)

        head_after = get_head_module(model, model_name).state_dict()
        assert any(not torch.equal(head_before[k], head_after[k]) for k in head_before)

        # Evaluate/inference mode puts every BN in eval mode.
        model.eval()
        assert all(not m.training for m in _bn_modules(model))
        apply_batchnorm_policy(model, training=False)
        assert all(not m.training for m in _bn_modules(model))
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_receives_only_requires_grad_params(model_name, strategy):
    """AdamW gets strictly requires_grad=True params with approved lr and weight_decay."""
    model = build_model(model_name, strategy=strategy, weights=None)
    try:
        config = TrainingConfig(model_name=model_name, strategy=strategy, pretrained=False)
        optimizer = build_optimizer(model, config)

        assert isinstance(optimizer, torch.optim.AdamW)
        assert len(optimizer.param_groups) == 1
        assert optimizer.param_groups[0]["lr"] == pytest.approx(EXPECTED_LR[strategy])
        assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)

        opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
        frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
        assert opt_param_ids == trainable_ids
        assert opt_param_ids.isdisjoint(frozen_ids)

        for p in model.parameters():
            p.requires_grad_(False)
        with pytest.raises(ValueError):
            build_optimizer(model, config)
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_forward_backward_synthetic_batch_gradients(model_name, strategy):
    """CrossEntropyLoss backward populates grads on trainable params only (raw logits)."""
    model = build_model(model_name, strategy=strategy, weights=None)
    try:
        model.train()
        apply_batchnorm_policy(model, training=True)
        x = torch.randn(4, 3, 64, 64)
        y = torch.tensor([0, 1, 2, 5])

        logits = model(x)
        assert logits.shape == (4, 6)
        loss = nn.CrossEntropyLoss()(logits, y)
        loss.backward()

        assert torch.isfinite(loss)
        head = get_head_module(model, model_name)
        assert head.weight.grad is not None
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum().item() > 0

        head_param_ids = {id(p) for p in head.parameters()}
        for p in model.parameters():
            if not p.requires_grad:
                assert p.grad is None
            elif id(p) not in head_param_ids:
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()
    finally:
        del model
        gc.collect()


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_inspect_model_summary_structure_print_and_explicit_save(model_name, strategy, tmp_path, monkeypatch, capsys):
    """Inspection returns structured dict, prints to stdout, saves only when requested."""
    monkeypatch.chdir(tmp_path)
    model = build_model(model_name, strategy=strategy, weights=None)
    try:
        summary = inspect_model(model, verbose=False)
        captured = capsys.readouterr()
        assert captured.out == ""

        assert list(tmp_path.iterdir()) == []  # no unsolicited files written

        for key in (
            "model_name", "pretrained", "input_shape", "output_shape", "num_classes",
            "total_parameters", "trainable_parameters", "frozen_parameters",
            "classifier", "strategy", "top_level_modules",
        ):
            assert key in summary

        assert summary["model_name"] == model_name
        assert summary["strategy"] == strategy
        assert summary["pretrained"] is False
        assert summary["input_shape"] == [1, 3, 224, 224]
        assert summary["output_shape"] == [1, 6]
        assert summary["num_classes"] == 6
        assert summary["total_parameters"] == summary["trainable_parameters"] + summary["frozen_parameters"]
        assert summary["classifier"]["out_features"] == 6

        # Second call with verbose=True prints and still writes no file.
        inspect_model(model, verbose=True)
        printed = capsys.readouterr().out
        assert model_name in printed and "Trainable parameters" in printed
        assert list(tmp_path.iterdir()) == []

        # Explicit save function writes JSON to the requested path only.
        out_path = save_model_summary(summary, tmp_path / "nested" / "summary.json")
        assert out_path.is_file()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert loaded == summary

        # save_path on inspect_model also works only when explicitly supplied.
        inspect_model(model, verbose=False, save_path=tmp_path / "explicit.json")
        assert (tmp_path / "explicit.json").is_file()
    finally:
        del model
        gc.collect()


def test_inspect_model_preserves_mode_and_bn_buffers():
    """Inspection dummy forward must not mutate BN running stats or module train flags."""
    model = build_model("resnet18", strategy="fine_tuning", weights=None)
    try:
        model.train()
        apply_batchnorm_policy(model, training=True)
        modes_before = [m.training for m in model.modules()]
        bn_means_before = [m.running_mean.clone() for m in _bn_modules(model)]

        inspect_model(model, verbose=False)

        assert [m.training for m in model.modules()] == modes_before
        for m, mean_before in zip(_bn_modules(model), bn_means_before):
            assert torch.equal(m.running_mean, mean_before)
    finally:
        del model
        gc.collect()


def test_replace_classifier_and_factory_invalid_inputs_raise():
    with pytest.raises(ValueError):
        build_model("unknown_net", weights=None)
    with pytest.raises(ValueError):
        build_model("resnet18", strategy="partial_ft", weights=None)
    with pytest.raises(ValueError):
        build_model("resnet18", num_classes=0, weights=None)

    raw = model_module._CONSTRUCTORS["resnet18"](weights=None)
    head = replace_classifier(raw, "resnet18", num_classes=6)
    assert head.out_features == 6 and head.in_features == 512

    with pytest.raises(ValueError):
        apply_strategy(raw, "resnet18", "invalid_strategy")
