"""Model construction: the registry, kwargs passthrough, and portable saving."""

from __future__ import annotations

import pytest
import torch
from asteroid.models import ConvTasNet, DPRNNTasNet

from core.manifest import SOURCE_NAMES
from core.models import (
    MODEL_REGISTRY,
    build_model,
    build_optimizer,
    build_scheduler,
    get_model_class,
    load_model,
    save_model,
)


def test_asteroid_models_resolve_by_name() -> None:
    assert get_model_class("ConvTasNet") is ConvTasNet
    assert get_model_class("convtasnet") is ConvTasNet
    assert get_model_class("DPRNNTasNet") is DPRNNTasNet


def test_locally_registered_models_win(monkeypatch) -> None:
    """A future Demucs or Wave-U-Net registers here without touching Asteroid."""

    sentinel = type("FakeModel", (torch.nn.Module,), {})
    monkeypatch.setitem(MODEL_REGISTRY, "waveunet", sentinel)

    assert get_model_class("WaveUNet") is sentinel


def test_unknown_model_names_are_reported_clearly() -> None:
    with pytest.raises(ValueError, match="Unknown model.name"):
        get_model_class("NotARealModel")


def test_model_has_one_output_per_source(base_config) -> None:
    model = build_model(base_config)
    estimates = model(torch.randn(1, 800))

    assert estimates.shape[1] == len(SOURCE_NAMES)


def test_every_model_key_reaches_the_constructor(base_config) -> None:
    """Adding a hyperparameter to the config must not require a code change."""

    base_config["model"].update(n_filters=32, kernel_size=8, bn_chan=16)
    model = build_model(base_config)

    assert model.masker.bn_chan == 16
    assert model.encoder.filterbank.n_filters == 32


def test_unsupported_model_keys_list_what_is_accepted(base_config) -> None:
    base_config["model"]["not_a_real_argument"] = 3

    with pytest.raises(TypeError, match="Accepted keys:.*n_repeats"):
        build_model(base_config)


def test_optimizer_comes_from_the_config(base_config) -> None:
    model = build_model(base_config)

    base_config["training"]["optimizer"] = "AdamW"
    assert isinstance(build_optimizer(model, base_config), torch.optim.AdamW)

    base_config["training"]["optimizer"] = "sgd"
    assert isinstance(build_optimizer(model, base_config), torch.optim.SGD)


def test_unknown_optimizer_is_rejected(base_config) -> None:
    model = build_model(base_config)
    base_config["training"]["optimizer"] = "NotAnOptimizer"

    with pytest.raises(ValueError, match="Unknown training.optimizer"):
        build_optimizer(model, base_config)


def test_scheduler_is_optional(base_config) -> None:
    model = build_model(base_config)
    optimizer = build_optimizer(model, base_config)

    base_config["training"]["reduce_lr_patience"] = 0
    assert build_scheduler(optimizer, base_config) is None

    base_config["training"]["reduce_lr_patience"] = 3
    scheduler = build_scheduler(optimizer, base_config)
    assert scheduler["monitor"] == "val_loss"


def test_saved_models_rebuild_without_the_config(base_config, tmp_path) -> None:
    """The whole point of best_model.pth: eval must not need the config."""

    base_config["model"].update(n_filters=32, kernel_size=8)
    model = build_model(base_config)
    path = tmp_path / "best_model.pth"

    save_model(model, path, infos={"dataset": "synthetic"})
    restored = load_model(path)

    mixture = torch.randn(1, 800)
    with torch.inference_mode():
        assert torch.allclose(model(mixture), restored(mixture), atol=1e-6)


def test_saved_models_carry_their_architecture_and_infos(base_config, tmp_path) -> None:
    base_config["model"]["n_filters"] = 32
    path = tmp_path / "best_model.pth"
    save_model(build_model(base_config), path, infos={"sources": list(SOURCE_NAMES)})

    package = torch.load(path, map_location="cpu", weights_only=False)

    assert package["model_name"] == "ConvTasNet"
    assert package["model_args"]["n_filters"] == 32
    assert package["model_args"]["n_src"] == len(SOURCE_NAMES)
    assert package["infos"]["sources"] == list(SOURCE_NAMES)
