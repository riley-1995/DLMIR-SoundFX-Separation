"""Architecture construction, optimization, and self-describing checkpoints.

Adding a hyperparameter never requires touching this file: every key under
``model:`` other than ``name`` and the ``pretrained*`` pair is passed straight
to the architecture's constructor. Adding a *new architecture* means either
naming an Asteroid model in ``model.name`` or registering a class here.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

import torch
from asteroid.models import get as get_asteroid_model
from asteroid.models.base_models import BaseModel
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau

from core.experiment import LOGGER_NAME
from core.manifest import SOURCE_NAMES


# One output per source, in the fixed order defined by the manifest module.
NUM_SOURCES = len(SOURCE_NAMES)

# Architectures that do not ship with Asteroid (Demucs, Wave-U-Net, ...) can be
# registered here by name; Asteroid's own models are resolved automatically.
MODEL_REGISTRY: dict[str, type[nn.Module]] = {}


def get_model_class(name: str) -> type[nn.Module]:
    """Resolve ``model.name`` to a class, preferring locally registered models."""

    if name.lower() in MODEL_REGISTRY:
        return MODEL_REGISTRY[name.lower()]
    try:
        return get_asteroid_model(name)
    except ValueError as error:
        known = ", ".join(sorted(MODEL_REGISTRY)) or "none"
        raise ValueError(
            f"Unknown model.name {name!r}. Locally registered models: {known}. "
            "Asteroid models can be named directly, e.g. ConvTasNet or DPRNNTasNet."
        ) from error


def accepted_arguments(model_class: type[nn.Module]) -> set[str]:
    """The keyword arguments a model constructor names explicitly."""

    return {
        name
        for name, parameter in inspect.signature(model_class.__init__).parameters.items()
        if name != "self"
        and parameter.kind
        in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }


def build_model(conf: dict[str, Any]) -> nn.Module:
    """Construct the model described by the ``model:`` section of the config.

    ``n_src`` and ``sample_rate`` are not configurable: the first is fixed by the
    source order, the second by the dataset.
    """

    model_conf = dict(conf["model"])
    name = str(model_conf.pop("name"))
    pretrained = bool(model_conf.pop("pretrained", False))
    pretrained_name = model_conf.pop("pretrained_name", None)

    model_class = get_model_class(name)

    # Check the keys explicitly rather than relying on a TypeError: several
    # Asteroid constructors end in **fb_kwargs, which would silently swallow a
    # misspelled configuration key.
    accepted = accepted_arguments(model_class)
    unknown = sorted(set(model_conf) - accepted)
    if unknown:
        raise TypeError(
            f"{name} does not accept {', '.join(unknown)}. "
            f"Accepted keys: {', '.join(sorted(accepted))}"
        )

    model = model_class(
        n_src=NUM_SOURCES,
        sample_rate=int(conf["data"]["sample_rate"]),
        **model_conf,
    )

    if pretrained:
        transferred, total = load_matching_pretrained_weights(model, pretrained_name)
        print(f"Transferred {transferred}/{total} matching parameter tensors.")

    return model


def build_optimizer(model: nn.Module, conf: dict[str, Any]) -> Optimizer:
    """Build the optimizer named by ``training.optimizer`` from ``torch.optim``."""

    training_conf = conf["training"]
    name = str(training_conf["optimizer"])

    matches = [
        candidate
        for candidate in dir(torch.optim)
        if candidate.lower() == name.lower()
        and isinstance(getattr(torch.optim, candidate), type)
        and issubclass(getattr(torch.optim, candidate), Optimizer)
    ]
    if not matches:
        raise ValueError(f"Unknown training.optimizer {name!r}; expected e.g. Adam or SGD")

    return getattr(torch.optim, matches[0])(
        model.parameters(),
        lr=float(training_conf["learning_rate"]),
        weight_decay=float(training_conf["weight_decay"]),
    )


def build_scheduler(optimizer: Optimizer, conf: dict[str, Any]) -> dict[str, Any] | None:
    """Halve the learning rate when validation loss stalls, if configured."""

    patience = int(conf["training"]["reduce_lr_patience"])
    if patience <= 0:
        return None

    return {
        "scheduler": ReduceLROnPlateau(optimizer, mode="min", patience=patience, factor=0.5),
        "interval": "epoch",
        "monitor": "val_loss",
    }


def load_matching_pretrained_weights(
    model: nn.Module,
    checkpoint_name: str,
) -> tuple[int, int]:
    """Load only pretrained tensors whose names and shapes match.

    A published speech checkpoint usually has two output sources, while this
    project has four semantic outputs. The incompatible mask-output tensors are
    left randomly initialized.
    """

    pretrained = BaseModel.from_pretrained(checkpoint_name)
    current_state = model.state_dict()

    matching_state = {
        name: tensor
        for name, tensor in pretrained.state_dict().items()
        if name in current_state and tensor.shape == current_state[name].shape
    }

    current_state.update(matching_state)
    model.load_state_dict(current_state)
    return len(matching_state), len(current_state)


def save_model(
    model: nn.Module,
    path: str | Path,
    infos: dict[str, Any] | None = None,
) -> None:
    """Write architecture arguments and weights together, so eval needs no config."""

    package = model.serialize()
    if infos:
        package.setdefault("infos", {}).update(infos)
    torch.save(package, Path(path))


def load_model(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    """Rebuild a model saved by `save_model`, whatever its architecture."""

    package = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = BaseModel.from_pretrained(package)
    model.eval()
    return model


def load_model_from_lightning_checkpoint(
    conf: dict[str, Any],
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    """Rebuild from a Lightning checkpoint, which stores weights but no architecture.

    Prefer `load_model`: this path has to reconstruct the architecture from the
    supplied config, which may no longer match the one used for training.
    """

    logging.getLogger(LOGGER_NAME).warning(
        "Rebuilding %s from the current config: a Lightning checkpoint does not "
        "record its architecture, so this silently produces the wrong model if "
        "the config changed since training. Prefer best_model.pth.",
        Path(checkpoint_path).name,
    )

    model = build_model({**conf, "model": {**conf["model"], "pretrained": False}})

    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=map_location,
        weights_only=False,
    )
    state_dict = checkpoint.get("state_dict", checkpoint)

    # Asteroid's System stores model tensors with a "model." prefix.
    model_state = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }
    if not model_state:
        model_state = state_dict

    model.load_state_dict(model_state, strict=True)
    model.eval()
    return model
