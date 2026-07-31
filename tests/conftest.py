"""Fixtures shared by the test suite.

Tests import the project directly (``from core.dataset import ...``), so the
repository root has to be on the import path. Adding it here keeps that setup
in one place and makes plain ``pytest`` behave the same as ``python -m pytest``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from helpers import build_dataset  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: end-to-end tests that actually train a model",
    )


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> dict:
    """A complete clips directory plus manifest, built once per session."""

    return build_dataset(tmp_path_factory.mktemp("soundfx_data"))


@pytest.fixture
def base_config(synthetic_dataset, tmp_path) -> dict:
    """A minimal but complete config pointed at the synthetic dataset."""

    return {
        "data": {
            "manifest_path": str(synthetic_dataset["manifest_path"]),
            "clips_dir": str(synthetic_dataset["clips_dir"]),
            "sample_rate": synthetic_dataset["sample_rate"],
            "chunk_seconds": 0.5,
            "resample": False,
            "silence_threshold": 1e-6,
        },
        "model": {
            "name": "ConvTasNet",
            "n_blocks": 2,
            "n_repeats": 2,
            "n_filters": 16,
            "kernel_size": 16,
            "causal": False,
        },
        "training": {
            "batch_size": 2,
            "num_workers": 0,
            "epochs": 1,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "gradient_clip_val": 5.0,
            "reduce_lr_patience": 0,
            "early_stop_patience": 0,
            "accelerator": "cpu",
            "devices": 1,
            "precision": "32-true",
            "log_every_n_steps": 10,
        },
        "loss": {"objective": "fixed_order_l1", "silence_weight": 1.0},
        "evaluation": {
            "eval_num_workers": 0,
            "save_predictions": True,
            "max_prediction_examples": 1,
        },
        "preprocessing": {
            "train_fraction": 0.8,
            "val_fraction": 0.1,
            "test_fraction": 0.1,
            "debug_size": 2,
            "split_seed": 42,
        },
        "paths": {
            "exp_dir": str(tmp_path / "exp"),
            "logs_dir": str(tmp_path / "logs"),
        },
        "run": {"seed": 7},
    }
