"""End-to-end checks that training and evaluation produce the run artifacts.

These actually train a tiny Conv-TasNet, so they are marked ``slow``:
``pytest -m "not slow"`` skips them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from helpers import SOURCES


@pytest.fixture
def config_file(base_config, tmp_path) -> Path:
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8")
    return path


def run_script(module, monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [f"{module.__name__}.py", *args])
    module.main()


@pytest.mark.slow
def test_fast_dev_run_exercises_the_debug_subset(config_file, monkeypatch) -> None:
    import train

    run_script(
        train,
        monkeypatch,
        "--config",
        str(config_file),
        "--debug",
        "--fast-dev-run",
    )


@pytest.mark.slow
def test_train_then_eval_writes_the_documented_run_artifacts(
    base_config,
    config_file,
    monkeypatch,
) -> None:
    import eval as eval_module
    import train

    run_script(train, monkeypatch, "--config", str(config_file), "--tag", "smoke")

    exp_root = Path(base_config["paths"]["exp_dir"])
    run_id = (exp_root / "latest_run.txt").read_text(encoding="utf-8").strip()
    run_dir = exp_root / run_id

    assert run_id.startswith("convtasnet_")
    assert run_id.endswith("_smoke")

    for artifact in ("config.yml", "best.ckpt", "last.ckpt", "best_model.pth"):
        assert (run_dir / artifact).is_file(), f"training should write {artifact}"

    log_dir = Path(base_config["paths"]["logs_dir"]) / run_id
    assert (log_dir / "train.log").is_file()

    # Evaluation defaults to the run recorded in latest_run.txt.
    run_script(eval_module, monkeypatch, "--config", str(config_file))

    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert results["run_id"] == run_id
    assert results["num_test_clips"] == 2
    assert set(results["per_source"]) == set(SOURCES)
    assert "single_source" in results

    metrics = pd.read_csv(run_dir / "all_metrics.csv")
    assert len(metrics) == 2 * len(SOURCES)  # one row per clip and source
    assert set(metrics["source"]) == set(SOURCES)
    # The improvement over the unprocessed mixture is what makes it readable.
    assert "si_sdri_db" in metrics.columns
    assert "si_sdr_input_db" in metrics.columns
    assert metrics.loc[metrics["active"], "si_sdri_db"].notna().all()

    assert (run_dir / "predictions").is_dir()
    assert (log_dir / "eval.log").is_file()


@pytest.mark.slow
def test_command_line_overrides_reach_the_saved_model(
    base_config,
    config_file,
    monkeypatch,
) -> None:
    """--n_filters must change the trained model, the snapshot, and the export."""

    import torch
    import yaml

    import train

    run_script(
        train,
        monkeypatch,
        "--config",
        str(config_file),
        "--tag",
        "wider",
        "--n_filters",
        "32",
    )

    exp_root = Path(base_config["paths"]["exp_dir"])
    run_id = (exp_root / "latest_run.txt").read_text(encoding="utf-8").strip()
    run_dir = exp_root / run_id

    snapshot = yaml.safe_load((run_dir / "config.yml").read_text(encoding="utf-8"))
    assert snapshot["model"]["n_filters"] == 32

    package = torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=False)
    assert package["model_args"]["n_filters"] == 32
    assert package["infos"]["sources"] == list(SOURCES)


@pytest.mark.slow
def test_eval_accepts_an_explicit_run_id(base_config, config_file, monkeypatch) -> None:
    import eval as eval_module
    import train

    run_script(train, monkeypatch, "--config", str(config_file), "--tag", "explicit")

    exp_root = Path(base_config["paths"]["exp_dir"])
    run_id = (exp_root / "latest_run.txt").read_text(encoding="utf-8").strip()

    run_script(eval_module, monkeypatch, "--config", str(config_file), "--run-id", run_id)

    results = json.loads((exp_root / run_id / "results.json").read_text(encoding="utf-8"))
    assert results["run_id"] == run_id
