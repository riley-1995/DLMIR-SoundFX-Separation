"""Pin run identifiers, run directories, config snapshots, and run resolution."""

from __future__ import annotations

from datetime import datetime

import pytest
import yaml

from core.experiment import (
    build_run_id,
    find_checkpoint,
    record_latest_run,
    resolve_run_id,
    run_paths,
    slugify,
    write_run_config,
)


TIMESTAMP = datetime(2026, 7, 29, 18, 15, 0)


def test_run_id_uses_model_and_timestamp(base_config) -> None:
    assert build_run_id(base_config, timestamp=TIMESTAMP) == "convtasnet_20260729_181500"


def test_run_id_appends_a_tag_when_given(base_config) -> None:
    run_id = build_run_id(base_config, tag="pretrained", timestamp=TIMESTAMP)
    assert run_id == "convtasnet_20260729_181500_pretrained"


def test_run_id_slugifies_awkward_tags(base_config) -> None:
    run_id = build_run_id(base_config, tag="My Run 2!", timestamp=TIMESTAMP)
    assert run_id == "convtasnet_20260729_181500_my-run-2"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("ConvTasNet", "convtasnet"), ("Wave-U-Net", "wave-u-net"), ("  a  b ", "a-b")],
)
def test_slugify(value: str, expected: str) -> None:
    assert slugify(value) == expected


def test_run_paths_derive_from_the_configured_roots(base_config) -> None:
    paths = run_paths(base_config, "run-a")

    assert paths.run_dir == paths.exp_root / "run-a"
    assert paths.log_dir == paths.logs_root / "run-a"
    assert paths.best_checkpoint.name == "best.ckpt"
    assert paths.last_checkpoint.name == "last.ckpt"
    assert paths.results_path.name == "results.json"
    assert paths.predictions_dir.name == "predictions"


def test_snapshot_records_run_metadata_and_keeps_section_order(base_config) -> None:
    paths = run_paths(base_config, "run-a")
    write_run_config(
        paths,
        base_config,
        timestamp=TIMESTAMP,
        tag="baseline",
        debug=True,
        config_source="conf/convtasnet.yml",
    )

    snapshot = yaml.safe_load(paths.config_path.read_text(encoding="utf-8"))

    assert list(snapshot)[-1] == "run", "run metadata belongs at the end of the file"
    assert snapshot["run"]["name"] == "run-a"
    assert snapshot["run"]["timestamp"] == "2026-07-29T18:15:00"
    assert snapshot["run"]["tag"] == "baseline"
    assert snapshot["run"]["debug"] is True
    assert "git_commit" in snapshot["run"]
    assert snapshot["data"]["sample_rate"] == base_config["data"]["sample_rate"]


def test_explicit_run_id_wins_and_must_exist(base_config) -> None:
    paths = run_paths(base_config, "run-a")
    paths.run_dir.mkdir(parents=True)

    assert resolve_run_id(base_config, "run-a") == "run-a"
    with pytest.raises(FileNotFoundError):
        resolve_run_id(base_config, "missing")


def test_latest_run_pointer_is_preferred_over_directory_times(base_config) -> None:
    for name in ("run-a", "run-b"):
        run_paths(base_config, name).run_dir.mkdir(parents=True)

    record_latest_run(run_paths(base_config, "run-a"))
    assert resolve_run_id(base_config) == "run-a"


def test_newest_directory_is_the_fallback(base_config) -> None:
    older = run_paths(base_config, "run-a")
    newer = run_paths(base_config, "run-b")
    older.run_dir.mkdir(parents=True)
    newer.run_dir.mkdir(parents=True)
    import os

    os.utime(older.run_dir, (1_000, 1_000))
    os.utime(newer.run_dir, (2_000, 2_000))

    assert resolve_run_id(base_config) == "run-b"


def test_resolution_fails_clearly_when_nothing_was_trained(base_config) -> None:
    with pytest.raises(FileNotFoundError, match="No run directories"):
        resolve_run_id(base_config)


def test_best_checkpoint_is_preferred_over_last(base_config) -> None:
    paths = run_paths(base_config, "run-a")
    paths.run_dir.mkdir(parents=True)
    paths.last_checkpoint.touch()

    assert find_checkpoint(paths) == paths.last_checkpoint

    paths.best_checkpoint.touch()
    assert find_checkpoint(paths) == paths.best_checkpoint


def test_missing_checkpoints_report_the_run_directory(base_config) -> None:
    paths = run_paths(base_config, "run-a")
    paths.run_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="best.ckpt or last.ckpt"):
        find_checkpoint(paths)
