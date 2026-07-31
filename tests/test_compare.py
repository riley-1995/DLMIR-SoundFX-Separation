"""Comparing runs: one row per run, best first."""

from __future__ import annotations

import json

import pytest

from compare import find_results, summarize_run
from core.manifest import SOURCE_NAMES


def write_results(run_dir, run_id, si_sdr) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "num_multi_source_clips": 3,
                "median_si_sdri_db": si_sdr,
                "mean_si_sdri_db": si_sdr,
                "median_si_sdr_db": si_sdr,
                "mean_silent_output_rms": 0.01,
                "real_time_factor": 0.5,
                "per_source": {
                    source: {"median_si_sdri_db": si_sdr} for source in SOURCE_NAMES
                },
            }
        ),
        encoding="utf-8",
    )


def test_summarized_row_carries_overall_and_per_source_scores(tmp_path) -> None:
    write_results(tmp_path / "run-a", "run-a", si_sdr=7.5)

    row = summarize_run(tmp_path / "run-a" / "results.json")

    assert row["run_id"] == "run-a"
    assert row["si_sdri_db"] == 7.5
    assert row[f"si_sdri_{SOURCE_NAMES[0]}"] == 7.5


def test_defaults_to_every_evaluated_run(base_config, tmp_path) -> None:
    import yaml

    exp_root = tmp_path / "exp"
    write_results(exp_root / "run-a", "run-a", si_sdr=1.0)
    write_results(exp_root / "run-b", "run-b", si_sdr=2.0)
    (exp_root / "run-c").mkdir()  # trained but never evaluated

    base_config["paths"]["exp_dir"] = str(exp_root)
    config_path = tmp_path / "conf.yml"
    config_path.write_text(yaml.safe_dump(base_config), encoding="utf-8")

    found = find_results([], str(config_path))

    assert [path.parent.name for path in found] == ["run-a", "run-b"]


def test_explicit_paths_win(tmp_path) -> None:
    write_results(tmp_path / "run-a", "run-a", si_sdr=1.0)
    explicit = tmp_path / "run-a" / "results.json"

    assert find_results([explicit], "unused.yml") == [explicit]


def test_group_by_tag_aggregates_seeds(tmp_path) -> None:
    """Three seeds of one config collapse into a mean and a spread."""

    import pandas as pd

    from compare import aggregate_seeds

    frame = pd.DataFrame(
        [
            {"run_id": "r1", "tag": "baseline", "seed": 1, "si_sdri_db": 5.0, "si_sdr_db": 8.0},
            {"run_id": "r2", "tag": "baseline", "seed": 2, "si_sdri_db": 7.0, "si_sdr_db": 9.0},
            {"run_id": "r3", "tag": "wider", "seed": 1, "si_sdri_db": 6.0, "si_sdr_db": 8.5},
        ]
    )

    out = aggregate_seeds(frame).set_index("tag")

    assert out.loc["baseline", "seeds"] == 2
    assert out.loc["baseline", "si_sdri_db"] == 6.0
    assert out.loc["baseline", "si_sdri_db_std"] == pytest.approx(1.414, abs=1e-3)
    assert out.loc["wider", "seeds"] == 1
