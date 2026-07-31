#!/usr/bin/env python3
"""Compare finished runs side by side.

    python compare.py                       # every evaluated run in exp/
    python compare.py --sources             # add a column per source
    python compare.py exp/a/results.json exp/b/results.json

Runs are comparable because they share one pipeline: the same dataset, loss,
and metrics, differing only in the configuration each was trained with.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from core.experiment import DEFAULT_CONFIG_PATH, load_config
from core.manifest import SOURCE_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        nargs="*",
        type=Path,
        help="results.json files. Defaults to every run under the configured exp/.",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--sources",
        action="store_true",
        help="Show SI-SDRi per source instead of the overall average only.",
    )
    parser.add_argument(
        "--group-by",
        choices=("tag",),
        default=None,
        help="Aggregate runs sharing a tag into mean +/- std across seeds.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Also write the table to this CSV file.",
    )
    return parser.parse_args()


def find_results(paths: list[Path], config_path: str) -> list[Path]:
    if paths:
        return paths
    exp_root = Path(load_config(config_path)["paths"]["exp_dir"])
    return sorted(exp_root.glob("*/results.json"))


def run_identity(results_path: Path) -> tuple[str | None, int | None]:
    """Read the tag and seed this run was trained with, from its own snapshot."""

    config_path = results_path.parent / "config.yml"
    if not config_path.is_file():
        return None, None
    run_conf = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("run", {})
    return run_conf.get("tag"), run_conf.get("seed")


def summarize_run(path: Path) -> dict[str, object]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    tag, seed = run_identity(path)
    row = {
        "run_id": summary["run_id"],
        "tag": tag,
        "seed": seed,
        "clips": summary["num_multi_source_clips"],
        # SI-SDRi is the honest headline: how much better than the mixture.
        "si_sdri_db": summary["median_si_sdri_db"],
        "si_sdri_mean": summary["mean_si_sdri_db"],
        "si_sdr_db": summary["median_si_sdr_db"],
        "silent_rms": summary["mean_silent_output_rms"],
        "rtf": summary["real_time_factor"],
    }
    for source_name in SOURCE_NAMES:
        value = summary["per_source"][source_name]["median_si_sdri_db"]
        row[f"si_sdri_{source_name}"] = float("nan") if value is None else value
    return row


def aggregate_seeds(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse runs sharing a tag into mean +/- std, so seed noise is visible."""

    if frame["tag"].isna().all():
        raise ValueError("No run recorded a tag; train with --tag to group runs.")

    # Averaging seed numbers would be meaningless; their count is the point.
    numeric = [c for c in frame.select_dtypes("number").columns if c != "seed"]
    grouped = frame.groupby("tag", dropna=False)

    out = grouped[numeric].mean().round(3)
    out.insert(0, "seeds", grouped.size())
    for column in ("si_sdri_db", "si_sdr_db"):
        out[f"{column}_std"] = grouped[column].std().round(3)
    return out.reset_index()


def main() -> int:
    args = parse_args()
    results = find_results(args.results, args.config)
    if not results:
        print("No evaluated runs found. Run eval.py first.")
        return 1

    frame = pd.DataFrame([summarize_run(path) for path in results])

    if not args.sources:
        per_source_columns = {f"si_sdri_{source}" for source in SOURCE_NAMES}
        frame = frame[[c for c in frame.columns if c not in per_source_columns]]

    if args.group_by == "tag":
        frame = aggregate_seeds(frame)

    frame = frame.sort_values("si_sdri_db", ascending=False, na_position="last")

    print(frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    if args.csv:
        frame.to_csv(args.csv, index=False)
        print(f"\nWritten to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
