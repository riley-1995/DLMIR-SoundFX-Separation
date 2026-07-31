"""Per-run identifiers, experiment directories, config snapshots, and logging.

Every training run gets an identifier of the form::

    <model>_<timestamp>[_<tag>]      convtasnet_20260729_181500_pretrained

and two directories derived from it::

    exp/<run_id>/     config.yml, best.ckpt, last.ckpt, predictions/, results.json
    logs/<run_id>/    TensorBoard event files, train.log, eval.log
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from asteroid.utils import parse_args_as_dict, prepare_parser_from_dict


DEFAULT_CONFIG_PATH = "conf/convtasnet.yml"

# Written by train.py so eval.py can find the most recent run without --run-id.
LATEST_RUN_FILENAME = "latest_run.txt"

LOGGER_NAME = "soundfx"


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        conf = yaml.safe_load(file)
    if not isinstance(conf, dict):
        raise ValueError("Configuration file must contain a YAML mapping")
    return conf


def parse_config_and_args(
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
    description: str | None = None,
    argv: list[str] | None = None,
) -> tuple[dict[str, Any], argparse.Namespace]:
    """Parse the CLI in two stages, exposing every config key as a flag.

    The first stage reads only ``--config`` so the file can be loaded; the
    second builds one flag per configuration key from that file. Any key can
    then be overridden on the command line::

        python train.py --config conf/convtasnet.yml --n_repeats 4 --batch_size 8

    Returns the configuration with overrides applied, plus the script's own
    arguments (``--config``, ``--tag``, ``--debug``, and so on).
    """

    base = argparse.ArgumentParser(add_help=False)
    base.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Configuration file. Every key in it also becomes a flag.",
    )
    if add_arguments is not None:
        add_arguments(base)

    # Stage one: find the config file without touching its keys yet.
    preliminary, _ = base.parse_known_args(argv)
    conf = load_config(preliminary.config)

    # Stage two: one argument group per config section, one flag per key.
    parser = prepare_parser_from_dict(
        conf,
        parser=argparse.ArgumentParser(description=description, parents=[base]),
    )

    grouped = parse_args_as_dict(parser, args=argv)
    args = argparse.Namespace(**grouped.pop("main_args"))
    grouped.pop("positional arguments", None)

    return grouped, args


def slugify(value: str) -> str:
    """Lowercase `value` and reduce it to filesystem-safe characters."""

    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def build_run_id(
    conf: dict[str, Any],
    tag: str | None = None,
    timestamp: datetime | None = None,
) -> str:
    """Compose `<model>_<timestamp>[_<tag>]` for this run."""

    timestamp = timestamp or datetime.now()
    model_name = str(conf["model"]["name"])

    parts = [slugify(model_name) or "model", timestamp.strftime("%Y%m%d_%H%M%S")]
    if tag:
        tag_slug = slugify(tag)
        if tag_slug:
            parts.append(tag_slug)
    return "_".join(parts)


@dataclass(frozen=True)
class RunPaths:
    """Locations used by a single run."""

    run_id: str
    exp_root: Path
    logs_root: Path
    run_dir: Path
    log_dir: Path

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.yml"

    @property
    def best_checkpoint(self) -> Path:
        return self.run_dir / "best.ckpt"

    @property
    def best_model(self) -> Path:
        """Self-describing weights: architecture arguments plus state dict."""

        return self.run_dir / "best_model.pth"

    @property
    def last_checkpoint(self) -> Path:
        return self.run_dir / "last.ckpt"

    @property
    def predictions_dir(self) -> Path:
        return self.run_dir / "predictions"

    @property
    def results_path(self) -> Path:
        return self.run_dir / "results.json"

    @property
    def metrics_path(self) -> Path:
        """Per-clip, per-source metrics, one row each."""

        return self.run_dir / "all_metrics.csv"


def run_paths(conf: dict[str, Any], run_id: str) -> RunPaths:
    """Resolve `exp/<run_id>` and `logs/<run_id>` from the config roots."""

    paths_conf = conf["paths"]
    exp_root = Path(paths_conf["exp_dir"])
    logs_root = Path(paths_conf["logs_dir"])
    return RunPaths(
        run_id=run_id,
        exp_root=exp_root,
        logs_root=logs_root,
        run_dir=exp_root / run_id,
        log_dir=logs_root / run_id,
    )


def git_commit() -> str | None:
    """Return the short commit of the working tree, or None outside a repo."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def write_run_config(
    paths: RunPaths,
    conf: dict[str, Any],
    timestamp: datetime,
    tag: str | None,
    debug: bool,
    config_source: str | Path,
) -> Path:
    """Snapshot the resolved config plus run metadata to `exp/<run_id>/config.yml`."""

    snapshot = {key: value for key, value in conf.items() if key != "run"}

    # Keep whatever the config already declared under `run` (the seed, for
    # instance) and layer this run's identity on top of it.
    snapshot["run"] = {
        **conf["run"],
        "name": paths.run_id,
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "tag": tag,
        "debug": debug,
        "git_commit": git_commit(),
        "config_source": str(config_source),
    }

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    with paths.config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(snapshot, file, sort_keys=False, default_flow_style=False)
    return paths.config_path


def record_latest_run(paths: RunPaths) -> None:
    """Point `exp/latest_run.txt` at this run for later evaluation."""

    paths.exp_root.mkdir(parents=True, exist_ok=True)
    (paths.exp_root / LATEST_RUN_FILENAME).write_text(
        f"{paths.run_id}\n",
        encoding="utf-8",
    )


def resolve_run_id(conf: dict[str, Any], run_id: str | None = None) -> str:
    """Return `run_id`, the last recorded run, or the newest run directory."""

    exp_root = Path(conf["paths"]["exp_dir"])

    if run_id:
        if not (exp_root / run_id).is_dir():
            raise FileNotFoundError(f"No run directory at {exp_root / run_id}")
        return run_id

    pointer = exp_root / LATEST_RUN_FILENAME
    if pointer.is_file():
        recorded = pointer.read_text(encoding="utf-8").strip()
        if recorded and (exp_root / recorded).is_dir():
            return recorded

    candidates = (
        sorted(
            (path for path in exp_root.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
        )
        if exp_root.is_dir()
        else []
    )
    if not candidates:
        raise FileNotFoundError(
            f"No run directories found in {exp_root}. "
            "Train a model first or pass --run-id."
        )
    return candidates[-1].name


def find_checkpoint(paths: RunPaths) -> Path:
    """Prefer the best checkpoint of a run, falling back to the last one."""

    for candidate in (paths.best_checkpoint, paths.last_checkpoint):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No best.ckpt or last.ckpt in {paths.run_dir}. "
        "Pass --checkpoint explicitly or train the model first."
    )


def setup_logging(log_dir: Path, filename: str) -> logging.Logger:
    """Log to the console and to `logs/<run_id>/<filename>`."""

    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_dir / filename, encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
