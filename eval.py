"""Evaluate a trained separation model on the test split.

Writes two files into the run directory:

    results.json      overall and per-source summary
    all_metrics.csv   one row per clip and source, for your own analysis
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torchaudio
from asteroid.losses import singlesrc_neg_sisdr
from torch.utils.data import DataLoader

from core.dataset import SoundEffectsDataset, is_active
from core.experiment import (
    RunPaths,
    find_checkpoint,
    parse_config_and_args,
    resolve_run_id,
    run_paths,
    setup_logging,
)
from core.manifest import SOURCE_NAMES
from core.models import load_model, load_model_from_lightning_checkpoint


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run to evaluate. Defaults to the most recently trained run.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Model to evaluate. Defaults to best_model.pth in the run directory, "
            "falling back to the Lightning checkpoints."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Evaluate only test rows with is_debug=1.",
    )


def resolve_model(
    conf: dict[str, Any],
    paths: RunPaths,
    checkpoint_arg: Path | None,
    device: torch.device,
) -> tuple[torch.nn.Module, Path]:
    """Load the run's model, preferring the self-describing best_model.pth.

    Rebuilding from the live config is the fallback, and it only succeeds if
    that config still describes the architecture that was trained.
    """

    path = checkpoint_arg
    if path is None and paths.best_model.is_file():
        path = paths.best_model
    if path is None:
        path = find_checkpoint(paths)

    if path.suffix == ".pth":
        return load_model(path, map_location=device).to(device), path
    return (
        load_model_from_lightning_checkpoint(conf, path, map_location=device).to(device),
        path,
    )


def score_batch(
    mixtures: torch.Tensor,
    estimates: torch.Tensor,
    targets: torch.Tensor,
    clip_ids: list[str],
    silence_threshold: float,
) -> list[dict[str, Any]]:
    """Score one batch, returning a row per clip and source.

    Active and silent sources need different measures: SI-SDR is undefined for a
    silent reference, so silent sources are judged on how quiet the output is.

    Every active source is also scored against the unprocessed mixture. That
    input score is what makes the numbers meaningful: SI-SDRi says how much
    separation improved on doing nothing, where raw SI-SDR only says how easy
    the mixture happened to be.
    """

    batch_size, num_sources, length = estimates.shape

    active = is_active(targets, silence_threshold)
    mae = (estimates - targets).abs().mean(dim=-1)
    output_rms = estimates.square().mean(dim=-1).sqrt()
    active_per_clip = active.sum(dim=-1)

    flat_targets = targets.reshape(-1, length)
    # singlesrc_neg_sisdr works on (batch, time); values for silent references
    # are meaningless and get dropped below.
    si_sdr = -singlesrc_neg_sisdr(
        estimates.reshape(-1, length),
        flat_targets,
    ).reshape(batch_size, num_sources)
    # The "do nothing" baseline: hand the mixture back as every estimate.
    si_sdr_input = -singlesrc_neg_sisdr(
        mixtures.unsqueeze(1).expand(-1, num_sources, -1).reshape(-1, length),
        flat_targets,
    ).reshape(batch_size, num_sources)

    rows = []
    for item in range(batch_size):
        for index, source_name in enumerate(SOURCE_NAMES):
            source_active = bool(active[item, index].item())
            rows.append(
                {
                    "clip_id": clip_ids[item],
                    "source": source_name,
                    "num_active_sources": int(active_per_clip[item].item()),
                    "active": source_active,
                    "mae": float(mae[item, index].item()),
                    "output_rms": float(output_rms[item, index].item()),
                    "si_sdr_db": (
                        float(si_sdr[item, index].item()) if source_active else None
                    ),
                    "si_sdr_input_db": (
                        float(si_sdr_input[item, index].item())
                        if source_active
                        else None
                    ),
                    "si_sdri_db": (
                        float((si_sdr - si_sdr_input)[item, index].item())
                        if source_active
                        else None
                    ),
                }
            )
    return rows


def save_prediction(
    clip_dir: Path,
    mixture: torch.Tensor,
    estimates: torch.Tensor,
    targets: torch.Tensor,
    sample_rate: int,
) -> None:
    """Write the mixture plus every estimated and reference stem for one clip."""

    clip_dir.mkdir(parents=True, exist_ok=True)
    torchaudio.save(clip_dir / "mixture.wav", mixture.cpu().unsqueeze(0), sample_rate)
    for index, source_name in enumerate(SOURCE_NAMES):
        torchaudio.save(
            clip_dir / f"estimate_{source_name}.wav",
            estimates[index].cpu().unsqueeze(0),
            sample_rate,
        )
        torchaudio.save(
            clip_dir / f"target_{source_name}.wav",
            targets[index].cpu().unsqueeze(0),
            sample_rate,
        )


def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset: SoundEffectsDataset,
    device: torch.device,
    conf: dict[str, Any],
    predictions_dir: Path | None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Separate every test clip, scoring it and optionally saving the audio."""

    silence_threshold = float(conf["data"]["silence_threshold"])
    sample_rate = int(conf["data"]["sample_rate"])
    max_predictions = int(conf["evaluation"]["max_prediction_examples"])

    rows: list[dict[str, Any]] = []
    inference_seconds = 0.0
    audio_seconds = 0.0
    saved = 0
    position = 0

    model.eval()
    with torch.inference_mode():
        # The loader is unshuffled, so clips arrive in manifest order.
        for mixtures, targets in loader:
            mixtures = mixtures.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            estimates = model(mixtures)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - start

            # Conv-TasNet can return a few samples more than the target.
            length = min(estimates.shape[-1], targets.shape[-1])
            estimates = estimates[..., :length]
            targets = targets[..., :length]
            mixtures = mixtures[..., :length]
            audio_seconds += mixtures.shape[0] * length / sample_rate

            clip_ids = [
                dataset.record(position + item).clip_id
                for item in range(mixtures.shape[0])
            ]
            rows.extend(
                score_batch(mixtures, estimates, targets, clip_ids, silence_threshold)
            )

            if predictions_dir is not None:
                for item, clip_id in enumerate(clip_ids):
                    if saved >= max_predictions:
                        break
                    save_prediction(
                        predictions_dir / clip_id,
                        mixtures[item],
                        estimates[item],
                        targets[item],
                        sample_rate,
                    )
                    saved += 1

            position += mixtures.shape[0]

    timing = {
        "inference_seconds": inference_seconds,
        "audio_seconds": audio_seconds,
        "real_time_factor": inference_seconds / audio_seconds if audio_seconds else None,
    }
    return pd.DataFrame(rows), timing


def mean_or_none(values: pd.Series) -> float | None:
    return float(values.mean()) if len(values) else None


def median_or_none(values: pd.Series) -> float | None:
    return float(values.median()) if len(values) else None


def score_block(rows: pd.DataFrame) -> dict[str, Any]:
    """Summarize one slice of the metric table.

    Medians sit next to means deliberately: a clip whose mixture is already
    almost the target produces an enormous input score, and a single such clip
    can move the mean by tens of dB.
    """

    active = rows[rows["active"]]
    silent = rows[~rows["active"]]

    return {
        "active_stem_count": int(len(active)),
        "silent_stem_count": int(len(silent)),
        "mean_si_sdri_db": mean_or_none(active["si_sdri_db"]),
        "median_si_sdri_db": median_or_none(active["si_sdri_db"]),
        "mean_si_sdr_db": mean_or_none(active["si_sdr_db"]),
        "median_si_sdr_db": median_or_none(active["si_sdr_db"]),
        "mean_si_sdr_input_db": mean_or_none(active["si_sdr_input_db"]),
        "mean_active_mae": mean_or_none(active["mae"]),
        "mean_silent_output_rms": mean_or_none(silent["output_rms"]),
    }


def summarize(metrics: pd.DataFrame) -> dict[str, Any]:
    """Reduce the per-clip table to headline, per-source, and single-source stats.

    Clips carrying a single active source are excluded from the headline: the
    mixture already is the target, so there is nothing to separate and the input
    score approaches infinity. They are reported on their own rather than
    dropped, so the behaviour stays visible.
    """

    multi_source = metrics[metrics["num_active_sources"] >= 2]
    single_source = metrics[metrics["num_active_sources"] < 2]

    summary: dict[str, Any] = {
        "num_multi_source_clips": int(multi_source["clip_id"].nunique()),
        "num_single_source_clips": int(single_source["clip_id"].nunique()),
        **score_block(multi_source),
        "per_source": {
            source_name: score_block(
                multi_source[multi_source["source"] == source_name]
            )
            for source_name in SOURCE_NAMES
        },
        "single_source": {
            "note": "Nothing to separate; excluded from the headline metrics.",
            **score_block(single_source),
        },
    }

    return summary


def main() -> None:
    conf, args = parse_config_and_args(
        add_arguments,
        description="Evaluate a trained separation model on the test split.",
    )

    data_conf = conf["data"]
    eval_conf = conf["evaluation"]

    checkpoint_arg = Path(args.checkpoint) if args.checkpoint is not None else None

    # An explicit checkpoint names its own run, so results land beside it.
    if args.run_id is None and checkpoint_arg is not None:
        run_id = checkpoint_arg.parent.name
        paths = replace(run_paths(conf, run_id), run_dir=checkpoint_arg.parent)
    else:
        run_id = resolve_run_id(conf, args.run_id)
        paths = run_paths(conf, run_id)

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths.log_dir, "eval.log")
    logger.info("Run id: %s", run_id)

    # Score whole clips rather than an excerpt, so no part of the test set goes
    # unmeasured. Clip lengths vary, so they cannot be batched.
    dataset = SoundEffectsDataset(
        manifest_path=data_conf["manifest_path"],
        clips_dir=data_conf["clips_dir"],
        split="test",
        sample_rate=int(data_conf["sample_rate"]),
        chunk_seconds=None,
        random_crop=False,
        debug_only=args.debug,
        resample=bool(data_conf["resample"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(eval_conf["eval_num_workers"]),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(eval_conf["eval_num_workers"]) > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_path = resolve_model(conf, paths, checkpoint_arg, device)
    logger.info("Model: %s", model_path)

    save_predictions = bool(eval_conf["save_predictions"])
    metrics, timing = run_inference(
        model=model,
        loader=loader,
        dataset=dataset,
        device=device,
        conf=conf,
        predictions_dir=paths.predictions_dir if save_predictions else None,
    )

    summary = {
        "run_id": run_id,
        "model": str(model_path),
        "debug": args.debug,
        "num_test_clips": len(dataset),
        "sample_rate": int(data_conf["sample_rate"]),
        "mean_clip_seconds": (
            timing["audio_seconds"] / len(dataset) if len(dataset) else None
        ),
        **summarize(metrics),
        **timing,
    }

    paths.results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metrics.to_csv(paths.metrics_path, index=False)

    logger.info("Results:\n%s", json.dumps(summary, indent=2))
    logger.info("Summary: %s", paths.results_path)
    logger.info("Per-clip metrics: %s", paths.metrics_path)
    if save_predictions:
        logger.info("Predictions: %s", paths.predictions_dir)


if __name__ == "__main__":
    main()
