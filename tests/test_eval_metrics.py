"""Scoring: active sources get SI-SDR, silent ones get judged on being quiet."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from core.manifest import SOURCE_NAMES
from eval import score_batch, summarize


def make_batch(
    estimates: torch.Tensor,
    targets: torch.Tensor,
    mixtures: torch.Tensor | None = None,
) -> pd.DataFrame:
    if mixtures is None:
        mixtures = targets.sum(dim=1)
    rows = score_batch(mixtures, estimates, targets, ["clip"], silence_threshold=1e-6)
    return pd.DataFrame(rows)


def test_one_row_per_clip_and_source() -> None:
    targets = torch.randn(2, len(SOURCE_NAMES), 64)
    rows = score_batch(
        targets.sum(dim=1),
        targets.clone(),
        targets,
        ["clip_a", "clip_b"],
        silence_threshold=1e-6,
    )

    assert len(rows) == 2 * len(SOURCE_NAMES)
    assert [row["source"] for row in rows[: len(SOURCE_NAMES)]] == list(SOURCE_NAMES)
    assert {row["clip_id"] for row in rows} == {"clip_a", "clip_b"}


def test_silent_sources_have_no_si_sdr() -> None:
    """SI-SDR is undefined against a silent reference, so it must be omitted."""

    targets = torch.zeros(1, len(SOURCE_NAMES), 64)
    targets[0, 0] = torch.randn(64)
    estimates = targets.clone()

    frame = make_batch(estimates, targets)

    assert frame.loc[frame["source"] == SOURCE_NAMES[0], "active"].item() is True
    assert frame.loc[frame["source"] == SOURCE_NAMES[0], "si_sdr_db"].notna().all()
    assert frame.loc[frame["source"] == SOURCE_NAMES[1], "si_sdr_db"].isna().all()


def test_perfect_separation_scores_high_si_sdr() -> None:
    targets = torch.randn(1, len(SOURCE_NAMES), 512)
    frame = make_batch(targets.clone(), targets)

    assert frame["active"].all()
    assert frame["si_sdr_db"].min() > 50.0
    assert frame["mae"].max() == pytest.approx(0.0, abs=1e-6)


def test_noisy_separation_scores_lower_than_perfect() -> None:
    targets = torch.randn(1, len(SOURCE_NAMES), 512)
    noisy = targets + 0.5 * torch.randn_like(targets)

    perfect = make_batch(targets.clone(), targets)["si_sdr_db"].mean()
    degraded = make_batch(noisy, targets)["si_sdr_db"].mean()

    assert degraded < perfect


def test_si_sdri_is_the_gain_over_the_unprocessed_mixture() -> None:
    targets = torch.randn(1, len(SOURCE_NAMES), 512)
    frame = make_batch(targets.clone(), targets)

    active = frame[frame["active"]]
    assert (
        active["si_sdri_db"]
        - (active["si_sdr_db"] - active["si_sdr_input_db"])
    ).abs().max() == pytest.approx(0.0, abs=1e-4)


def test_returning_the_mixture_unchanged_scores_zero_improvement() -> None:
    """The sanity floor: doing nothing must measure as doing nothing."""

    targets = torch.randn(1, len(SOURCE_NAMES), 512)
    mixtures = targets.sum(dim=1)
    passthrough = mixtures.unsqueeze(1).expand(-1, len(SOURCE_NAMES), -1)

    frame = make_batch(passthrough.clone(), targets, mixtures)

    assert frame["si_sdri_db"].abs().max() == pytest.approx(0.0, abs=1e-4)


def test_summary_reports_overall_and_per_source() -> None:
    """Headline stats come from a clip with two active sources."""

    targets = torch.zeros(1, len(SOURCE_NAMES), 512)
    targets[0, 0] = torch.randn(512)
    targets[0, 1] = torch.randn(512)
    frame = make_batch(targets.clone(), targets)

    summary = summarize(frame)

    assert summary["num_multi_source_clips"] == 1
    assert summary["num_single_source_clips"] == 0
    assert summary["active_stem_count"] == 2
    assert summary["silent_stem_count"] == len(SOURCE_NAMES) - 2
    assert set(summary["per_source"]) == set(SOURCE_NAMES)
    assert summary["per_source"][SOURCE_NAMES[0]]["mean_si_sdr_db"] > 50.0
    # A source that never appeared has nothing to average.
    assert summary["per_source"][SOURCE_NAMES[2]]["mean_si_sdr_db"] is None
    assert summary["per_source"][SOURCE_NAMES[2]]["mean_silent_output_rms"] == 0.0


def test_single_source_clips_are_reported_but_not_in_the_headline() -> None:
    """A clip with one active source has nothing to separate."""

    targets = torch.zeros(1, len(SOURCE_NAMES), 512)
    targets[0, 0] = torch.randn(512)
    frame = make_batch(targets.clone(), targets)

    summary = summarize(frame)

    assert summary["num_multi_source_clips"] == 0
    assert summary["num_single_source_clips"] == 1
    # Nothing qualifies for the headline, so it has no active stems...
    assert summary["active_stem_count"] == 0
    assert summary["mean_si_sdri_db"] is None
    # ...but the clip is still accounted for.
    assert summary["single_source"]["active_stem_count"] == 1
