"""Pin the numeric behavior of the fixed-order separation loss.

The loss is deliberately not permutation invariant, and it treats silent targets
differently from active ones. These tests fix both properties numerically so the
loss cannot drift while it is being moved between modules.
"""

from __future__ import annotations

import pytest
import torch

from train import (
    LOSS_REGISTRY,
    FixedOrderL1Loss,
    FixedOrderSISDRLoss,
    build_loss,
)


def test_perfect_prediction_scores_zero() -> None:
    targets = torch.zeros(1, 4, 16)
    targets[0, 0] = 0.5
    targets[0, 2] = -0.25

    loss = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=1.0)
    assert loss(targets.clone(), targets).item() == 0.0


def test_matches_hand_computed_value() -> None:
    # One active source (constant 1.0) and one silent source.
    targets = torch.stack([torch.ones(4), torch.zeros(4)]).unsqueeze(0)
    estimates = torch.stack([torch.full((4,), 0.5), torch.full((4,), 0.2)]).unsqueeze(0)

    # active MAE = |1.0 - 0.5| = 0.5; silent output energy = |0.2| = 0.2.
    loss = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=0.1)
    assert loss(estimates, targets).item() == pytest.approx(0.5 + 0.1 * 0.2)


def test_silence_weight_scales_only_the_silence_penalty() -> None:
    targets = torch.stack([torch.ones(4), torch.zeros(4)]).unsqueeze(0)
    estimates = torch.stack([torch.full((4,), 0.5), torch.full((4,), 0.2)]).unsqueeze(0)

    unweighted = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=0.0)(estimates, targets)
    weighted = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=1.0)(estimates, targets)

    assert unweighted.item() == pytest.approx(0.5)
    assert (weighted - unweighted).item() == pytest.approx(0.2)


def test_trims_estimates_to_the_shorter_length() -> None:
    """Conv-TasNet can return a few samples more than the target."""

    targets = torch.stack([torch.ones(8), torch.zeros(8)]).unsqueeze(0)
    estimates = torch.stack([torch.full((11,), 0.5), torch.full((11,), 0.2)]).unsqueeze(0)

    loss = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=0.1)
    trimmed = loss(estimates[..., :8], targets)

    assert loss(estimates, targets).item() == pytest.approx(trimmed.item())


def test_handles_all_active_and_all_silent_batches() -> None:
    """Neither branch of the active/silent split may divide by zero."""

    loss = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=1.0)

    all_active = torch.ones(1, 2, 4)
    assert torch.isfinite(loss(torch.zeros(1, 2, 4), all_active))

    all_silent = torch.zeros(1, 2, 4)
    assert torch.isfinite(loss(torch.full((1, 2, 4), 0.3), all_silent))


def test_uses_fixed_order_not_permutation_invariant() -> None:
    """Swapping two outputs must be penalized, unlike a PIT loss."""

    targets = torch.stack([torch.ones(4), torch.full((4,), -1.0)]).unsqueeze(0)
    swapped = targets.flip(dims=[1])

    loss = FixedOrderL1Loss(silence_threshold=1e-6, silence_weight=1.0)
    assert loss(swapped, targets).item() > 0.0


def test_registry_exposes_both_objectives() -> None:
    assert set(LOSS_REGISTRY) == {"fixed_order_l1", "fixed_order_sisdr"}


def test_build_loss_selects_the_configured_objective(base_config) -> None:
    assert isinstance(build_loss(base_config), FixedOrderL1Loss)

    base_config["loss"]["objective"] = "fixed_order_sisdr"
    assert isinstance(build_loss(base_config), FixedOrderSISDRLoss)


def test_unknown_objective_is_rejected(base_config) -> None:
    base_config["loss"]["objective"] = "not_a_loss"

    with pytest.raises(ValueError, match="Unknown loss.objective"):
        build_loss(base_config)


def test_sisdr_loss_rewards_perfect_reconstruction() -> None:
    """Scale invariance is the point: a rescaled estimate is still perfect."""

    torch.manual_seed(0)
    targets = torch.randn(1, 2, 512)
    loss = FixedOrderSISDRLoss(silence_threshold=1e-6, silence_weight=0.0)

    # Scale invariance is checked on a realistic estimate: a perfect one lands
    # in the epsilon floor of the SI-SDR formula, where differences are noise.
    estimate = targets + 0.3 * torch.randn_like(targets)
    assert loss(estimate, targets).item() == pytest.approx(
        loss(estimate * 4.0, targets).item(), abs=1e-3
    )

    assert loss(targets.clone(), targets).item() < -50.0
    assert loss(estimate, targets).item() > loss(targets.clone(), targets).item()


def test_sisdr_loss_still_penalizes_output_on_silent_sources() -> None:
    targets = torch.zeros(1, 2, 512)
    targets[0, 0] = torch.randn(512)

    quiet = FixedOrderSISDRLoss(silence_threshold=1e-6, silence_weight=1.0)(
        targets.clone(), targets
    )
    noisy_estimates = targets.clone()
    noisy_estimates[0, 1] = 0.3 * torch.ones(512)
    noisy = FixedOrderSISDRLoss(silence_threshold=1e-6, silence_weight=1.0)(
        noisy_estimates, targets
    )

    assert noisy.item() > quiet.item()
