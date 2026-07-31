"""Pin the dataset contract: shapes, cropping, filtering, and shared scaling."""

from __future__ import annotations

import pytest
import torch

from core.dataset import SoundEffectsDataset
from core.manifest import SOURCE_NAMES
from helpers import SOURCES, write_wav


def make_dataset(synthetic_dataset, split="train", **overrides):
    args = {
        "manifest_path": synthetic_dataset["manifest_path"],
        "clips_dir": synthetic_dataset["clips_dir"],
        "split": split,
        "sample_rate": synthetic_dataset["sample_rate"],
        "chunk_seconds": 0.5,
        "random_crop": False,
    }
    args.update(overrides)
    return SoundEffectsDataset(**args)


def test_source_order_is_fixed() -> None:
    """Output channel order is a contract shared with the manifest and README."""

    assert SOURCE_NAMES == SOURCES


def test_returns_mixture_and_stacked_targets(synthetic_dataset) -> None:
    dataset = make_dataset(synthetic_dataset)
    mixture, targets = dataset[0]

    chunk_samples = int(synthetic_dataset["sample_rate"] * 0.5)
    assert mixture.shape == (chunk_samples,)
    assert targets.shape == (len(SOURCE_NAMES), chunk_samples)
    assert mixture.dtype == torch.float32


def test_filters_rows_by_split(synthetic_dataset) -> None:
    assert len(make_dataset(synthetic_dataset, split="train")) == 4
    assert len(make_dataset(synthetic_dataset, split="val")) == 2
    assert len(make_dataset(synthetic_dataset, split="test")) == 2


def test_debug_only_keeps_flagged_rows(synthetic_dataset) -> None:
    """Two of the four training clips carry is_debug=1."""

    assert len(make_dataset(synthetic_dataset, debug_only=True)) == 2
    assert len(make_dataset(synthetic_dataset, split="val", debug_only=True)) == 1


def test_empty_split_is_rejected(synthetic_dataset) -> None:
    with pytest.raises(ValueError, match="No manifest rows matched"):
        make_dataset(synthetic_dataset, split="nonexistent")


def test_center_crop_is_deterministic(synthetic_dataset) -> None:
    dataset = make_dataset(synthetic_dataset, random_crop=False)
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert torch.equal(first, second)


def test_chunk_seconds_none_returns_whole_clips(synthetic_dataset) -> None:
    """Evaluation scores entire clips, so no part of the test set goes unseen."""

    dataset = make_dataset(synthetic_dataset, split="test", chunk_seconds=None)
    mixture, targets = dataset[0]

    assert mixture.shape == (synthetic_dataset["num_samples"],)
    assert targets.shape == (len(SOURCE_NAMES), synthetic_dataset["num_samples"])


def test_short_clips_are_padded(synthetic_dataset) -> None:
    """Asking for a longer chunk than the clip pads with silence at the end."""

    dataset = make_dataset(synthetic_dataset, chunk_seconds=2.0)
    mixture, targets = dataset[0]

    chunk_samples = synthetic_dataset["sample_rate"] * 2
    assert mixture.shape == (chunk_samples,)
    # The clip is 1 s long, so the second half must be exactly zero.
    assert torch.count_nonzero(mixture[synthetic_dataset["num_samples"] :]) == 0
    assert torch.count_nonzero(targets[:, synthetic_dataset["num_samples"] :]) == 0


def test_mixture_is_peak_normalized(synthetic_dataset) -> None:
    """Levels are made consistent across clips, not left to the source material."""

    dataset = make_dataset(synthetic_dataset)
    mixture, _ = dataset[0]

    assert mixture.abs().max() == pytest.approx(1.0)


def test_stems_share_the_mixture_scale(synthetic_dataset) -> None:
    """Stems are never normalized independently: they still sum to the mixture."""

    dataset = make_dataset(synthetic_dataset)
    mixture, targets = dataset[0]

    # Normalization amplifies the stored audio and its PCM16 quantization error
    # by the same factor, so the residual is compared relative to the signal
    # rather than against a fixed absolute tolerance.
    residual = (targets.sum(dim=0) - mixture).abs().max()
    assert residual < 1e-3 * mixture.square().mean().sqrt()


def test_absent_sources_stay_silent(synthetic_dataset) -> None:
    dataset = make_dataset(synthetic_dataset)
    _, targets = dataset[0]

    record = dataset.record(0)
    for source_index, source in enumerate(SOURCE_NAMES):
        if not record.has(source):
            assert torch.count_nonzero(targets[source_index]) == 0
        else:
            assert torch.count_nonzero(targets[source_index]) > 0


def test_missing_manifest_columns_are_rejected(synthetic_dataset, tmp_path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("clip_id,split\nclip000000_group000000,train\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        make_dataset(synthetic_dataset, manifest_path=broken)


def test_sample_rate_mismatch_is_rejected_unless_resampling(
    synthetic_dataset,
    tmp_path,
) -> None:
    """A silently resampled stem would break alignment with the other stems."""

    clips_dir = tmp_path / "clips"
    clip_dir = clips_dir / synthetic_dataset["rows"][0]["clip_id"]
    clip_dir.mkdir(parents=True)
    for name in ("mix", *SOURCES):
        write_wav(clip_dir / f"{name}.wav", torch.zeros(16_000), sample_rate=16_000)

    with pytest.raises(ValueError, match="Expected 8000 Hz"):
        make_dataset(synthetic_dataset, clips_dir=clips_dir)[0]

    mixture, _ = make_dataset(synthetic_dataset, clips_dir=clips_dir, resample=True)[0]
    assert mixture.shape == (int(synthetic_dataset["sample_rate"] * 0.5),)
