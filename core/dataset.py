"""Runtime dataset for fixed-order sound-effect source separation.

The dataset contract — source order, stem filenames, manifest columns — lives in
[core/manifest.py](core/manifest.py); this module only turns it into tensors.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

from core.manifest import (
    FILE_NAMES,
    SOURCE_NAMES,
    ClipRecord,
    read_manifest,
    select_records,
)


def is_active(waveform: torch.Tensor, silence_threshold: float) -> torch.Tensor:
    """Whether a source carries signal, judged by mean-square energy.

    Accepts any shape ending in time and drops that dimension, so it works for a
    single stem or a whole batch of them. This is the one definition of the
    active/silent split, which decides whether a stem is scored on how well it
    was reconstructed or on how quiet it was kept.
    """

    return waveform.square().mean(dim=-1) > silence_threshold


class SoundEffectsDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load mixtures and the four fixed-order source stems from a manifest.

    Args:
        manifest_path: CSV containing the required manifest columns.
        clips_dir: Directory containing one subdirectory per ``clip_id``.
        split: Manifest split to load, such as ``train``, ``val``, or ``test``.
        sample_rate: Required audio sample rate.
        chunk_seconds: Length of each returned example, or None to return whole
            clips uncropped. Full clips have varying lengths, so a loader over
            them needs ``batch_size=1``.
        random_crop: Select a random crop when a clip is longer than one chunk.
        debug_only: Keep only rows whose ``is_debug`` value is true.
        resample: Resample mismatched files instead of raising an error.
        seed: Seed for the crop generator, so runs are reproducible.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        clips_dir: str | Path,
        split: str,
        sample_rate: int = 16_000,
        chunk_seconds: float | None = 4.0,
        random_crop: bool = False,
        debug_only: bool = False,
        resample: bool = False,
        seed: int = 0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.clips_dir = Path(clips_dir)
        self.split = split
        self.sample_rate = sample_rate
        self.chunk_samples = (
            None if chunk_seconds is None else round(sample_rate * chunk_seconds)
        )
        self.random_crop = random_crop
        self.debug_only = debug_only
        self.resample = resample

        # A dedicated generator keeps crop selection reproducible and independent
        # of any other use of the global RNG.
        self.generator = torch.Generator().manual_seed(seed)

        if self.chunk_samples is not None and self.chunk_samples <= 0:
            raise ValueError("chunk_seconds must produce at least one sample")
        if not self.clips_dir.is_dir():
            raise FileNotFoundError(f"Clips directory not found: {self.clips_dir}")

        self.records = select_records(
            read_manifest(self.manifest_path),
            split=split,
            debug_only=debug_only,
        )
        if not self.records:
            mode = f"split={split!r}, debug_only={debug_only}"
            raise ValueError(f"No manifest rows matched {mode}")

    def get_infos(self) -> dict[str, object]:
        """Describe the dataset, for embedding in saved model checkpoints."""

        return {
            "dataset": "soundfx",
            "split": self.split,
            "sources": list(SOURCE_NAMES),
            "sample_rate": self.sample_rate,
            "chunk_samples": self.chunk_samples,
            "num_clips": len(self.records),
        }

    def __len__(self) -> int:
        return len(self.records)

    def record(self, index: int) -> ClipRecord:
        return self.records[index]

    def _load_mono(self, path: Path) -> torch.Tensor:
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        waveform, source_rate = torchaudio.load(path)
        waveform = waveform.to(torch.float32)

        # Conv-TasNet receives mono waveforms with shape [time].
        waveform = waveform.mean(dim=0)

        if source_rate != self.sample_rate:
            if not self.resample:
                raise ValueError(
                    f"Expected {self.sample_rate} Hz but found {source_rate} Hz: {path}"
                )
            waveform = torchaudio.functional.resample(
                waveform,
                source_rate,
                self.sample_rate,
            )

        return waveform

    def _choose_start(self, length: int) -> int:
        if self.chunk_samples is None or length <= self.chunk_samples:
            return 0
        if self.random_crop:
            return int(
                torch.randint(
                    0,
                    length - self.chunk_samples + 1,
                    (1,),
                    generator=self.generator,
                ).item()
            )

        # Deterministic center crop for validation and testing.
        return (length - self.chunk_samples) // 2

    def _crop_or_pad(self, waveform: torch.Tensor, start: int) -> torch.Tensor:
        if self.chunk_samples is None:
            return waveform

        waveform = waveform[start : start + self.chunk_samples]
        padding = self.chunk_samples - waveform.numel()
        if padding > 0:
            waveform = F.pad(waveform, (0, padding))
        return waveform

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clip_dir = self.clips_dir / self.records[index].clip_id

        mixture = self._load_mono(clip_dir / FILE_NAMES["mixture"])
        targets = [
            self._load_mono(clip_dir / FILE_NAMES[source])
            for source in SOURCE_NAMES
        ]

        # All files should already be aligned. Trimming to the shortest length
        # prevents a minor encoder error if a file differs by a few samples.
        common_length = min([mixture.numel(), *(target.numel() for target in targets)])
        mixture = mixture[:common_length]
        targets = [target[:common_length] for target in targets]

        start = self._choose_start(common_length)
        mixture = self._crop_or_pad(mixture, start)
        targets_tensor = torch.stack(
            [self._crop_or_pad(target, start) for target in targets],
            dim=0,
        )

        # Peak-normalize the mixture and divide the stems by the same scalar, so
        # levels are consistent across clips while the physical mixture-to-stem
        # relationship survives untouched. Never normalize stems independently.
        #
        # Note this happens after the manifest's presence flags were computed on
        # raw audio. Both agree regardless, because an absent stem is exactly
        # zero and scaling leaves it zero.
        scale = mixture.abs().amax().clamp_min(1e-8)
        mixture = mixture / scale
        targets_tensor = targets_tensor / scale

        return mixture, targets_tensor
