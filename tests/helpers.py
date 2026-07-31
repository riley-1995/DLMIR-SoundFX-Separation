"""Builders for a tiny synthetic dataset that honors the real dataset contract.

Every clip directory holds ``mix.wav`` plus one WAV per source, absent sources
are present but silent, and the mixture is exactly the sum of the stems.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
import torchaudio


SAMPLE_RATE = 8_000
CLIP_SECONDS = 1.0
SOURCES = ("gunshots", "explosions", "car_engine", "glass_shattering")

# Four training clips, two validation, two test.
SPLITS = ("train", "train", "train", "train", "val", "val", "test", "test")

# A debug subset that covers every split, so --debug can run end to end.
DEBUG_CLIPS = {0, 1, 4, 6}


def source_is_active(clip_index: int, source_index: int) -> bool:
    """Give every clip two active and two silent sources, deterministically."""

    return (clip_index + source_index) % 2 == 0


def write_wav(path: Path, waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    torchaudio.save(str(path), waveform.unsqueeze(0), sample_rate)


def build_clip(clip_dir: Path, clip_index: int, num_samples: int) -> list[bool]:
    """Write one clip's stems and mixture; return per-source presence flags."""

    clip_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(clip_index)

    presence, stems = [], []
    for source_index, source in enumerate(SOURCES):
        active = source_is_active(clip_index, source_index)
        # Amplitudes stay small so the summed mixture never clips in PCM16.
        stem = (
            0.05 * torch.randn(num_samples, generator=generator)
            if active
            else torch.zeros(num_samples)
        )
        write_wav(clip_dir / f"{source}.wav", stem)
        stems.append(stem)
        presence.append(active)

    write_wav(clip_dir / "mix.wav", torch.stack(stems).sum(dim=0))
    return presence


def build_dataset(root: Path) -> dict:
    """Create clips/ and manifest.csv under ``root`` and describe the result."""

    clips_dir = root / "clips"
    manifest_path = root / "manifest.csv"
    num_samples = int(SAMPLE_RATE * CLIP_SECONDS)

    rows = []
    for clip_index, split in enumerate(SPLITS):
        clip_id = f"clip{clip_index:06d}_group{clip_index:06d}"
        presence = build_clip(clips_dir / clip_id, clip_index, num_samples)
        rows.append(
            {
                "clip_id": clip_id,
                "split": split,
                "group_id": f"group{clip_index:06d}",
                "is_debug": int(clip_index in DEBUG_CLIPS),
                **{
                    f"has_{source}": int(flag)
                    for source, flag in zip(SOURCES, presence)
                },
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "clips_dir": clips_dir,
        "manifest_path": manifest_path,
        "sample_rate": SAMPLE_RATE,
        "num_samples": num_samples,
        "rows": rows,
    }
