"""The dataset contract: which sources exist, where they live, and the manifest.

This module is the single definition of the separation taxonomy. ``SOURCE_NAMES``
fixes the model's output channel order and must stay consistent everywhere::

    0: gunshots
    1: explosions
    2: car_engine
    3: glass_shattering

Expected clip layout::

    data/clips/clip000001_group000001/
        mix.wav
        gunshots.wav
        explosions.wav
        car_engine.wav
        glass_shattering.wav

If a source is absent from a clip, its stem must still exist and contain silence
with the same sample rate, duration, and alignment as the other stems.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Iterable


SOURCE_NAMES: Final[tuple[str, ...]] = (
    "gunshots",
    "explosions",
    "car_engine",
    "glass_shattering",
)

MIXTURE_FILE_NAME: Final[str] = "mix.wav"

FILE_NAMES: Final[dict[str, str]] = {
    "mixture": MIXTURE_FILE_NAME,
    **{source: f"{source}.wav" for source in SOURCE_NAMES},
}

MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "clip_id",
    "split",
    "group_id",
    "is_debug",
    *(f"has_{source}" for source in SOURCE_NAMES),
)

# Ordered, because tie-breaks during split assignment must not depend on set
# iteration order, which varies between processes.
SPLIT_NAMES: Final[tuple[str, ...]] = ("train", "val", "test")

VALID_SPLITS: Final[frozenset[str]] = frozenset(SPLIT_NAMES)


@dataclass
class ClipRecord:
    """One manifest row: a clip, its split, its group, and which sources it has."""

    clip_id: str
    split: str = ""
    group_id: str = ""
    is_debug: bool = False
    presence: dict[str, bool] = field(default_factory=dict)

    def has(self, source: str) -> bool:
        return self.presence[source]

    def to_row(self) -> dict[str, str | int]:
        return {
            "clip_id": self.clip_id,
            "split": self.split,
            "group_id": self.group_id,
            "is_debug": int(self.is_debug),
            **{
                f"has_{source}": int(self.presence[source])
                for source in SOURCE_NAMES
            },
        }


def parse_bool(value: str, line_number: int | None = None) -> bool:
    """Read the manifest's 0/1 flags, tolerating the usual spellings."""

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n", ""}:
        return False

    location = f" at manifest line {line_number}" if line_number is not None else ""
    raise ValueError(f"Invalid boolean value {value!r}{location}")


def read_manifest(path: str | Path) -> list[ClipRecord]:
    """Read and validate every row of the manifest."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run preprocess.py --initialize first."
        )

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = set(MANIFEST_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Manifest is missing required columns: " + ", ".join(sorted(missing))
            )

        records = []
        for line_number, row in enumerate(reader, start=2):
            clip_id = row["clip_id"].strip()
            if not clip_id:
                raise ValueError(f"Blank clip_id at manifest line {line_number}")
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    split=row["split"].strip().lower(),
                    group_id=row["group_id"].strip(),
                    is_debug=parse_bool(row["is_debug"], line_number),
                    presence={
                        source: parse_bool(row[f"has_{source}"], line_number)
                        for source in SOURCE_NAMES
                    },
                )
            )

    return records


def write_manifest(path: str | Path, records: Iterable[ClipRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())


def select_records(
    records: Iterable[ClipRecord],
    split: str,
    debug_only: bool = False,
) -> list[ClipRecord]:
    """Filter manifest rows down to one split, optionally the debug subset."""

    split = split.lower()
    return [
        record
        for record in records
        if record.split == split and (record.is_debug or not debug_only)
    ]
