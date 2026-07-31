#!/usr/bin/env python3
"""Prepare and validate the sound-effects separation dataset.

Two-step workflow:

1. Initialize ``data/manifest.csv`` from the clip directories. Presence flags are
   inferred from stem energy, while ``group_id`` and ``split`` are left blank for
   you to review.
2. Fill in ``group_id`` for every clip, then run with ``--create-splits`` to
   assign group-safe train/validation/test splits and choose a tiny debug set.

The dataset contract (source order, stem filenames, manifest columns) lives in
[core/manifest.py](core/manifest.py).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio

from core.dataset import is_active
from core.experiment import load_config
from core.manifest import (
    FILE_NAMES,
    SPLIT_NAMES,
    SOURCE_NAMES,
    VALID_SPLITS,
    ClipRecord,
    read_manifest,
    write_manifest,
)


@dataclass(frozen=True)
class StemAudio:
    """A decoded WAV file, kept around so each file is read exactly once."""

    waveform: torch.Tensor
    sample_rate: int

    @property
    def num_frames(self) -> int:
        return int(self.waveform.shape[-1])

    @property
    def num_channels(self) -> int:
        return int(self.waveform.shape[0])

    def is_silent(self, silence_threshold: float) -> bool:
        if not self.waveform.numel():
            return True
        return not bool(is_active(self.waveform, silence_threshold).any())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize, split, and validate the sound-effects dataset."
    )
    parser.add_argument(
        "--config",
        default="conf/convtasnet.yml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--initialize",
        action="store_true",
        help=(
            "Create a new manifest from the clips directory. Existing manifests "
            "are not overwritten unless --overwrite is also supplied."
        ),
    )
    parser.add_argument(
        "--create-splits",
        action="store_true",
        help="Assign group-safe train/val/test splits and a debug subset.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the existing manifest and audio without modifying files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow --initialize to replace an existing manifest.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the preprocessing random seed.",
    )
    return parser.parse_args()


def load_stem(path: Path) -> StemAudio:
    """Decode one WAV file. torchaudio no longer ships a metadata-only `info`."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing audio file: {path}")
    waveform, sample_rate = torchaudio.load(path)
    return StemAudio(waveform=waveform.to(torch.float32), sample_rate=sample_rate)


def inspect_clip(
    clip_dir: Path,
    expected_sample_rate: int,
    silence_threshold: float,
) -> tuple[dict[str, StemAudio], dict[str, bool]]:
    """Check one clip's files for alignment and report which sources are present."""

    audio = {
        name: load_stem(clip_dir / filename)
        for name, filename in FILE_NAMES.items()
    }

    sample_rates = {stem.sample_rate for stem in audio.values()}
    frame_counts = {stem.num_frames for stem in audio.values()}

    if len(sample_rates) != 1:
        details = {name: stem.sample_rate for name, stem in audio.items()}
        raise ValueError(f"Sample-rate mismatch in {clip_dir.name}: {details}")
    if expected_sample_rate not in sample_rates:
        actual = next(iter(sample_rates))
        raise ValueError(
            f"Expected {expected_sample_rate} Hz but found {actual} Hz in {clip_dir.name}"
        )
    if len(frame_counts) != 1:
        details = {name: stem.num_frames for name, stem in audio.items()}
        raise ValueError(f"Length mismatch in {clip_dir.name}: {details}")
    if next(iter(frame_counts)) <= 0:
        raise ValueError(f"Empty audio files in {clip_dir.name}")

    presence = {
        source: not audio[source].is_silent(silence_threshold)
        for source in SOURCE_NAMES
    }
    return audio, presence


def discover_clip_dirs(clips_dir: Path) -> list[Path]:
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Clips directory not found: {clips_dir}")
    clip_dirs = sorted(path for path in clips_dir.iterdir() if path.is_dir())
    if not clip_dirs:
        raise ValueError(f"No clip directories found in {clips_dir}")
    return clip_dirs


def initialize_manifest(
    clips_dir: Path,
    manifest_path: Path,
    expected_sample_rate: int,
    silence_threshold: float,
    overwrite: bool,
) -> list[ClipRecord]:
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists: {manifest_path}. "
            "Use --overwrite only if replacing it is intentional."
        )

    records = []
    for clip_dir in discover_clip_dirs(clips_dir):
        _, presence = inspect_clip(
            clip_dir,
            expected_sample_rate=expected_sample_rate,
            silence_threshold=silence_threshold,
        )
        records.append(ClipRecord(clip_id=clip_dir.name, presence=presence))

    write_manifest(manifest_path, records)
    return records


def normalized_fractions(
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, float]:
    fractions = {
        "train": train_fraction,
        "val": val_fraction,
        "test": test_fraction,
    }
    if any(value <= 0 for value in fractions.values()):
        raise ValueError("All split fractions must be greater than zero")

    total = sum(fractions.values())
    return {name: value / total for name, value in fractions.items()}


def group_by_id(records: list[ClipRecord]) -> dict[str, list[ClipRecord]]:
    """Bundle clips by background song, which is the unit splits are dealt in."""

    missing_groups = [record.clip_id for record in records if not record.group_id]
    if missing_groups:
        preview = ", ".join(missing_groups[:8])
        raise ValueError(
            "Fill in group_id before creating splits. Missing for: " + preview
        )

    grouped: dict[str, list[ClipRecord]] = defaultdict(list)
    for record in records:
        grouped[record.group_id].append(record)

    if len(grouped) < len(SPLIT_NAMES):
        raise ValueError(
            f"At least {len(SPLIT_NAMES)} distinct group_id values are required"
        )
    return grouped


def assign_group_splits(
    records: list[ClipRecord],
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> None:
    """Assign whole groups to splits so no background song spans two splits."""

    fractions = normalized_fractions(train_fraction, val_fraction, test_fraction)
    grouped = group_by_id(records)

    source_totals = {
        source: sum(record.presence[source] for record in records)
        for source in SOURCE_NAMES
    }

    def scarcity(item: tuple[str, list[ClipRecord]]) -> tuple[int, int]:
        """Place groups holding the rarest sources first.

        A source appearing in a handful of clips only reaches every split if
        those clips are dealt out before the common ones have filled the quotas.
        """

        _, group_records = item
        contained = [
            source_totals[source]
            for source in SOURCE_NAMES
            if any(record.presence[source] for record in group_records)
        ]
        return (min(contained, default=len(records)), -len(group_records))

    rng = random.Random(seed)
    groups = list(grouped.items())
    rng.shuffle(groups)
    groups.sort(key=scarcity)

    # Targets for the split as a whole and for each source within it, so a rare
    # source cannot end up absent from validation or test.
    desired = {split: fractions[split] * len(records) for split in SPLIT_NAMES}
    desired_per_source = {
        source: {
            split: fractions[split] * source_totals[source] for split in SPLIT_NAMES
        }
        for source in SOURCE_NAMES
    }

    counts = Counter({split: 0 for split in SPLIT_NAMES})
    source_counts = {
        source: Counter({split: 0 for split in SPLIT_NAMES})
        for source in SOURCE_NAMES
    }

    def deficit(split: str) -> float:
        """How far this split is below its targets, in units of its own target.

        Normalizing by each target keeps a rare source's shortfall comparable to
        the overall size shortfall, so coverage competes with balance instead of
        being swamped by it.
        """

        score = (desired[split] - counts[split]) / max(desired[split], 1.0)
        for source in SOURCE_NAMES:
            target = desired_per_source[source][split]
            if target > 0:
                score += (target - source_counts[source][split]) / target
        return score

    for _, group_records in groups:
        split = max(SPLIT_NAMES, key=deficit)
        for record in group_records:
            record.split = split
        counts[split] += len(group_records)
        for source in SOURCE_NAMES:
            source_counts[source][split] += sum(
                record.presence[source] for record in group_records
            )

    # The greedy pass optimizes locally; this closes any coverage hole it left.
    repair_source_coverage(records)


def source_split_counts(records: list[ClipRecord]) -> dict[str, Counter]:
    """Count, per source, how many clips in each split actually contain it."""

    counts = {
        source: Counter({split: 0 for split in SPLIT_NAMES})
        for source in SOURCE_NAMES
    }
    for record in records:
        if record.split not in VALID_SPLITS:
            continue
        for source in SOURCE_NAMES:
            if record.presence[source]:
                counts[source][record.split] += 1
    return counts


def coverage_holes(records: list[ClipRecord]) -> list[tuple[str, str]]:
    """(source, split) pairs where the source never appears."""

    counts = source_split_counts(records)
    return [
        (source, split)
        for source in SOURCE_NAMES
        for split in SPLIT_NAMES
        if counts[source][split] == 0
    ]


def repair_source_coverage(records: list[ClipRecord], max_swaps: int = 50) -> None:
    """Swap whole groups between splits until every source appears everywhere.

    The greedy assignment is myopic: it can fill a split's size quota before a
    source that lives in only a few groups has reached that split. Swapping
    whole groups closes those holes while preserving group safety, since a group
    always moves as one piece.
    """

    groups: dict[str, list[ClipRecord]] = defaultdict(list)
    for record in records:
        groups[record.group_id].append(record)

    def swap(left: list[ClipRecord], right: list[ClipRecord]) -> None:
        left_split, right_split = left[0].split, right[0].split
        for record in left:
            record.split = right_split
        for record in right:
            record.split = left_split

    for _ in range(max_swaps):
        holes = coverage_holes(records)
        if not holes:
            return

        source, split = holes[0]
        donors = [
            group
            for group, group_records in groups.items()
            if group_records[0].split != split
            and any(record.presence[source] for record in group_records)
        ]
        recipients = [
            group
            for group, group_records in groups.items()
            if group_records[0].split == split
        ]

        for donor in donors:
            improved = False
            for recipient in recipients:
                swap(groups[donor], groups[recipient])
                if len(coverage_holes(records)) < len(holes):
                    improved = True
                    break
                swap(groups[donor], groups[recipient])  # undo
            if improved:
                break
        else:
            # No swap helps; check_source_coverage reports what is missing.
            return


def check_source_coverage(records: list[ClipRecord]) -> None:
    """Every source must appear in every split, or its metrics are undefined.

    A source missing from the test split produces null scores that quietly
    weaken any comparison, so this is an error rather than a warning.
    """

    counts = source_split_counts(records)
    missing = {
        source: sorted(split for split in VALID_SPLITS if counts[source][split] == 0)
        for source in SOURCE_NAMES
    }
    missing = {source: splits for source, splits in missing.items() if splits}

    if missing:
        details = "; ".join(
            f"{source} absent from {', '.join(splits)}"
            for source, splits in missing.items()
        )
        raise ValueError(
            "Every source must appear in train, val, and test: "
            + details
            + ". Collect more clips containing that source, merge it into another "
            "class, or adjust the split fractions."
        )


def assign_debug_subset(
    records: list[ClipRecord],
    debug_size: int,
    seed: int,
) -> None:
    """Pick a tiny training subset that covers as many sources as possible."""

    for record in records:
        record.is_debug = False

    train_records = [record for record in records if record.split == "train"]
    if not train_records or debug_size <= 0:
        return

    rng = random.Random(seed)
    rng.shuffle(train_records)

    selected: list[ClipRecord] = []
    covered: set[str] = set()

    # First greedily cover every source at least once where possible.
    while len(selected) < min(debug_size, len(train_records)):
        remaining_sources = set(SOURCE_NAMES) - covered
        best = max(
            train_records,
            key=lambda record: sum(
                record.presence[source] for source in remaining_sources
            ),
        )
        selected.append(best)
        train_records.remove(best)
        covered.update(
            source for source in SOURCE_NAMES if best.presence[source]
        )
        if not remaining_sources or covered == set(SOURCE_NAMES):
            break

    # Fill the rest deterministically from shuffled training rows.
    for record in train_records:
        if len(selected) >= debug_size:
            break
        selected.append(record)

    for record in selected:
        record.is_debug = True


def check_unique_clip_ids(records: list[ClipRecord]) -> None:
    clip_ids = [record.clip_id for record in records]
    duplicates = sorted(
        clip_id for clip_id, count in Counter(clip_ids).items() if count > 1
    )
    if duplicates:
        raise ValueError("Duplicate clip_id values: " + ", ".join(duplicates))


def check_splits_assigned(records: list[ClipRecord]) -> None:
    invalid = [record.clip_id for record in records if record.split not in VALID_SPLITS]
    if invalid:
        raise ValueError(
            "Every row must have split train/val/test. Invalid: "
            + ", ".join(invalid[:8])
        )


def check_no_group_leakage(records: list[ClipRecord]) -> None:
    """Clips sharing a background song must never span two splits."""

    group_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if not record.group_id:
            raise ValueError(f"Blank group_id for {record.clip_id}")
        group_splits[record.group_id].add(record.split)

    leaked = {
        group: splits for group, splits in group_splits.items() if len(splits) > 1
    }
    if leaked:
        preview = "; ".join(
            f"{group}: {sorted(splits)}" for group, splits in list(leaked.items())[:8]
        )
        raise ValueError("group_id leakage across splits: " + preview)


def check_clip_directories(records: list[ClipRecord], clips_dir: Path) -> None:
    known_dirs = {path.name for path in discover_clip_dirs(clips_dir)}
    manifest_dirs = {record.clip_id for record in records}

    missing_dirs = sorted(manifest_dirs - known_dirs)
    if missing_dirs:
        raise ValueError(
            "Manifest references missing clip directories: "
            + ", ".join(missing_dirs[:8])
        )

    extra_dirs = sorted(known_dirs - manifest_dirs)
    if extra_dirs:
        raise ValueError(
            "Clip directories are missing from the manifest: "
            + ", ".join(extra_dirs[:8])
        )


def check_presence_matches_audio(
    records: list[ClipRecord],
    clips_dir: Path,
    expected_sample_rate: int,
    silence_threshold: float,
) -> None:
    """Catch manifests that drifted from the audio they describe."""

    mismatches = []
    for record in records:
        _, actual_presence = inspect_clip(
            clips_dir / record.clip_id,
            expected_sample_rate=expected_sample_rate,
            silence_threshold=silence_threshold,
        )
        for source in SOURCE_NAMES:
            if record.presence[source] != actual_presence[source]:
                mismatches.append(
                    f"{record.clip_id}:{source} manifest={int(record.presence[source])} "
                    f"audio={int(actual_presence[source])}"
                )

    if mismatches:
        raise ValueError(
            "Presence metadata does not match stem audio:\n  "
            + "\n  ".join(mismatches[:20])
        )


def validate_dataset(
    records: list[ClipRecord],
    clips_dir: Path,
    expected_sample_rate: int,
    silence_threshold: float,
    require_splits: bool,
) -> None:
    """Fail loudly on duplicates, leakage, thin coverage, or stale flags."""

    if not records:
        raise ValueError("Manifest contains no rows")

    check_unique_clip_ids(records)

    if require_splits:
        check_splits_assigned(records)
        check_no_group_leakage(records)
        check_source_coverage(records)

    check_clip_directories(records, clips_dir)
    check_presence_matches_audio(
        records,
        clips_dir,
        expected_sample_rate=expected_sample_rate,
        silence_threshold=silence_threshold,
    )


def print_summary(records: list[ClipRecord]) -> None:
    print(f"Clips: {len(records)}")

    split_counts = Counter(record.split or "unassigned" for record in records)
    print("Splits: " + ", ".join(f"{k}={v}" for k, v in sorted(split_counts.items())))

    debug_count = sum(record.is_debug for record in records)
    print(f"Debug clips: {debug_count}")

    # Per-split coverage is what decides whether a source can be scored at all.
    counts = source_split_counts(records)
    header = f"{'source':<18} {'total':>6} {'train':>6} {'val':>5} {'test':>5}"
    print(header)
    print("-" * len(header))
    for source in SOURCE_NAMES:
        total = sum(record.presence[source] for record in records)
        split_counts = counts[source]
        print(
            f"{source:<18} {total:>6} {split_counts['train']:>6} "
            f"{split_counts['val']:>5} {split_counts['test']:>5}"
        )


def main() -> int:
    args = parse_args()
    conf = load_config(args.config)

    data_conf = conf["data"]
    preprocessing_conf = conf["preprocessing"]

    clips_dir = Path(data_conf["clips_dir"])
    manifest_path = Path(data_conf["manifest_path"])
    sample_rate = int(data_conf["sample_rate"])
    silence_threshold = float(data_conf["silence_threshold"])
    seed = args.seed if args.seed is not None else int(preprocessing_conf["split_seed"])

    if not (args.initialize or args.create_splits or args.validate_only):
        args.validate_only = True

    if args.initialize:
        records = initialize_manifest(
            clips_dir=clips_dir,
            manifest_path=manifest_path,
            expected_sample_rate=sample_rate,
            silence_threshold=silence_threshold,
            overwrite=args.overwrite,
        )
        print(f"Initialized manifest: {manifest_path}")
        print("Next: fill in group_id values, then run with --create-splits.")
    else:
        records = read_manifest(manifest_path)

    if args.create_splits:
        assign_group_splits(
            records,
            train_fraction=float(preprocessing_conf["train_fraction"]),
            val_fraction=float(preprocessing_conf["val_fraction"]),
            test_fraction=float(preprocessing_conf["test_fraction"]),
            seed=seed,
        )
        assign_debug_subset(
            records,
            debug_size=int(preprocessing_conf["debug_size"]),
            seed=seed,
        )
        write_manifest(manifest_path, records)
        print(f"Updated splits and debug flags: {manifest_path}")

    require_splits = args.create_splits or all(
        record.split in VALID_SPLITS for record in records
    )
    validate_dataset(
        records=records,
        clips_dir=clips_dir,
        expected_sample_rate=sample_rate,
        silence_threshold=silence_threshold,
        require_splits=require_splits,
    )
    print_summary(records)
    print("Dataset validation passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
