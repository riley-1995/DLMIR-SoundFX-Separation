"""Pin the manifest contract and the group-safe split logic.

Group safety is the property that matters most here: clips sharing a background
song must never be split across train/val/test, or the evaluation leaks.
"""

from __future__ import annotations

import pytest

from core.manifest import (
    MANIFEST_COLUMNS,
    SOURCE_NAMES,
    ClipRecord,
    parse_bool,
    read_manifest,
    write_manifest,
)
from helpers import SOURCES
from preprocess import (
    assign_debug_subset,
    assign_group_splits,
    check_source_coverage,
    inspect_clip,
    source_split_counts,
    validate_dataset,
)


def make_record(clip_id: str, group_id: str, split: str = "", **presence) -> ClipRecord:
    return ClipRecord(
        clip_id=clip_id,
        split=split,
        group_id=group_id,
        is_debug=False,
        presence={source: presence.get(source, True) for source in SOURCES},
    )


def test_manifest_columns_follow_the_source_order() -> None:
    """Columns are derived from SOURCE_NAMES, so the two can never drift."""

    assert SOURCE_NAMES == SOURCES
    assert MANIFEST_COLUMNS == (
        "clip_id",
        "split",
        "group_id",
        "is_debug",
        *(f"has_{source}" for source in SOURCES),
    )


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "y"])
def test_parse_bool_accepts_truthy_spellings(value: str) -> None:
    assert parse_bool(value, line_number=2) is True


@pytest.mark.parametrize("value", ["0", "false", "no", "n", ""])
def test_parse_bool_accepts_falsy_spellings(value: str) -> None:
    assert parse_bool(value, line_number=2) is False


def test_parse_bool_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="Invalid boolean"):
        parse_bool("maybe", line_number=7)


def test_manifest_round_trips(tmp_path) -> None:
    records = [
        make_record("clip1", "groupA", split="train", gunshots=False),
        make_record("clip2", "groupB", split="test"),
    ]
    records[1].is_debug = True

    path = tmp_path / "manifest.csv"
    write_manifest(path, records)
    restored = read_manifest(path)

    assert [record.clip_id for record in restored] == ["clip1", "clip2"]
    assert [record.split for record in restored] == ["train", "test"]
    assert restored[0].presence["gunshots"] is False
    assert restored[1].is_debug is True


def test_read_manifest_rejects_missing_columns(tmp_path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text("clip_id,split\nclip1,train\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        read_manifest(path)


def test_splits_never_break_a_group_apart() -> None:
    records = [
        make_record(f"clip{index}", f"group{index % 5}") for index in range(30)
    ]

    assign_group_splits(records, 0.6, 0.2, 0.2, seed=0)

    splits_per_group: dict[str, set[str]] = {}
    for record in records:
        splits_per_group.setdefault(record.group_id, set()).add(record.split)

    assert all(len(splits) == 1 for splits in splits_per_group.values())
    assert all(record.split in {"train", "val", "test"} for record in records)


def test_splits_give_every_source_a_presence_in_every_split() -> None:
    """A source missing from a split cannot be scored there at all."""

    records = []
    for index in range(30):
        # Sources appear at different rates; the rarest lands in 1 clip in 10.
        presence = {
            SOURCES[0]: True,
            SOURCES[1]: index % 2 == 0,
            SOURCES[2]: index % 3 == 0,
            SOURCES[3]: index % 10 == 0,
        }
        records.append(make_record(f"clip{index}", f"group{index % 12}", **presence))

    assign_group_splits(records, 0.6, 0.2, 0.2, seed=0)

    check_source_coverage(records)  # must not raise
    counts = source_split_counts(records)
    for source in SOURCES:
        for split in ("train", "val", "test"):
            assert counts[source][split] > 0, f"{source} missing from {split}"


def test_coverage_check_rejects_a_source_confined_to_one_split() -> None:
    records = [
        make_record("clip1", "groupA", split="train"),
        make_record("clip2", "groupB", split="val", glass_shattering=False),
        make_record("clip3", "groupC", split="test", glass_shattering=False),
    ]

    with pytest.raises(ValueError, match="glass_shattering absent from test, val"):
        check_source_coverage(records)


def test_split_assignment_is_deterministic_for_a_seed() -> None:
    def assigned(seed: int) -> list[str]:
        records = [make_record(f"clip{i}", f"group{i % 6}") for i in range(24)]
        assign_group_splits(records, 0.6, 0.2, 0.2, seed=seed)
        return [record.split for record in records]

    assert assigned(0) == assigned(0)


def test_splits_require_group_ids() -> None:
    records = [make_record("clip1", ""), make_record("clip2", "groupB")]

    with pytest.raises(ValueError, match="Fill in group_id"):
        assign_group_splits(records, 0.8, 0.1, 0.1, seed=0)


def test_debug_subset_covers_every_source_and_respects_its_size() -> None:
    records = []
    for index in range(8):
        presence = {source: index % 4 == position for position, source in enumerate(SOURCES)}
        records.append(make_record(f"clip{index}", f"group{index}", split="train", **presence))

    assign_debug_subset(records, debug_size=4, seed=0)
    selected = [record for record in records if record.is_debug]

    assert len(selected) <= 4
    covered = {
        source
        for record in selected
        for source in SOURCES
        if record.presence[source]
    }
    assert covered == set(SOURCES)


def test_inspect_clip_reads_audio_and_infers_presence(synthetic_dataset) -> None:
    """Guards the decode path: torchaudio dropped its metadata-only `info`."""

    row = synthetic_dataset["rows"][0]
    clip_dir = synthetic_dataset["clips_dir"] / row["clip_id"]

    audio, presence = inspect_clip(
        clip_dir,
        expected_sample_rate=synthetic_dataset["sample_rate"],
        silence_threshold=1e-6,
    )

    assert audio["mixture"].sample_rate == synthetic_dataset["sample_rate"]
    assert audio["mixture"].num_frames == synthetic_dataset["num_samples"]
    assert presence == {source: bool(row[f"has_{source}"]) for source in SOURCES}


def test_inspect_clip_rejects_a_wrong_sample_rate(synthetic_dataset) -> None:
    clip_dir = synthetic_dataset["clips_dir"] / synthetic_dataset["rows"][0]["clip_id"]

    with pytest.raises(ValueError, match="Expected 16000 Hz"):
        inspect_clip(clip_dir, expected_sample_rate=16_000, silence_threshold=1e-6)


def test_validation_detects_group_leakage(tmp_path) -> None:
    """The same group appearing in two splits must be an error, not a warning."""

    records = [
        make_record("clip1", "shared", split="train"),
        make_record("clip2", "shared", split="test"),
    ]

    with pytest.raises(ValueError, match="leakage"):
        validate_dataset(
            records=records,
            clips_dir=tmp_path,
            expected_sample_rate=8_000,
            silence_threshold=1e-6,
            require_splits=True,
        )
