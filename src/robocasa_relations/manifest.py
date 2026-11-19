"""Per-demo manifest entries for the suite and their validation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from robocasa_relations.camera_rig import ISLANDS

TRAIN_LAYOUTS = (12, 15, 24, 25, 29, 48, 56)
TEST_LAYOUTS = (2, 4, 7)
TRAIN_STYLES = tuple(range(11, 61))
TEST_STYLES = tuple(range(1, 11))
BASE_FAMILY = "base"
SPLIT_COUNTS = {
    "train": 50,
    "val": 10,
    "test_id": 10,
    "test_style": 10,
    "test_layout": 10,
    "test_both": 10,
}
TRAINED_SPLIT_COUNTS = {"train": 50, "val": 10}
COMPOSITION_SPLIT_COUNTS = {"composition": 10}
FAMILY_SPLIT_COUNTS = {
    BASE_FAMILY: SPLIT_COUNTS,
    "order": TRAINED_SPLIT_COUNTS,
    "train_added": TRAINED_SPLIT_COUNTS,
    "composition": COMPOSITION_SPLIT_COUNTS,
}
TEST_LAYOUT_SPLITS = frozenset({"test_layout", "test_both"})
TEST_STYLE_SPLITS = frozenset({"test_style", "test_both"})


@dataclass(frozen=True)
class ManifestEntry:
    """One demo: where its scene came from and which split it belongs to."""

    task: str
    demo: int
    family: str
    split: str
    layout: int
    style: int
    seed: int
    stem: str
    island_fixture: str


def write_manifest(entries: list[ManifestEntry], path: Path) -> None:
    """Write entries as a JSON list."""
    path.write_text(json.dumps([asdict(entry) for entry in entries], indent=1))


def read_manifest(path: Path) -> list[ManifestEntry]:
    """Read entries written by :func:`write_manifest`."""
    return [ManifestEntry(**entry) for entry in json.loads(path.read_text())]


def validate_manifest(entries: list[ManifestEntry]) -> list[str]:
    """Check split sizes, layout and style pools, island fixtures and uniqueness.

    Returns:
        One message per violation; empty when the manifest is consistent.
    """
    errors: list[str] = []
    for label, values in (
        ("stem", [entry.stem for entry in entries]),
        ("seed", [entry.seed for entry in entries]),
    ):
        duplicates = sorted(
            str(value) for value, count in Counter(values).items() if count > 1
        )
        if duplicates:
            errors.append(f"duplicate {label}s: {duplicates[:5]}")
    for entry in entries:
        errors.extend(_validate_entry(entry))
    per_task_split = Counter((entry.task, entry.split) for entry in entries)
    task_family = {entry.task: entry.family for entry in entries}
    for task in sorted(task_family):
        for split, expected in FAMILY_SPLIT_COUNTS.get(task_family[task], {}).items():
            if per_task_split[(task, split)] != expected:
                errors.append(
                    f"{task}/{split}: {per_task_split[(task, split)]} demos, "
                    f"expected {expected}"
                )
    return errors


def _validate_entry(entry: ManifestEntry) -> list[str]:
    if entry.split not in FAMILY_SPLIT_COUNTS.get(entry.family, {}):
        return [f"{entry.stem}: split {entry.split} not defined for {entry.family}"]
    errors = []
    layouts = TEST_LAYOUTS if entry.split in TEST_LAYOUT_SPLITS else TRAIN_LAYOUTS
    styles = TEST_STYLES if entry.split in TEST_STYLE_SPLITS else TRAIN_STYLES
    if entry.layout not in layouts:
        errors.append(
            f"{entry.stem}: layout {entry.layout} not allowed in {entry.split}"
        )
    if entry.style not in styles:
        errors.append(f"{entry.stem}: style {entry.style} not allowed in {entry.split}")
    island = ISLANDS.get(entry.layout)
    if island is None or island.fixture != entry.island_fixture:
        errors.append(
            f"{entry.stem}: island fixture {entry.island_fixture} does not match "
            f"layout {entry.layout}"
        )
    return errors
