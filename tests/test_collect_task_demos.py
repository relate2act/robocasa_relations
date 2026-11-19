"""Tests for single-task collection coordination helpers."""

import json
import sys
from pathlib import Path

import pytest

from robocasa_relations.scripts import collect_task_demos as collector_module
from robocasa_relations.scripts.collect_task_demos import (
    _exclusive_writer_lock,
    _release_unused_writer_memory,
)


def test_writer_lock_creates_parent_and_releases(tmp_path: Path) -> None:
    lock_path = tmp_path / "coordination" / "writer.lock"

    with _exclusive_writer_lock(lock_path):
        assert lock_path.is_file()

    lock_path.unlink()
    assert not lock_path.exists()


def test_releasing_writer_memory_is_supported() -> None:
    _release_unused_writer_memory()


def test_cli_defaults_to_skill_with_planned_motion(monkeypatch) -> None:
    arguments: dict[str, object] = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_task_demos",
            "--task",
            "example_task",
            "--output",
            "output",
            "--num-demos",
            "1",
            "--seed",
            "17",
        ],
    )
    monkeypatch.setattr(
        collector_module,
        "collect_task_demos",
        lambda *args, **kwargs: arguments.update(kwargs),
    )

    collector_module.main()

    assert arguments["oracle_mode"] == "skill"
    assert arguments["motion_executor"] == "planned"


@pytest.mark.parametrize("requested_seed, expected_seed", [(None, 0), (17, 17)])
def test_collection_uses_task_seed_unless_overridden(
    tmp_path: Path, monkeypatch, requested_seed: int | None, expected_seed: int
) -> None:
    attempt_log = tmp_path / "attempts.jsonl"
    monkeypatch.setattr(collector_module, "require_supported_lerobot", lambda: None)

    def reject_scene(scene_config: object, **kwargs: object) -> None:
        assert scene_config.seed == expected_seed
        raise RuntimeError("test scene rejection")

    monkeypatch.setattr(collector_module, "make_scene_env", reject_scene)
    with pytest.raises(RuntimeError, match="Collected 0/1"):
        collector_module.collect_task_demos(
            "example_put_objects_in_basket",
            tmp_path / "dataset",
            1,
            requested_seed,
            max_attempts=1,
            attempt_log=attempt_log,
        )

    attempt = json.loads(attempt_log.read_text(encoding="utf-8"))
    assert attempt["seed"] == expected_seed


def test_fixed_boundary_requires_a_mid_instruction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="instruction before command 1"):
        collector_module.collect_task_demos(
            "arrange_groceries_around_bowl",
            tmp_path / "unused",
            1,
            17,
            instruction_boundary_state_index=450,
        )
