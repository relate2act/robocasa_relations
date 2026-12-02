"""Bundled task configs resolve to their stored snapshots."""

import dataclasses
import enum
import json
from pathlib import Path
from typing import Any

import pytest

from robocasa_relations.task_config import load_task_config, resolve_task_config

GOLDEN_PATH = Path(__file__).parent / "data" / "task_config_snapshots.json"
GOLDEN: dict[str, Any] = json.loads(GOLDEN_PATH.read_text())


def to_plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: to_plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("task_name", sorted(GOLDEN))
def test_task_config_matches_its_snapshot(task_name: str) -> None:
    config = load_task_config(resolve_task_config(task_name))

    actual = json.loads(json.dumps(to_plain(config), default=str))

    # robot_cameras, robot_base_offset and placement_commands are set per demo; the
    # bundled configs leave them empty and zero.
    assert actual["scene_config"]["cameras"].pop("robot_cameras") == []
    assert actual["scene_config"].pop("robot_base_offset") == 0.0
    assert actual["scene_config"].pop("placement_commands") == []
    assert actual == GOLDEN[task_name]
