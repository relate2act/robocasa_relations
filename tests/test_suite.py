"""Per-demo config generation and manifest validation."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robocasa_relations.camera_rig import ISLANDS
from robocasa_relations.manifest import (
    SPLIT_COUNTS,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from robocasa_relations.scene_config import SceneConfig
from robocasa_relations.seed_indices import TASK_SEED_INDICES
from robocasa_relations.start_poses import EDGE_DOWN_START_JOINTS
from robocasa_relations.suite import (
    SEED_BASE,
    draw_layout_and_style,
    generate_task,
    list_base_tasks,
)
from robocasa_relations.task_config import load_task_config

TASK = "1step_apple_in_basket_easy"


def test_there_are_fifty_five_base_tasks() -> None:
    assert len(list_base_tasks()) == 55


def test_seed_index_is_fixed() -> None:
    assert TASK_SEED_INDICES["3step_unpack_groceries"] == 57


def test_generated_manifest_is_valid_and_has_100_demos(tmp_path: Path) -> None:
    entries = generate_task(TASK, 0, tmp_path)

    assert len(entries) == sum(SPLIT_COUNTS.values()) == 100
    assert validate_manifest(entries) == []


def test_every_demo_config_parses_with_its_layout_style_and_island(
    tmp_path: Path,
) -> None:
    entries = generate_task(TASK, 3, tmp_path)

    for entry in entries[::10]:
        scene = SceneConfig.from_dict(
            yaml.safe_load((tmp_path / f"{entry.stem}_scene.yaml").read_text())
        )
        task = load_task_config(tmp_path / f"{entry.stem}.yaml")
        assert (scene.layout_id, scene.style_id) == (entry.layout, entry.style)
        assert scene.robot_base_fixture == ISLANDS[entry.layout].fixture
        assert scene.workspace.fixture == ISLANDS[entry.layout].fixture
        assert {camera.fixture for camera in scene.cameras.placements} == {
            ISLANDS[entry.layout].fixture
        }
        assert scene.seed == entry.seed == task.seed
        assert task.name == entry.stem


def test_seeds_follow_task_index_and_demo(tmp_path: Path) -> None:
    entries = generate_task(TASK, 7, tmp_path)

    assert entries[0].seed == SEED_BASE + 7000
    assert entries[99].seed == SEED_BASE + 7099


def test_draw_is_deterministic_and_respects_split_pools() -> None:
    assert draw_layout_and_style(TASK, 5, "test_both") == draw_layout_and_style(
        TASK, 5, "test_both"
    )
    layout, style = draw_layout_and_style(TASK, 5, "test_both")
    assert layout in (2, 4, 7)
    assert 1 <= style <= 10


def test_manifest_round_trips(tmp_path: Path) -> None:
    entries = generate_task(TASK, 0, tmp_path, demos_per_split={"train": 3})
    path = tmp_path / "manifest.json"

    write_manifest(entries, path)

    assert read_manifest(path) == entries


def test_validator_flags_wrong_pools_counts_and_duplicates(tmp_path: Path) -> None:
    entries = generate_task(TASK, 0, tmp_path)
    broken = list(entries)
    broken[0] = replace(broken[0], layout=2, island_fixture=ISLANDS[2].fixture)
    broken[1] = replace(broken[1], style=5)
    broken[2] = replace(broken[2], seed=broken[3].seed)
    broken.pop()

    errors = validate_manifest(broken)

    assert any("layout 2 not allowed in train" in error for error in errors)
    assert any("style 5 not allowed in train" in error for error in errors)
    assert any("duplicate seeds" in error for error in errors)
    assert any("test_both: 9 demos, expected 10" in error for error in errors)


def test_validator_flags_a_mismatched_island_fixture(tmp_path: Path) -> None:
    entries = generate_task(TASK, 0, tmp_path, demos_per_split={"train": 1})
    wrong = replace(entries[0], island_fixture="island_wrong")

    assert any("island fixture" in error for error in validate_manifest([wrong]))


@pytest.mark.parametrize("split", list(SPLIT_COUNTS))
def test_layout_and_style_pools_per_split(split: str) -> None:
    layout, style = draw_layout_and_style(TASK, 0, split)

    assert (layout in (2, 4, 7)) == (split in ("test_layout", "test_both"))
    assert (style <= 10) == (split in ("test_style", "test_both"))


def test_start_pose_and_lateral_range_options_write_the_scene(tmp_path: Path) -> None:
    from robocasa_relations.start_poses import RETRACTED_START_JOINTS, START_POSES

    entries = generate_task(
        TASK,
        0,
        tmp_path,
        demos_per_split={"train": 1},
        start_joints=START_POSES["retracted"],
        lateral_half_range=0.4,
    )
    scene = yaml.safe_load((tmp_path / f"{entries[0].stem}_scene.yaml").read_text())

    assert scene["robot"]["start_joints"] == list(RETRACTED_START_JOINTS)
    assert scene["workspace"]["lateral_range"] == [-0.4, 0.4]


def test_options_default_to_edge_down_and_the_rig_workspace(tmp_path: Path) -> None:
    entries = generate_task(TASK, 0, tmp_path, demos_per_split={"train": 1})
    scene = yaml.safe_load((tmp_path / f"{entries[0].stem}_scene.yaml").read_text())

    assert scene["robot"]["start_joints"] == list(EDGE_DOWN_START_JOINTS)
    assert scene["workspace"]["lateral_range"] == [-0.5, 0.5]


def test_the_configured_start_pose_is_left_to_the_scene() -> None:
    from robocasa_relations.start_poses import START_POSES

    assert START_POSES["configured"] is None
    assert len(START_POSES["retracted"]) == 7


def test_lateral_range_option_retightens_the_side_low_lens(
    tmp_path: Path, monkeypatch
) -> None:
    from robocasa_relations import camera_rig

    monkeypatch.setattr(camera_rig, "SIDE_LOW_SPEC", camera_rig.SideLowSpec())
    default = generate_task(TASK, 0, tmp_path, demos_per_split={"train": 1})
    narrow_dir = tmp_path / "narrow"
    narrow_dir.mkdir()
    narrow = generate_task(
        TASK, 0, narrow_dir, demos_per_split={"train": 1}, lateral_half_range=0.35
    )

    def corner_fovy(directory: Path, stem: str) -> float:
        scene = yaml.safe_load((directory / f"{stem}_scene.yaml").read_text())
        return next(
            camera["fovy"]
            for camera in scene["cameras"]["placements"]
            if camera["name"] == "side_low"
        )

    assert corner_fovy(narrow_dir, narrow[0].stem) < corner_fovy(
        tmp_path, default[0].stem
    )


def test_start_pose_names_include_both_retracted_poses() -> None:
    from robocasa_relations.start_poses import START_POSES

    assert set(START_POSES) == {
        "configured",
        "retracted",
        "retracted_tilted",
        "edge_down",
    }
    assert START_POSES["retracted"] != START_POSES["retracted_tilted"]
