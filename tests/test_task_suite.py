"""Tests for frozen task-suite manifests and the diverse scene suite."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from robocasa_relations.scene_config import PlacementRelation
from robocasa_relations.scripts import evaluate_task_suite as suite_evaluator
from robocasa_relations.task_config import MoveCommand, TaskRelation
from robocasa_relations.task_suite import (
    TaskSuiteConfigError,
    TaskTier,
    load_task_suite,
    resolve_task_suite,
)

EXPECTED_TASKS = {
    "pack_and_arrange_snacks",
    "arrange_snacks_around_basket",
    "route_snacks_into_basket",
    "sort_groceries_with_bowl",
    "arrange_groceries_around_bowl",
    "route_groceries_to_bowl",
    "relocate_empty_bowl",
    "serve_breakfast_on_tray",
    "arrange_breakfast_around_tray",
    "cycle_breakfast_servings",
    "stage_breakfast_tray",
    "pack_tupperware_and_arrange",
    "arrange_pantry_around_tupperware",
    "route_pantry_item_to_tupperware",
    "relocate_empty_tupperware",
    "weigh_two_items_in_sequence",
    "arrange_items_around_scale",
    "cycle_items_over_scale",
    "rearrange_items_around_scale",
}


def test_load_diverse_task_scene_suite() -> None:
    suite = load_task_suite("diverse_task_scene_suite")

    assert resolve_task_suite("diverse_task_scene_suite").suffix == ".yaml"
    assert suite.name == "diverse_task_scene_suite"
    assert {entry.task for entry in suite.tasks} == EXPECTED_TASKS
    assert len(suite.tasks) == 19
    assert len(suite.select(TaskTier.CORE)) == 12
    assert len(suite.select(TaskTier.STRETCH)) == 7


def test_diverse_suite_has_expected_scene_and_relation_coverage() -> None:
    suite = load_task_suite("diverse_task_scene_suite")
    scene_counts = Counter(entry.task_config.scene_name for entry in suite.tasks)
    command_counts = {len(entry.task_config.commands) for entry in suite.tasks}
    relations = {
        command.relation
        for entry in suite.tasks
        for command in entry.task_config.commands
    }

    assert scene_counts == {
        "snack_basket_scene": 3,
        "grocery_bowl_scene": 4,
        "breakfast_tray_scene": 4,
        "pantry_tupperware_scene": 4,
        "weighing_scale_scene": 4,
    }
    assert command_counts == {3, 4, 5}
    assert relations == set(TaskRelation)


def test_diverse_suite_has_unique_command_sequences_per_scene() -> None:
    suite = load_task_suite("diverse_task_scene_suite")
    sequences = {
        (
            entry.task_config.scene_name,
            tuple(str(command) for command in entry.task_config.commands),
        )
        for entry in suite.tasks
    }

    assert len(sequences) == len(suite.tasks)


def test_diverse_suite_scenes_use_reference_cameras_and_explicit_styles() -> None:
    suite = load_task_suite("diverse_task_scene_suite")
    unique_scenes = {
        entry.task_config.scene_name: entry.task_config.scene_config
        for entry in suite.tasks
    }

    for scene in unique_scenes.values():
        assert scene.cameras is not None
        assert scene.cameras.names == (
            "robot_left",
            "robot_right",
            "robot_and_counter",
        )
        assert (scene.cameras.width, scene.cameras.height) == (640, 480)
        assert scene.cameras.depth is True
        assert all(obj.object_style == 1 for obj in scene.objects)


def test_bc_layout_initial_relations_do_not_match_command_goals() -> None:
    suite = load_task_suite("bc_layout_diversity")
    placement_relation_by_goal = {
        TaskRelation.ON: PlacementRelation.ON,
        TaskRelation.LEFT_OF: PlacementRelation.LEFT,
        TaskRelation.RIGHT_OF: PlacementRelation.RIGHT,
        TaskRelation.IN_FRONT_OF: PlacementRelation.IN_FRONT_OF,
        TaskRelation.BEHIND: PlacementRelation.BEHIND,
    }

    for entry in suite.tasks:
        placements = {
            placement.name: placement
            for placement in entry.task_config.scene_config.objects
        }
        for command in entry.task_config.commands:
            if not isinstance(command, MoveCommand):
                continue
            goal_relation = placement_relation_by_goal.get(command.relation)
            if goal_relation is None:
                continue

            placement = placements[command.object]
            anchors = {placement.relative_to, *placement.relative_to_options}
            if command.target not in anchors:
                continue
            initial_relations = set(placement.relation_options)
            if placement.relation is not None:
                initial_relations.add(placement.relation)
            assert goal_relation not in initial_relations, (
                f"{entry.task}: initial placement for {command.object} can already "
                f"satisfy {command}"
            )


@pytest.mark.parametrize(
    ("tasks", "message"),
    [
        (
            [
                {"task": "pack_and_arrange_snacks", "tier": "core"},
                {"task": "pack_and_arrange_snacks", "tier": "stretch"},
            ],
            "Duplicate task-suite task",
        ),
        (
            [{"task": "pack_and_arrange_snacks", "tier": "experimental"}],
            "Unsupported",
        ),
        ([{"task": "missing_task", "tier": "core"}], "Invalid task reference"),
    ],
)
def test_invalid_suite_entries_are_rejected(
    tmp_path: Path, tasks: list[dict[str, str]], message: str
) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(
        yaml.safe_dump({"name": "invalid_suite", "tasks": tasks}),
        encoding="utf-8",
    )

    with pytest.raises(TaskSuiteConfigError, match=message):
        load_task_suite(path)


def test_batch_evaluator_aggregates_preflight_and_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        suite_evaluator,
        "_preflight_scene",
        lambda task_config, seeds: [{"seed": seed, "success": True} for seed in seeds],
    )
    monkeypatch.setattr(
        suite_evaluator,
        "evaluate_motion_planner",
        lambda task, output, seeds, cameras: [
            {
                "seed": seed,
                "success": True,
                "video": f"seed_{seed:04d}.mp4",
                "metrics": {},
            }
            for seed in seeds
        ],
    )

    summary = suite_evaluator.evaluate_task_suite(
        "diverse_task_scene_suite",
        tmp_path,
        (0, 1),
        tier=TaskTier.STRETCH,
    )

    assert summary["aggregate"] == {
        "expected_tasks": 7,
        "completed_tasks": 7,
        "expected_rollouts": 14,
        "completed_rollouts": 14,
        "successful_rollouts": 14,
        "preflight_checks": 10,
        "successful_preflight_checks": 10,
    }
    assert (tmp_path / "summary.json").is_file()
    video_index = (tmp_path / "videos.md").read_text(encoding="utf-8")
    assert "[open](relocate_empty_bowl/seed_0000.mp4)" in video_index
    assert "[open](relocate_empty_tupperware/seed_0001.mp4)" in video_index
