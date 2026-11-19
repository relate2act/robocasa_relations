"""Order and composition task families built from the bundled base tasks.

Each family task is a base task with a changed command list and, for some composition
tests, a swapped moved object.

- ``order``: a trained command order of a multi-step stem (train and val demos). Other
  permutations are held out and evaluated without demos, by running the policy on the
  identity task's scenes with the command list permuted.
- ``train_added``: stems added to training (mirror ``left_of`` commands).
- ``composition``: evaluation-only tasks whose (object, relation, destination) triple is
  not trained while each element is; ten scenes each.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from robocasa_relations.feasibility import exit_if_infeasible, find_infeasible_tasks
from robocasa_relations.manifest import validate_manifest, write_manifest
from robocasa_relations.scene_config import SCENE_CONFIG_DIRECTORY
from robocasa_relations.seed_indices import TASK_SEED_INDICES
from robocasa_relations.start_poses import EDGE_DOWN_START_JOINTS, START_POSES
from robocasa_relations.suite import (
    SEED_BASE,
    build_demo_configs,
    generate_task,
    list_base_tasks,
    placement_commands,
)
from robocasa_relations.task_config import TASK_CONFIG_DIRECTORY

DIFFICULTIES = ("easy", "medium", "hard")
ORDER_FAMILY = "order"
TRAIN_ADDED_FAMILY = "train_added"
COMPOSITION_FAMILY = "composition"
THREE_STEP_PREFIX = "3step_"

# stem -> (has difficulty variants, trained extra orders as digit strings)
ORDER_PLAN: dict[str, tuple[bool, list[str]]] = {
    "2step_lemon_corn_in_pot": (True, ["10"]),
    "3step_apple_place_setting": (False, ["120"]),
    "3step_fruit_in_bowl": (True, ["201"]),
    "3step_pantry_around_tupperware": (True, ["102"]),
    "3step_unpack_groceries": (False, ["102"]),
}
# Orders left out of the benchmark: they were planned as trained orders but no scene
# was accepted, so they are neither trained nor tested.
UNGENERATED_ORDERS: dict[str, tuple[str, ...]] = {"3step_unpack_groceries": ("021",)}
# Three-step task with no trained second order, and its held-out orders.
COOKING_PREP_TASK = "3step_cooking_prep"
COOKING_PREP_HELD_OUT_ORDERS = ("021", "120", "201", "210")
# Two-step stems with no trained second order: the reversal is the held-out test.
HELD_OUT_STEM_TWO_STEP = (
    "2step_ketchup_scale_onion_pot",
    "2step_potatoes_on_cutting_board",
)
TRAIN_ADDED_LEVELS = ("easy", "medium")
# stem, base stem, commands (object, relation, target)
TRAIN_ADDED: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    (
        "2step_potatoes_left_of_cutting_board",
        "2step_potatoes_on_cutting_board",
        [
            ("potato", "left_of", "cutting_board"),
            ("sweet_potato", "left_of", "cutting_board"),
        ],
    )
]
# name, base task, {command index: new command}, optional (old, new object, donor)
CompositionTest = tuple[
    str,
    str,
    dict[int, tuple[str, str, str]],
    tuple[str, str, str] | None,
]
COMPOSITION_TESTS: list[CompositionTest] = [
    (
        "comp_boxed_drink_behind_plate",
        "3step_apple_place_setting",
        {1: ("boxed_drink", "behind", "plate")},
        None,
    ),
    (
        "comp_can_in_front_of_plate",
        "3step_apple_place_setting",
        {2: ("can", "in_front_of", "plate")},
        None,
    ),
    (
        "comp_lemon_left_of_pot",
        "3step_cooking_prep",
        {2: ("lemon", "left_of", "pot")},
        None,
    ),
    (
        "comp_can_left_of_digital_scale",
        "2step_can_weigh_and_move_right_easy",
        {1: ("can", "left_of", "digital_scale")},
        None,
    ),
    (
        "comp_apple_left_of_plate",
        "3step_apple_place_setting",
        {0: ("apple", "left_of", "plate")},
        None,
    ),
    (
        "comp_corn_right_of_pot",
        "3step_cooking_prep",
        {1: ("corn", "right_of", "pot")},
        None,
    ),
    (
        "comp_boxed_drink_right_of_plate",
        "3step_apple_place_setting",
        {1: ("boxed_drink", "right_of", "plate")},
        None,
    ),
    (
        "comp_boxed_drink_right_of_jug",
        "2step_drink_front_can_right_jug_easy",
        {1: ("boxed_drink", "right_of", "jug")},
        None,
    ),
    (
        "comp_potato_right_of_cutting_board",
        "2step_potatoes_on_cutting_board_easy",
        {0: ("potato", "right_of", "cutting_board")},
        None,
    ),
    (
        "comp_boxed_drink_on_plate",
        "3step_apple_place_setting",
        {1: ("boxed_drink", "on", "plate")},
        None,
    ),
    (
        "comp_can_on_plate",
        "3step_apple_place_setting",
        {2: ("can", "on", "plate")},
        None,
    ),
    (
        "comp_potato_on_plate",
        "1step_mango_on_plate_easy",
        {0: ("potato", "on", "plate")},
        ("mango", "potato", "2step_potatoes_on_cutting_board_easy"),
    ),
    (
        "comp_can_on_cutting_board",
        "2step_potatoes_on_cutting_board_easy",
        {1: ("can", "on", "cutting_board")},
        ("sweet_potato", "can", "3step_apple_place_setting"),
    ),
    (
        "comp_can_in_pot",
        "2step_lemon_corn_in_pot_easy",
        {0: ("can", "in", "pot")},
        ("lemon", "can", "3step_apple_place_setting"),
    ),
    (
        "comp_apple_in_bowl",
        "3step_fruit_in_bowl_easy",
        {0: ("apple", "in", "bowl")},
        ("avocado", "apple", "3step_apple_place_setting"),
    ),
    (
        "comp_corn_in_bowl",
        "3step_fruit_in_bowl_easy",
        {1: ("corn", "in", "bowl")},
        ("peach", "corn", "3step_cooking_prep"),
    ),
]
THREE_STEP_PERMUTATIONS = tuple(
    "".join(map(str, order))
    for order in itertools.permutations(range(3))
    if order != (0, 1, 2)
)


@dataclass(frozen=True)
class FamilyTask:
    """A family task: a base task with changed commands and maybe a swapped object."""

    name: str
    family: str
    source: str
    commands: tuple[dict[str, str], ...]
    swap: tuple[str, str, str] | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _commands(base: str) -> list[dict[str, str]]:
    config = yaml.safe_load((TASK_CONFIG_DIRECTORY / f"{base}.yaml").read_text())
    return [dict(command) for command in config["commands"]]


def _move(obj: str, relation: str, target: str) -> dict[str, str]:
    return {"action": "move", "object": obj, "relation": relation, "target": target}


def _variants(stem: str, has_difficulties: bool) -> list[str]:
    return [f"{stem}_{level}" for level in DIFFICULTIES] if has_difficulties else [stem]


def trained_orders(task: str) -> list[str]:
    """Trained extra orders of a base task (digit strings), empty if none."""
    for stem, (has_difficulties, orders) in ORDER_PLAN.items():
        if task in _variants(stem, has_difficulties):
            return list(orders)
    return []


def held_out_orders(task: str) -> list[str]:
    """Orders evaluated without demos on the identity task's scenes."""
    if task == COOKING_PREP_TASK:
        return list(COOKING_PREP_HELD_OUT_ORDERS)
    if any(task in _variants(stem, True) for stem in HELD_OUT_STEM_TWO_STEP):
        return ["10"]
    orders = trained_orders(task)
    if not orders or not task.startswith(THREE_STEP_PREFIX):
        return []
    skipped = UNGENERATED_ORDERS.get(task, ())
    return [
        order
        for order in THREE_STEP_PERMUTATIONS
        if order not in orders and order not in skipped
    ]


def order_family_tasks() -> list[FamilyTask]:
    """Trained reordered variants of the plan stems."""
    tasks = []
    for stem, (has_difficulties, orders) in ORDER_PLAN.items():
        for base in _variants(stem, has_difficulties):
            commands = _commands(base)
            for digits in orders:
                tasks.append(
                    FamilyTask(
                        name=f"{base}__order_{digits}",
                        family=ORDER_FAMILY,
                        source=base,
                        commands=tuple(commands[int(digit)] for digit in digits),
                        details={"order": [int(digit) for digit in digits]},
                    )
                )
    return tasks


def train_added_tasks() -> list[FamilyTask]:
    """Stems added to training with mirrored ``left_of`` commands."""
    return [
        FamilyTask(
            name=f"{stem}_{level}",
            family=TRAIN_ADDED_FAMILY,
            source=f"{base_stem}_{level}",
            commands=tuple(_move(*command) for command in commands),
        )
        for stem, base_stem, commands in TRAIN_ADDED
        for level in TRAIN_ADDED_LEVELS
    ]


def composition_tasks() -> list[FamilyTask]:
    """Evaluation-only tasks with an unseen (object, relation, destination) triple."""
    tasks = []
    for name, source, changes, swap in COMPOSITION_TESTS:
        commands = _commands(source)
        for index, command in changes.items():
            commands[index] = _move(*command)
        tasks.append(
            FamilyTask(
                name=name,
                family=COMPOSITION_FAMILY,
                source=source,
                commands=tuple(commands),
                swap=swap,
                details={
                    "novel_index": next(iter(changes)),
                    "triple": list(next(iter(changes.values()))),
                    "object_swap": swap is not None,
                },
            )
        )
    return tasks


def all_family_tasks() -> list[FamilyTask]:
    """Every family task in a fixed order."""
    return order_family_tasks() + train_added_tasks() + composition_tasks()


def family_manifest() -> list[dict[str, Any]]:
    """Task-level facts: source, trained order, held-out orders, composition triple."""
    rows = []
    for task in all_family_tasks():
        row: dict[str, Any] = {
            "name": task.name,
            "family": task.family,
            "source": task.source,
            **task.details,
        }
        if task.family == ORDER_FAMILY:
            row["held_out_orders"] = held_out_orders(task.source)
        rows.append(row)
    identity_rows = [
        {
            "name": base,
            "family": "order_eval",
            "source": base,
            "trained_orders": trained_orders(base),
            "held_out_orders": held_out_orders(base),
        }
        for base in list_base_tasks()
        if held_out_orders(base)
    ]
    return rows + identity_rows


def build_family_demo_configs(
    task: FamilyTask,
    stem: str,
    layout: int,
    style: int,
    seed: int,
    *,
    start_joints: tuple[float, ...] | None = EDGE_DOWN_START_JOINTS,
    lateral_half_range: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scene and task mappings of one family demo (options as in ``suite``)."""
    scene, task_config = build_demo_configs(
        task.source,
        stem,
        layout,
        style,
        seed,
        start_joints=start_joints,
        lateral_half_range=lateral_half_range,
    )
    task_config["commands"] = [dict(command) for command in task.commands]
    scene["placement_commands"] = placement_commands(task_config["commands"])
    if task.swap is not None:
        old_object, new_object, donor = task.swap
        scene["objects"] = [
            {**_donor_object(donor, new_object), "name": new_object}
            if entry["name"] == old_object
            else entry
            for entry in scene["objects"]
        ]
    return scene, task_config


def _donor_object(donor_task: str, object_type: str) -> dict[str, Any]:
    donor_config = yaml.safe_load(
        (TASK_CONFIG_DIRECTORY / f"{donor_task}.yaml").read_text()
    )
    donor_scene = yaml.safe_load(
        (SCENE_CONFIG_DIRECTORY / f"{donor_config['scene_name']}.yaml").read_text()
    )
    for entry in donor_scene["objects"]:
        if entry["type"] == object_type:
            placement = {
                "type": "random",
                **{k: v for k, v in entry["placement"].items() if k == "absolute_quat"},
            }
            return {**entry, "placement": placement}
    raise KeyError(f"{object_type} not in {donor_task}")


def main() -> None:
    """Write family demo configs, per-task manifests and the family task table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--start-pose", choices=tuple(START_POSES), default="edge_down")
    parser.add_argument("--lateral-half-range", type=float)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    exit_if_infeasible(
        find_infeasible_tasks(
            {
                task.name: build_family_demo_configs(task, "check", 12, 14, SEED_BASE)[
                    0
                ]
                for task in all_family_tasks()
            }
        )
    )
    arguments.config_dir.mkdir(parents=True, exist_ok=True)
    arguments.manifest_dir.mkdir(parents=True, exist_ok=True)
    for task in all_family_tasks():
        entries = generate_task(
            task.name,
            TASK_SEED_INDICES[task.name],
            arguments.config_dir,
            family=task.family,
            build=lambda stem, layout, style, seed, task=task: (
                build_family_demo_configs(
                    task,
                    stem,
                    layout,
                    style,
                    seed,
                    start_joints=START_POSES.get(arguments.start_pose),
                    lateral_half_range=arguments.lateral_half_range,
                )
            ),
        )
        errors = validate_manifest(entries)
        if errors:
            raise ValueError(f"{task.name}: {errors[:3]}")
        write_manifest(entries, arguments.manifest_dir / f"manifest_{task.name}.json")
    (arguments.manifest_dir / "families.json").write_text(
        json.dumps(family_manifest(), indent=1)
    )
    logging.info("wrote %d family tasks", len(all_family_tasks()))


if __name__ == "__main__":
    main()
