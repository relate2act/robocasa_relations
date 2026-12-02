"""Which directional commands cannot fit in the robot's placement box.

A directional command puts the source beyond its target along the relation axis, so the
target must leave room for the clearance and the source's depth inside the box. The
check is layout independent (the box is the same on every layout) and uses the real
object models. It is necessary, not sufficient: the sampler still decides each scene.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config

from robocasa_relations.relations import (
    DEFAULT_DIRECTIONAL_CLEARANCE_M,
    DIRECTIONAL_RELATIONS,
    REFERENCE_ROBOT_YAW,
    ROBOT_FRAME_DIRECTIONS,
    directional_clearance,
)
from robocasa_relations.scene_config import SceneConfig, WorkspaceConfig
from robocasa_relations.task_config import TaskRelation
from robocasa_relations.utils.scene_config_placement import (
    DESTINATION_MARGIN_M,
    _get_quaternion,
    _get_rotated_bounds,
    _rotation_2d,
)

LOGGER = logging.getLogger(__name__)


def find_infeasible_commands(scene: SceneConfig, objects: dict[str, Any]) -> list[str]:
    """Return one reason per directional command that cannot fit in the box.

    Args:
        scene: Scene whose ``placement_commands`` are checked.
        objects: Object models by name (anything with ``get_bbox_points``).

    Returns:
        Human-readable reasons; empty when every command can fit.
    """
    workspace = scene.workspace
    if workspace is None:
        return []
    robot_half_sizes = {
        name: _robot_half_size(scene, name, objects[name]) for name in objects
    }
    categories = {config.name: config.object_type for config in scene.objects}
    heights = {name: _height(scene, name, objects[name]) for name in objects}
    limits = _box_limits(workspace)
    lower = {name: limits[0].copy() for name in objects}
    upper = {name: limits[1].copy() for name in objects}
    reasons: list[str] = []
    for source, relation_name, target in scene.placement_commands:
        relation = TaskRelation(relation_name)
        if relation not in DIRECTIONAL_RELATIONS:
            continue
        axis = 0 if ROBOT_FRAME_DIRECTIONS[relation][0] != 0 else 1
        sign = ROBOT_FRAME_DIRECTIONS[relation][axis]
        gap = directional_clearance(
            relation,
            categories[source],
            categories[target],
            DEFAULT_DIRECTIONAL_CLEARANCE_M,
            source_height=heights[source],
            target_height=heights[target],
        )
        beyond = gap + 2 * robot_half_sizes[source][axis] + DESTINATION_MARGIN_M
        if sign > 0:
            upper[target][axis] = min(upper[target][axis], limits[1][axis] - beyond)
        else:
            lower[target][axis] = max(lower[target][axis], limits[0][axis] + beyond)
        orthogonal = 1 - axis
        span = limits[1][orthogonal] - limits[0][orthogonal]
        widest = 2 * max(
            robot_half_sizes[source][orthogonal], robot_half_sizes[target][orthogonal]
        )
        if widest > span:
            reasons.append(
                f"{source} {relation_name} {target}: width {widest:.3f} m exceeds "
                f"the {span:.3f} m of room across the relation axis"
            )
    for source, relation_name, target in scene.placement_commands:
        relation = TaskRelation(relation_name)
        if relation not in DIRECTIONAL_RELATIONS:
            continue
        axis = 0 if ROBOT_FRAME_DIRECTIONS[relation][0] != 0 else 1
        room = upper[target][axis] - lower[target][axis]
        depth = 2 * robot_half_sizes[target][axis]
        if depth > room:
            reasons.append(
                f"{source} {relation_name} {target}: target is {depth:.3f} m deep "
                f"along the relation axis but only {room:.3f} m of room is left "
                f"after the destination of its directional commands"
            )
    return list(dict.fromkeys(reasons))


def load_scene_objects(scene: SceneConfig) -> dict[str, Any]:
    """Build the scene headlessly (unconstrained) and return its object models."""
    scene = replace(scene, placement_commands=())
    env = robosuite.make(
        env_name=scene.environment,
        robots=scene.robot,
        controller_configs=load_composite_controller_config(
            controller=scene.controller, robot=scene.robot
        ),
        scene_config=scene,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        seed=0,
    )
    try:
        env.reset()
        return dict(env.objects)
    finally:
        env.close()


def objects_cache_key(scene_data: dict[str, Any]) -> str:
    """Return a key that is equal for scenes whose objects are identical."""
    return json.dumps(scene_data["objects"], sort_keys=True)


def _robot_half_size(scene: SceneConfig, name: str, obj: Any) -> np.ndarray:
    config = next(config for config in scene.objects if config.name == name)
    minimum, maximum = _get_rotated_bounds(
        obj, _get_quaternion(config, REFERENCE_ROBOT_YAW)
    )
    world_half = (maximum - minimum)[:2] / 2
    return np.abs(_rotation_2d(REFERENCE_ROBOT_YAW).T) @ world_half


def _height(scene: SceneConfig, name: str, obj: Any) -> float:
    config = next(config for config in scene.objects if config.name == name)
    minimum, maximum = _get_rotated_bounds(
        obj, _get_quaternion(config, REFERENCE_ROBOT_YAW)
    )
    return float(maximum[2] - minimum[2])


def _box_limits(workspace: WorkspaceConfig) -> tuple[np.ndarray, np.ndarray]:
    low = np.array([workspace.forward_range[0], workspace.lateral_range[0]])
    high = np.array([workspace.forward_range[1], workspace.lateral_range[1]])
    return low + workspace.margin, high - workspace.margin


def find_infeasible_tasks(
    scene_by_task: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    """Check every task's directional commands; return reasons by infeasible task.

    Args:
        scene_by_task: Scene mapping (with ``placement_commands``) of one demo of each
            task. The box is the same on every layout, so one demo decides the task.

    Returns:
        Reasons by task name, only for tasks with at least one infeasible command.
    """
    objects_by_key: dict[str, dict[str, Any]] = {}
    infeasible: dict[str, list[str]] = {}
    for task, scene_data in scene_by_task.items():
        scene = SceneConfig.from_dict(scene_data)
        key = objects_cache_key(scene_data)
        if key not in objects_by_key:
            LOGGER.info("Measuring the objects of %s", task)
            objects_by_key[key] = load_scene_objects(scene)
        reasons = find_infeasible_commands(scene, objects_by_key[key])
        if reasons:
            infeasible[task] = reasons
    return infeasible


def exit_if_infeasible(infeasible: dict[str, list[str]]) -> None:
    """Log the full infeasible list and exit non-zero if it is not empty."""
    if not infeasible:
        return
    for task, reasons in infeasible.items():
        for reason in reasons:
            LOGGER.error("INFEASIBLE %s: %s", task, reason)
    raise SystemExit(
        f"{len(infeasible)} task(s) have directional commands that cannot fit in the "
        "placement box on any layout; nothing written"
    )
