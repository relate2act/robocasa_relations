"""Directional object relations in the robot base frame at episode start.

The robot frame has ``x_r`` pointing forward, ``y_r`` pointing left and ``z`` up. The
oracle planning predicate, the success checker and the label generator all call
:func:`relation_holds`, so they cannot disagree. Relations are translation invariant,
so only the robot yaw at the first tick of the episode is needed.
"""

from __future__ import annotations

import numpy as np

from robocasa_relations.task_config import TaskRelation

DEFAULT_TOLERANCE_M = 0.025
FINGER_PROTRUSION_CLEARANCE_M = 0.025
DEFAULT_DIRECTIONAL_CLEARANCE_M = 0.04
# Extra lateral gap when the target is taller than the source's grasp point: the
# open finger on the target's side lowers beside it (measured 2026-10-29: 0.12 m of
# finger allowance succeeded where 0.05 and 0.08 m failed, for a can beside a jug).
TALL_TARGET_LATERAL_ALLOWANCE_M = 0.095
REFERENCE_ROBOT_YAW = np.pi
AXIS_ALIGNMENT_TOLERANCE_RAD = 1e-3

# Unit vector in the robot frame (x_r, y_r) from the target towards the source.
ROBOT_FRAME_DIRECTIONS: dict[TaskRelation, tuple[float, float]] = {
    TaskRelation.IN_FRONT_OF: (-1.0, 0.0),
    TaskRelation.BEHIND: (1.0, 0.0),
    TaskRelation.LEFT_OF: (0.0, 1.0),
    TaskRelation.RIGHT_OF: (0.0, -1.0),
}

DIRECTIONAL_RELATIONS = tuple(ROBOT_FRAME_DIRECTIONS)

# World-axis labels as robot-frame relations for a robot facing world -x (layout 48).
WORLD_AXIS_TO_ROBOT_RELATIONS: dict[TaskRelation, TaskRelation] = {
    TaskRelation.LEFT_OF: TaskRelation.BEHIND,
    TaskRelation.RIGHT_OF: TaskRelation.IN_FRONT_OF,
    TaskRelation.BEHIND: TaskRelation.LEFT_OF,
    TaskRelation.IN_FRONT_OF: TaskRelation.RIGHT_OF,
}


def relation_holds(
    relation: TaskRelation,
    source_extents: np.ndarray,
    target_extents: np.ndarray,
    robot_yaw_at_start: float,
    tolerance: float = DEFAULT_TOLERANCE_M,
) -> bool:
    """Check a directional relation between two axis-aligned world boxes.

    The source must be separated from the target along the relation axis (within
    ``tolerance``) and overlap it on the orthogonal axis.
    Boxes are rotated into the robot frame and re-bounded, which is exact when the
    robot yaw is a multiple of 90 degrees.

    Args:
        relation: One of left_of, right_of, in_front_of, behind.
        source_extents: ``[[min_x, min_y], [max_x, max_y]]`` in world coordinates.
            Extra columns (z) are ignored.
        target_extents: Same layout as ``source_extents``.
        robot_yaw_at_start: Robot base yaw about world z at the first tick, radians.
        tolerance: Allowed overlap along the relation axis, meters.

    Returns:
        True when the relation holds.
    """
    source = to_robot_extents(source_extents, robot_yaw_at_start)
    target = to_robot_extents(target_extents, robot_yaw_at_start)
    if relation is TaskRelation.LEFT_OF:
        return _separated_and_overlapping(
            source, target, 1, tolerance, source_high=True
        )
    if relation is TaskRelation.RIGHT_OF:
        return _separated_and_overlapping(
            source, target, 1, tolerance, source_high=False
        )
    if relation is TaskRelation.BEHIND:
        return _separated_and_overlapping(
            source, target, 0, tolerance, source_high=True
        )
    if relation is TaskRelation.IN_FRONT_OF:
        return _separated_and_overlapping(
            source, target, 0, tolerance, source_high=False
        )
    raise ValueError(f"Not a directional relation: {relation}")


def to_robot_extents(extents: np.ndarray, robot_yaw: float) -> np.ndarray:
    """Rotate a world xy box into the robot frame and return its bounding box."""
    (min_x, min_y), (max_x, max_y) = np.asarray(extents)[:, :2]
    corners = np.array([[min_x, min_y], [min_x, max_y], [max_x, min_y], [max_x, max_y]])
    forward = np.array([np.cos(robot_yaw), np.sin(robot_yaw)])
    left = np.array([-np.sin(robot_yaw), np.cos(robot_yaw)])
    robot_corners = np.stack((corners @ forward, corners @ left), axis=1)
    return np.stack((robot_corners.min(axis=0), robot_corners.max(axis=0)))


def yaw_rotation_quaternion_wxyz(yaw: float) -> np.ndarray:
    """Return the wxyz quaternion of a rotation about world z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def world_direction(relation: TaskRelation, robot_yaw: float) -> np.ndarray:
    """Return the world unit vector from the target towards a source satisfying it.

    The oracle plans placements along world axes, so the result must be axis aligned.

    Raises:
        ValueError: If the robot yaw is not a multiple of 90 degrees.
    """
    quarter_turns = robot_yaw / (np.pi / 2)
    if (
        abs(quarter_turns - round(quarter_turns)) * np.pi / 2
        > AXIS_ALIGNMENT_TOLERANCE_RAD
    ):
        raise ValueError(f"Robot yaw {robot_yaw:.4f} rad is not axis aligned")
    forward_component, left_component = ROBOT_FRAME_DIRECTIONS[relation]
    yaw = round(quarter_turns) * np.pi / 2
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    left = np.array([-np.sin(yaw), np.cos(yaw)])
    return np.round(forward_component * forward + left_component * left)


def directional_clearance(
    relation: TaskRelation,
    source_category: str,
    target_category: str,
    default_clearance: float,
    source_height: float,
    target_height: float,
) -> float:
    """Return the gap in meters between the source and target at a directional drop.

    Args:
        relation: Directional relation of the command.
        source_category: Object category of the moved object.
        target_category: Object category of the target.
        default_clearance: Clearance for ordinary objects.
        source_height: Height of the moved object, meters.
        target_height: Height of the target, meters.

    Returns:
        Gap left between the two bounding boxes along the relation axis.
    """
    clearance = default_clearance
    if source_category == "jam":
        clearance = 0.08
    elif source_category == "basket":
        clearance = 0.01
    elif source_category == "tupperware":
        clearance = 0.10
    if target_category == "basket":
        clearance = max(clearance, 0.08)
    if relation in (TaskRelation.LEFT_OF, TaskRelation.RIGHT_OF):
        clearance += FINGER_PROTRUSION_CLEARANCE_M
        if target_height > source_height / 2:
            clearance += TALL_TARGET_LATERAL_ALLOWANCE_M
    return clearance


def directional_destination_center(
    relation: TaskRelation,
    robot_yaw: float,
    source_half_size: np.ndarray,
    target_center: np.ndarray,
    target_half_size: np.ndarray,
    clearance: float,
) -> np.ndarray:
    """Return the world xy centre where a directional drop puts the source.

    The source sits ``clearance`` beyond the target along the relation axis and is
    centred on the target across it.

    Args:
        relation: Directional relation of the command.
        robot_yaw: Robot yaw at episode start.
        source_half_size: World-axis half extents (x, y) of the source.
        target_center: World xy centre of the target.
        target_half_size: World-axis half extents (x, y) of the target.
        clearance: Gap from :func:`directional_clearance`.

    Returns:
        World (x, y) centre of the source at the drop.
    """
    direction = world_direction(relation, robot_yaw)
    relation_axis = 0 if direction[0] != 0 else 1
    center = np.array(target_center[:2], dtype=float)
    center[relation_axis] += direction[relation_axis] * (
        source_half_size[relation_axis] + target_half_size[relation_axis] + clearance
    )
    return center


def _separated_and_overlapping(
    source: np.ndarray,
    target: np.ndarray,
    axis: int,
    tolerance: float,
    *,
    source_high: bool,
) -> bool:
    orthogonal = 1 - axis
    if source_high:
        separated = source[0, axis] >= target[1, axis] - tolerance
    else:
        separated = source[1, axis] <= target[0, axis] + tolerance
    overlapping = min(source[1, orthogonal], target[1, orthogonal]) >= max(
        source[0, orthogonal], target[0, orthogonal]
    )
    return bool(separated and overlapping)
