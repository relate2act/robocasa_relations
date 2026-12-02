"""Robot-frame directional relations on synthetic boxes."""

import numpy as np
import pytest

from robocasa_relations.relations import (
    WORLD_AXIS_TO_ROBOT_RELATIONS,
    relation_holds,
    to_robot_extents,
    world_direction,
)
from robocasa_relations.task_config import TaskRelation

DIRECTIONAL = tuple(WORLD_AXIS_TO_ROBOT_RELATIONS)
FACING_MINUS_X = np.pi
TOLERANCE = 0.025


def box(center: tuple[float, float], half: tuple[float, float]) -> np.ndarray:
    center_array, half_array = np.array(center), np.array(half)
    return np.stack((center_array - half_array, center_array + half_array))


def world_axis_relation_holds(
    relation: TaskRelation, source: np.ndarray, target: np.ndarray
) -> bool:
    """The world-axis predicate, kept as the reference."""

    def overlap(axis: int) -> bool:
        other = 1 - axis
        return min(source[1, other], target[1, other]) >= max(
            source[0, other], target[0, other]
        )

    checks = {
        TaskRelation.LEFT_OF: (0, source[1, 0] <= target[0, 0] + TOLERANCE),
        TaskRelation.RIGHT_OF: (0, source[0, 0] >= target[1, 0] - TOLERANCE),
        TaskRelation.BEHIND: (1, source[1, 1] <= target[0, 1] + TOLERANCE),
        TaskRelation.IN_FRONT_OF: (1, source[0, 1] >= target[1, 1] - TOLERANCE),
    }
    axis, separated = checks[relation]
    return separated and overlap(axis)


def test_robot_facing_plus_x_uses_forward_and_left_axes() -> None:
    target = box((0.0, 0.0), (0.1, 0.1))

    assert relation_holds(TaskRelation.BEHIND, box((0.5, 0.0), (0.1, 0.1)), target, 0.0)
    assert relation_holds(
        TaskRelation.IN_FRONT_OF, box((-0.5, 0.0), (0.1, 0.1)), target, 0.0
    )
    assert relation_holds(
        TaskRelation.LEFT_OF, box((0.0, 0.5), (0.1, 0.1)), target, 0.0
    )
    assert relation_holds(
        TaskRelation.RIGHT_OF, box((0.0, -0.5), (0.1, 0.1)), target, 0.0
    )


def test_robot_facing_minus_x_reproduces_the_v1_rotation() -> None:
    target = box((1.0, -2.0), (0.1, 0.1))
    offsets = {
        TaskRelation.LEFT_OF: (-0.5, 0.0),
        TaskRelation.RIGHT_OF: (0.5, 0.0),
        TaskRelation.BEHIND: (0.0, -0.5),
        TaskRelation.IN_FRONT_OF: (0.0, 0.5),
    }
    for world_relation, offset in offsets.items():
        source = box((1.0 + offset[0], -2.0 + offset[1]), (0.05, 0.05))
        assert world_axis_relation_holds(world_relation, source, target)
        new_relation = WORLD_AXIS_TO_ROBOT_RELATIONS[world_relation]
        assert relation_holds(new_relation, source, target, FACING_MINUS_X)
        for other in DIRECTIONAL:
            if other is not new_relation:
                assert not relation_holds(other, source, target, FACING_MINUS_X)


def test_random_boxes_match_v1_predicate_after_relabeling() -> None:
    rng = np.random.default_rng(0)
    for _ in range(500):
        source = box(tuple(rng.uniform(-0.5, 0.5, 2)), tuple(rng.uniform(0.02, 0.2, 2)))
        target = box(tuple(rng.uniform(-0.5, 0.5, 2)), tuple(rng.uniform(0.02, 0.2, 2)))
        for world_relation in DIRECTIONAL:
            expected = world_axis_relation_holds(world_relation, source, target)
            actual = relation_holds(
                WORLD_AXIS_TO_ROBOT_RELATIONS[world_relation],
                source,
                target,
                FACING_MINUS_X,
                TOLERANCE,
            )
            assert actual == expected


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("relation", DIRECTIONAL)
def test_rotating_scene_and_robot_together_keeps_the_result(
    relation: TaskRelation, quarter_turns: int
) -> None:
    rng = np.random.default_rng(quarter_turns)
    angle = quarter_turns * np.pi / 2
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    for _ in range(100):
        source = box(tuple(rng.uniform(-0.5, 0.5, 2)), (0.1, 0.05))
        target = box(tuple(rng.uniform(-0.5, 0.5, 2)), (0.08, 0.12))
        rotated_source = rotated_box(source, rotation)
        rotated_target = rotated_box(target, rotation)

        assert relation_holds(relation, source, target, 0.0) == relation_holds(
            relation, rotated_source, rotated_target, angle
        )


def rotated_box(extents: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    corners = np.array([[x, y] for x in extents[:, 0] for y in extents[:, 1]])
    rotated = np.round(corners @ rotation.T, 12)
    return np.stack((rotated.min(axis=0), rotated.max(axis=0)))


def test_overlap_on_the_orthogonal_axis_is_required() -> None:
    target = box((0.0, 0.0), (0.1, 0.1))
    beside_but_offset = box((0.5, 0.5), (0.1, 0.1))

    assert not relation_holds(TaskRelation.BEHIND, beside_but_offset, target, 0.0)


def test_tolerance_allows_small_penetration() -> None:
    target = box((0.0, 0.0), (0.1, 0.1))
    source = box((0.2 - 0.01, 0.0), (0.1, 0.1))

    assert relation_holds(TaskRelation.BEHIND, source, target, 0.0, tolerance=0.025)
    assert not relation_holds(TaskRelation.BEHIND, source, target, 0.0, tolerance=0.0)


def test_extra_z_columns_are_ignored() -> None:
    source = np.array([[0.4, -0.1, 0.9], [0.6, 0.1, 1.1]])
    target = np.array([[-0.1, -0.1, 0.9], [0.1, 0.1, 1.0]])

    assert relation_holds(TaskRelation.BEHIND, source, target, 0.0)


def test_to_robot_extents_rotates_the_box() -> None:
    extents = box((1.0, 0.0), (0.2, 0.1))

    rotated = to_robot_extents(extents, np.pi / 2)

    np.testing.assert_allclose(rotated, [[-0.1, -1.2], [0.1, -0.8]], atol=1e-12)


@pytest.mark.parametrize(
    ("relation", "expected"),
    [
        (TaskRelation.LEFT_OF, (0.0, -1.0)),
        (TaskRelation.RIGHT_OF, (0.0, 1.0)),
        (TaskRelation.BEHIND, (-1.0, 0.0)),
        (TaskRelation.IN_FRONT_OF, (1.0, 0.0)),
    ],
)
def test_world_direction_for_robot_facing_minus_x(
    relation: TaskRelation, expected: tuple[float, float]
) -> None:
    np.testing.assert_array_equal(
        world_direction(relation, FACING_MINUS_X), np.array(expected)
    )


def test_world_direction_rejects_diagonal_robots() -> None:
    with pytest.raises(ValueError, match="axis aligned"):
        world_direction(TaskRelation.LEFT_OF, np.pi / 4)


def test_world_direction_accepts_the_recorded_layout_48_yaw() -> None:
    recorded_yaw = np.pi - 3.1e-4

    np.testing.assert_array_equal(
        world_direction(TaskRelation.BEHIND, recorded_yaw), np.array([-1.0, 0.0])
    )


def test_in_and_on_are_not_directional() -> None:
    with pytest.raises(ValueError, match="Not a directional relation"):
        relation_holds(TaskRelation.IN, np.zeros((2, 2)), np.zeros((2, 2)), 0.0)


def test_lateral_clearance_grows_only_for_targets_taller_than_the_grasp_point() -> None:
    from robocasa_relations.relations import (
        FINGER_PROTRUSION_CLEARANCE_M,
        TALL_TARGET_LATERAL_ALLOWANCE_M,
        directional_clearance,
    )
    from robocasa_relations.task_config import TaskRelation

    flat = directional_clearance(
        TaskRelation.RIGHT_OF, "can", "plate", 0.04, 0.10, 0.02
    )
    tall = directional_clearance(TaskRelation.RIGHT_OF, "can", "jug", 0.04, 0.10, 0.137)
    depth = directional_clearance(TaskRelation.BEHIND, "can", "jug", 0.04, 0.10, 0.137)

    assert flat == pytest.approx(0.04 + FINGER_PROTRUSION_CLEARANCE_M)
    assert tall == pytest.approx(flat + TALL_TARGET_LATERAL_ALLOWANCE_M)
    assert depth == pytest.approx(0.04)
