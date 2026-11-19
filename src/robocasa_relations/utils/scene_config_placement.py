"""Exact and randomized object placement for config-driven RoboCasa scenes."""

from __future__ import annotations

import functools
import logging
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from robocasa.utils.errors import PlacementError
from robosuite.utils.transform_utils import convert_quat, quat2mat

from robocasa_relations.relations import (
    DEFAULT_DIRECTIONAL_CLEARANCE_M,
    DIRECTIONAL_RELATIONS,
    REFERENCE_ROBOT_YAW,
    directional_clearance,
    directional_destination_center,
    relation_holds,
    world_direction,
    yaw_rotation_quaternion_wxyz,
)
from robocasa_relations.scene_config import (
    PlacementRelation,
    SceneConfig,
    SceneConfigError,
    SceneObjectConfig,
    WorkspaceConfig,
)
from robocasa_relations.task_config import TaskRelation

IDENTITY_QUATERNION = np.asarray([1.0, 0.0, 0.0, 0.0])
PLACEMENT_RELATION_TO_TASK_RELATION = {
    PlacementRelation.LEFT: TaskRelation.LEFT_OF,
    PlacementRelation.RIGHT: TaskRelation.RIGHT_OF,
    PlacementRelation.IN_FRONT_OF: TaskRelation.IN_FRONT_OF,
    PlacementRelation.BEHIND: TaskRelation.BEHIND,
}
MAX_RANDOM_OBJECT_ATTEMPTS = 500
# The oracle measures the destination from simulated bounds, which can exceed the
# model's box by a few millimetres; the sampler keeps this much extra room.
DESTINATION_MARGIN_M = 0.01
# A tall object the oracle lifts must have its far corner within this radius of the
# base: the constrained Cartesian lift fails in IK about halfway up when a tall
# bottle is placed farther out (8 of 8 lift failures at 0.735-0.761 m in the pilot).
LIFT_REACH_RADIUS_M = 0.72
# Only objects at least this tall are held to it (mustard and ketchup are 0.15 m; a
# limit for every moved object made the three-object teapot scene unbuildable).
LIFT_REACH_MIN_HEIGHT_M = 0.12
MAX_RELATION_PLACEMENT_ATTEMPTS = 50
MAX_RANDOM_SCENE_ATTEMPTS = 100
MIN_OBJECT_CLEARANCE_M = 0.08
LOGGER = logging.getLogger(__name__)


Rectangle = tuple[np.ndarray, np.ndarray]
SUPPORT_SAMPLES_PER_AXIS = 5


@dataclass(frozen=True)
class PlacementWorkspace:
    """World geometry for a robot-local random-placement workspace.

    ``support_rectangles`` are the axis-aligned world xy extents of the surface pieces
    objects may stand on (their union; cutouts such as a sink basin are the gaps).
    ``blocked_rectangles`` are footprints objects must not overlap (fixtures and
    accessories standing on the surface); the tuple is empty where there are none.
    """

    robot_position: np.ndarray
    robot_yaw: float
    forward_range: tuple[float, float]
    lateral_range: tuple[float, float]
    support_z: float
    fixture_p0: np.ndarray
    fixture_px: np.ndarray
    fixture_py: np.ndarray
    margin: float
    max_robot_radius: float | None = None
    random_placement_fraction: float = 1.0
    random_forward_placement_fraction: float | None = None
    random_lateral_placement_fraction: float | None = None
    support_rectangles: tuple[Rectangle, ...] = ()
    blocked_rectangles: tuple[Rectangle, ...] = ()


Placement = tuple[np.ndarray, np.ndarray, Any]


class ConfiguredScenePlacementSampler:
    """Resolve scene placements using sampled object bounds and scene constraints."""

    def __init__(
        self,
        scene_config: SceneConfig,
        objects: dict[str, Any],
        rng: np.random.Generator | None = None,
        workspace: PlacementWorkspace | None = None,
        robot_yaw: float = REFERENCE_ROBOT_YAW,
    ):
        """Create a sampler.

        Args:
            scene_config: Scene to place.
            objects: Sampled object models by name.
            rng: Random generator for stochastic placements.
            workspace: Robot-local random-placement workspace, if configured.
            robot_yaw: Robot base yaw at episode start. Relation words and
                ``absolute_quat`` yaw are interpreted in the robot frame; the
                default is the reference yaw the bundled scenes are written for.
        """
        self.robot_yaw = robot_yaw
        self.scene_config = scene_config
        self.objects = objects
        self.rng = rng if rng is not None else np.random.default_rng()
        self.workspace = workspace
        self._object_configs = {
            object_config.name: object_config for object_config in scene_config.objects
        }
        self.rejections: Counter[str] = Counter()
        moves = Counter(source for source, _, _ in scene_config.placement_commands)
        self._moved_objects = set(moves)
        self._moved_twice = {name for name, count in moves.items() if count > 1}
        self._directional_commands: dict[str, list[tuple[str, TaskRelation]]] = {}
        for source, relation, target in scene_config.placement_commands:
            if TaskRelation(relation) in DIRECTIONAL_RELATIONS:
                self._directional_commands.setdefault(target, []).append(
                    (source, TaskRelation(relation))
                )

    def sample(
        self,
        placed_objects: dict[str, tuple[Any, Any, Any]] | None = None,
        reference: str | tuple[float, float, float] | None = None,
        on_top: bool = True,
    ) -> dict[str, Placement]:
        """Calculate all configured object poses.

        Args:
            placed_objects: Existing fixture placements. They remain managed by Kitchen
                and are not returned by this sampler.
            reference: Unused compatibility argument for RoboCasa samplers.
            on_top: Unused compatibility argument for RoboCasa samplers.

        Returns:
            Object names mapped to `(position, quaternion, object)` tuples.

        Raises:
            PlacementError: If sampled placements cannot satisfy scene constraints.
            SceneConfigError: If a fixed object crosses the workspace.
        """
        del placed_objects, reference, on_top
        stochastic_names: set[str] = set()
        for object_config in self.scene_config.objects_in_placement_order():
            if (
                object_config.random_placement
                or len(object_config.relative_to_options) > 1
                or len(object_config.relation_options) > 1
                or object_config.distance_range is not None
                or object_config.orthogonal_jitter_range is not None
                or object_config.relative_to in stochastic_names
            ):
                stochastic_names.add(object_config.name)
        attempt_count = MAX_RANDOM_SCENE_ATTEMPTS if stochastic_names else 1
        workspace_rejections = 0
        collision_rejections = 0
        last_workspace_violations: dict[str, str] = {}
        last_placement_failure = ""
        for _ in range(attempt_count):
            placements = self._sample_all_objects(stochastic_names)
            if placements is None:
                self.rejections["scene_placement_failed"] += 1
                workspace_rejections += 1
                last_placement_failure = self._last_placement_failure
                continue
            if not self._validate_workspace(placements, stochastic_names):
                workspace_rejections += 1
                last_workspace_violations = {
                    name: violation
                    for name, (position, quaternion, obj) in placements.items()
                    if name in stochastic_names
                    and (
                        violation := _get_workspace_violation(
                            obj, position, quaternion, self._object_workspace(name)
                        )
                    )
                    is not None
                }
                continue
            if _random_objects_are_collision_free(self.scene_config, placements):
                satisfied = self._get_satisfied_command(placements)
                if satisfied is not None:
                    self.rejections["already_satisfied"] += 1
                    LOGGER.info("Resampling: %s already holds", satisfied)
                    continue
                LOGGER.info(
                    "Accepted scene relation choices: %s", self._sampled_relations
                )
                return placements
            collision_rejections += 1

        raise PlacementError(
            "Could not find collision-free random scene placements after "
            f"{attempt_count} samples ({workspace_rejections} outside workspace, "
            f"{collision_rejections} colliding); last workspace violations: "
            f"{last_workspace_violations}; last placement failure: "
            f"{last_placement_failure}"
        )

    def _sample_all_objects(
        self, stochastic_names: set[str]
    ) -> dict[str, Placement] | None:
        placements: dict[str, Placement] = {}
        self._sampled_relations: dict[str, tuple[str, str]] = {}
        for object_config in self._placement_order():
            workspace_rejections = 0
            collision_rejections = 0
            placement_errors = 0
            last_violation = ""
            object_attempts = (
                MAX_RELATION_PLACEMENT_ATTEMPTS
                if object_config.name in stochastic_names
                else 1
            )
            accepted_placement: Placement | None = None
            for _ in range(object_attempts):
                sampled_config = _sample_relation_choice(object_config, self.rng)
                obj = self.objects[sampled_config.name]
                quaternion = _get_quaternion(sampled_config, self.robot_yaw)
                local_minimum, local_maximum = _get_rotated_bounds(obj, quaternion)

                try:
                    if sampled_config.absolute_position is not None:
                        position = _position_from_contact_point(
                            np.asarray(sampled_config.absolute_position, dtype=float),
                            local_minimum,
                            local_maximum,
                        )
                    elif sampled_config.random_placement:
                        position = self._sample_random_position(
                            self._object_workspace(sampled_config.name),
                            obj,
                            quaternion,
                            local_minimum,
                            local_maximum,
                            placements,
                        )
                    else:
                        position = _resolve_relative_position(
                            sampled_config,
                            local_minimum,
                            local_maximum,
                            placements,
                            self.rng,
                            self.robot_yaw,
                        )
                except PlacementError:
                    placement_errors += 1
                    continue

                if self.workspace is not None:
                    violation = _get_workspace_violation(
                        obj,
                        position,
                        quaternion,
                        self._object_workspace(sampled_config.name),
                    ) or self._get_destination_violation(
                        sampled_config.name, obj, position, quaternion
                    )
                    if violation is not None:
                        if sampled_config.name not in stochastic_names:
                            raise SceneConfigError(
                                f"Object '{sampled_config.name}' is outside the "
                                f"configured workspace: {violation}"
                            )
                        workspace_rejections += 1
                        self.rejections["object_workspace"] += 1
                        last_violation = violation
                        continue

                placement = (position, quaternion, obj)
                if (
                    sampled_config.name in stochastic_names
                    or any(name in stochastic_names for name in placements)
                ) and _intersects_placed_object(obj, position, quaternion, placements):
                    collision_rejections += 1
                    continue
                accepted_placement = placement
                if (
                    sampled_config.relative_to_options
                    or sampled_config.relation_options
                ):
                    self._sampled_relations[sampled_config.name] = (
                        sampled_config.relative_to or "",
                        sampled_config.relation.value
                        if sampled_config.relation is not None
                        else "",
                    )
                break

            if accepted_placement is None:
                self._last_placement_failure = (
                    f"{object_config.name}: {workspace_rejections} workspace, "
                    f"{collision_rejections} collision, {placement_errors} "
                    f"placement failures; last violation={last_violation!r}"
                )
                return None
            placements[object_config.name] = accepted_placement
        return placements

    def _get_satisfied_command(self, placements: dict[str, Placement]) -> str | None:
        """Return a directional command that already holds in the sampled scene.

        Only commands whose source and target are not moved by an earlier command are
        judged: their start state is what the oracle will see at execution time, and
        the collector rejects such scenes ("already satisfied"); rejecting them here
        saves the wasted attempt.
        """
        moved: set[str] = set()
        for source, relation_name, target in self.scene_config.placement_commands:
            relation = TaskRelation(relation_name)
            if (
                relation in DIRECTIONAL_RELATIONS
                and source not in moved
                and target not in moved
                and relation_holds(
                    relation,
                    _world_extents(placements[source]),
                    _world_extents(placements[target]),
                    self.robot_yaw,
                )
            ):
                return f"{source} {relation_name} {target}"
            moved.add(source)
        return None

    def _get_destination_violation(
        self,
        target_name: str,
        target: Any,
        position: np.ndarray,
        quaternion: np.ndarray,
    ) -> str | None:
        """Describe a directional command whose destination is out of reach.

        The destination is where the oracle puts the source: beyond the target along
        the relation axis, centred on it across. Its bounding box must satisfy the
        same box and reach limits as any placed object.
        """
        assert self.workspace is not None
        target_minimum, target_maximum = _get_rotated_bounds(target, quaternion)
        target_center = position[:2] + (target_minimum + target_maximum)[:2] / 2
        target_half_size = (target_maximum - target_minimum)[:2] / 2
        for source_name, relation in self._directional_commands.get(target_name, []):
            source_config = self._object_configs[source_name]
            source_minimum, source_maximum = _get_rotated_bounds(
                self.objects[source_name],
                _get_quaternion(source_config, self.robot_yaw),
            )
            source_half_size = (source_maximum - source_minimum)[:2] / 2
            clearance = directional_clearance(
                relation,
                source_config.object_type,
                self._object_configs[target_name].object_type,
                DEFAULT_DIRECTIONAL_CLEARANCE_M,
                source_height=float(source_maximum[2] - source_minimum[2]),
                target_height=float(target_maximum[2] - target_minimum[2]),
            )
            destination = directional_destination_center(
                relation,
                self.robot_yaw,
                source_half_size,
                target_center,
                target_half_size,
                clearance,
            )
            corners = np.array(
                [
                    destination + np.array([sign_x, sign_y]) * source_half_size
                    for sign_x in (-1, 1)
                    for sign_y in (-1, 1)
                ]
            )
            robot_local_points = (
                corners - self.workspace.robot_position[:2]
            ) @ _rotation_2d(self.workspace.robot_yaw)
            violation = get_reach_violation(
                robot_local_points,
                replace(
                    self.workspace,
                    margin=self.workspace.margin + DESTINATION_MARGIN_M,
                ),
                will_be_lifted=source_name in self._moved_twice
                and source_maximum[2] - source_minimum[2] >= LIFT_REACH_MIN_HEIGHT_M,
            )
            if violation is not None:
                return (
                    f"destination of '{source_name} {relation.value} {target_name}' "
                    f"is out of reach: {violation}"
                )
        return None

    def _validate_workspace(
        self, placements: dict[str, Placement], stochastic_names: set[str]
    ) -> bool:
        """Retry sampled placements that cross the workspace boundary."""
        if self.workspace is None:
            return True
        retry_required = False
        for object_name, (position, quaternion, obj) in placements.items():
            violation = _get_workspace_violation(
                obj, position, quaternion, self._object_workspace(object_name)
            )
            if violation is not None:
                if object_name in stochastic_names:
                    retry_required = True
                    continue
                raise SceneConfigError(
                    f"Object '{object_name}' is outside the configured workspace: "
                    f"{violation}"
                )
        return not retry_required

    def _placement_order(self) -> list[SceneObjectConfig]:
        """Return dependency order with outside-workspace objects placed last.

        Such objects are typically distractors; placing them last keeps them from
        taking the space that task objects need inside the workspace.
        """
        return sorted(
            self.scene_config.objects_in_placement_order(),
            key=lambda object_config: (
                object_config.outside_workspace_margin is not None
            ),
        )

    def _is_tall_and_moved(self, object_name: str) -> bool:
        """Whether a command moves the object and it is tall enough to be held to the
        lift reach limit."""
        if object_name not in self._moved_objects:
            return False
        minimum, maximum = _get_rotated_bounds(
            self.objects[object_name],
            _get_quaternion(self._object_configs[object_name], self.robot_yaw),
        )
        return bool(maximum[2] - minimum[2] >= LIFT_REACH_MIN_HEIGHT_M)

    def _object_workspace(self, object_name: str) -> PlacementWorkspace | None:
        """Return the workspace an object must stay in.

        Objects with ``outside_workspace_margin`` (typically distractors the robot
        never touches) use the robot workspace expanded by that margin, sampled over
        its full extent and without the reach-radius limit. They must still lie on
        the supporting fixture.
        """
        margin = self._object_configs[object_name].outside_workspace_margin
        if self.workspace is None:
            return self.workspace
        if margin is None:
            if not self._is_tall_and_moved(object_name):
                return self.workspace
            return replace(
                self.workspace,
                max_robot_radius=reach_radius_limit(self.workspace, True),
            )
        forward_minimum, forward_maximum = self.workspace.forward_range
        lateral_minimum, lateral_maximum = self.workspace.lateral_range
        return replace(
            self.workspace,
            forward_range=(forward_minimum - margin, forward_maximum + margin),
            lateral_range=(lateral_minimum - margin, lateral_maximum + margin),
            max_robot_radius=None,
            random_placement_fraction=1.0,
            random_forward_placement_fraction=None,
            random_lateral_placement_fraction=None,
        )

    def _sample_random_position(
        self,
        workspace: PlacementWorkspace | None,
        obj: Any,
        quaternion: np.ndarray,
        local_minimum: np.ndarray,
        local_maximum: np.ndarray,
        placements: dict[str, Placement],
    ) -> np.ndarray:
        if workspace is None:
            raise PlacementError("Random placement requires a configured workspace")

        rotation = _rotation_2d(workspace.robot_yaw)
        forward_minimum, forward_maximum = workspace.forward_range
        lateral_minimum, lateral_maximum = workspace.lateral_range
        forward_fraction = (
            workspace.random_forward_placement_fraction
            if workspace.random_forward_placement_fraction is not None
            else workspace.random_placement_fraction
        )
        lateral_fraction = (
            workspace.random_lateral_placement_fraction
            if workspace.random_lateral_placement_fraction is not None
            else workspace.random_placement_fraction
        )
        forward_inset_fraction = (1.0 - forward_fraction) / 2
        lateral_inset_fraction = (1.0 - lateral_fraction) / 2
        forward_range = (
            forward_minimum
            + (forward_maximum - forward_minimum) * forward_inset_fraction,
            forward_maximum
            - (forward_maximum - forward_minimum) * forward_inset_fraction,
        )
        lateral_range = (
            lateral_minimum
            + (lateral_maximum - lateral_minimum) * lateral_inset_fraction,
            lateral_maximum
            - (lateral_maximum - lateral_minimum) * lateral_inset_fraction,
        )
        for _ in range(MAX_RANDOM_OBJECT_ATTEMPTS):
            robot_local_xy = np.asarray(
                [
                    self.rng.uniform(*forward_range),
                    self.rng.uniform(*lateral_range),
                ]
            )
            world_xy = workspace.robot_position[:2] + rotation @ robot_local_xy
            contact_point = np.asarray([world_xy[0], world_xy[1], workspace.support_z])
            position = _position_from_contact_point(
                contact_point, local_minimum, local_maximum
            )

            if not _object_is_in_workspace(obj, position, quaternion, workspace):
                continue
            if _intersects_placed_object(obj, position, quaternion, placements):
                continue
            return position

        raise PlacementError(
            f"Could not randomly place object '{obj.name}' within the workspace"
        )


def _get_quaternion(object_config: SceneObjectConfig, robot_yaw: float) -> np.ndarray:
    """Return the object quaternion, turned with the robot from the reference yaw."""
    if object_config.absolute_quat is None:
        base = IDENTITY_QUATERNION.copy()
    else:
        base = np.asarray(object_config.absolute_quat, dtype=float)
    return _multiply_wxyz(
        yaw_rotation_quaternion_wxyz(robot_yaw - REFERENCE_ROBOT_YAW), base
    )


def _multiply_wxyz(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _sample_relation_choice(
    object_config: SceneObjectConfig, rng: np.random.Generator
) -> SceneObjectConfig:
    """Choose one configured anchor and relation for a placement attempt."""
    relative_to = object_config.relative_to
    relation = object_config.relation
    if object_config.relative_to_options:
        relative_to = object_config.relative_to_options[
            int(rng.integers(len(object_config.relative_to_options)))
        ]
    if object_config.relation_options:
        relation = object_config.relation_options[
            int(rng.integers(len(object_config.relation_options)))
        ]
    return replace(object_config, relative_to=relative_to, relation=relation)


def _world_extents(placement: Placement) -> np.ndarray:
    position, quaternion, obj = placement
    points = _rotated_local_points(obj, quaternion) + position
    return np.stack((points.min(axis=0), points.max(axis=0)))


def _get_rotated_bounds(
    obj: Any, quaternion: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rotated_points = _rotated_local_points(obj, quaternion)
    return rotated_points.min(axis=0), rotated_points.max(axis=0)


def _rotated_local_points(obj: Any, quaternion: np.ndarray) -> np.ndarray:
    return _rotated_points_for_bytes(obj, np.asarray(quaternion, dtype=float).tobytes())


@functools.lru_cache(maxsize=512)
def _rotated_points_for_bytes(obj: Any, quaternion_bytes: bytes) -> np.ndarray:
    """Bounding-box corners rotated by a quaternion, cached per object and rotation.

    The random placement loop tests hundreds of positions of one object with one
    rotation; rebuilding the corners from the model XML each time dominated the build.
    """
    quaternion = np.frombuffer(quaternion_bytes, dtype=float)
    points = np.asarray(obj.get_bbox_points(), dtype=float)
    rotation = quat2mat(convert_quat(quaternion, to="xyzw"))
    return points @ rotation.T


def _position_from_contact_point(
    contact_point: np.ndarray,
    local_minimum: np.ndarray,
    local_maximum: np.ndarray,
) -> np.ndarray:
    local_center = (local_minimum + local_maximum) / 2
    return np.asarray(
        [
            contact_point[0] - local_center[0],
            contact_point[1] - local_center[1],
            contact_point[2] - local_minimum[2],
        ]
    )


def _resolve_relative_position(
    object_config: SceneObjectConfig,
    local_minimum: np.ndarray,
    local_maximum: np.ndarray,
    placements: dict[str, Placement],
    rng: np.random.Generator,
    robot_yaw: float,
) -> np.ndarray:
    assert object_config.relative_to is not None
    assert object_config.relation is not None

    reference_position, reference_quaternion, reference_object = placements[
        object_config.relative_to
    ]
    reference_local_minimum, reference_local_maximum = _get_rotated_bounds(
        reference_object, reference_quaternion
    )
    reference_minimum = reference_position + reference_local_minimum
    reference_maximum = reference_position + reference_local_maximum
    reference_center = (reference_minimum + reference_maximum) / 2
    local_center = (local_minimum + local_maximum) / 2

    distance = object_config.distance
    if distance is None:
        assert object_config.distance_range is not None
        distance = rng.uniform(*object_config.distance_range)
    jitter = 0.0
    if object_config.orthogonal_jitter_range is not None:
        jitter = rng.uniform(*object_config.orthogonal_jitter_range)

    position = np.zeros(3)
    relation = object_config.relation

    if relation is not PlacementRelation.ON:
        direction = world_direction(
            PLACEMENT_RELATION_TO_TASK_RELATION[relation], robot_yaw
        )
        axis = 0 if direction[0] != 0 else 1
        orthogonal_axis = 1 - axis
        position[orthogonal_axis] = (
            reference_center[orthogonal_axis] - local_center[orthogonal_axis] + jitter
        )
        position[2] = reference_minimum[2] - local_minimum[2]
        if direction[axis] < 0:
            position[axis] = reference_minimum[axis] - distance - local_maximum[axis]
        else:
            position[axis] = reference_maximum[axis] + distance - local_minimum[axis]
    else:
        position[0] = reference_center[0] - local_center[0]
        position[1] = reference_center[1] - local_center[1]
        position[2] = reference_maximum[2] + distance - local_minimum[2]

    return position


def _object_is_in_workspace(
    obj: Any,
    position: np.ndarray,
    quaternion: np.ndarray,
    workspace: PlacementWorkspace,
) -> bool:
    return _get_workspace_violation(obj, position, quaternion, workspace) is None


def reach_radius_limit(
    workspace: PlacementWorkspace | WorkspaceConfig, will_be_lifted: bool
) -> float | None:
    """Return the radial reach limit for an object that is or is not lifted."""
    limit = workspace.max_robot_radius
    if limit is None or not will_be_lifted:
        return limit
    return min(limit, LIFT_REACH_RADIUS_M)


def get_reach_violation(
    robot_local_points: np.ndarray,
    workspace: PlacementWorkspace | WorkspaceConfig,
    will_be_lifted: bool = False,
) -> str | None:
    """Describe the first box or reach limit crossed by robot-frame (x, y) points.

    Shared by the placement sampler and the oracle so both judge reach identically.
    """
    forward_minimum, forward_maximum = workspace.forward_range
    lateral_minimum, lateral_maximum = workspace.lateral_range
    margin = workspace.margin
    effective_limits = (
        ("forward minimum", 0, forward_minimum + margin, np.min),
        ("forward maximum", 0, forward_maximum - margin, np.max),
        ("lateral minimum", 1, lateral_minimum + margin, np.min),
        ("lateral maximum", 1, lateral_maximum - margin, np.max),
    )
    for label, axis, limit, reducer in effective_limits:
        extent = float(reducer(robot_local_points[:, axis]))
        crosses_limit = extent < limit if "minimum" in label else extent > limit
        if crosses_limit:
            return f"{label} is {limit:.4f} m, bounding-box extent is {extent:.4f} m"
    radius_limit = reach_radius_limit(workspace, will_be_lifted)
    if radius_limit is not None:
        maximum_radius = float(np.max(np.linalg.norm(robot_local_points, axis=1)))
        if maximum_radius > radius_limit:
            return (
                f"robot radial reach is {radius_limit:.4f} m, "
                f"bounding-box radius is {maximum_radius:.4f} m"
            )
    return None


def _get_workspace_violation(
    obj: Any,
    position: np.ndarray,
    quaternion: np.ndarray,
    workspace: PlacementWorkspace,
) -> str | None:
    """Describe the first workspace boundary crossed by an object bounding box."""
    world_points = _rotated_local_points(obj, quaternion) + position
    robot_local_points = (
        world_points[:, :2] - workspace.robot_position[:2]
    ) @ _rotation_2d(workspace.robot_yaw)

    violation = get_reach_violation(robot_local_points, workspace)
    if violation is not None:
        return violation
    margin = workspace.margin

    bounds = (world_points[:, :2].min(axis=0), world_points[:, :2].max(axis=0))
    if workspace.support_rectangles and not _supported(
        bounds, workspace.support_rectangles, margin
    ):
        return "bounding box is not fully on the supporting surface"
    if any(_overlaps(bounds, blocked) for blocked in workspace.blocked_rectangles):
        return "bounding box overlaps a blocked footprint"

    fixture_u = workspace.fixture_px[:2] - workspace.fixture_p0[:2]
    fixture_v = workspace.fixture_py[:2] - workspace.fixture_p0[:2]
    fixture_u_length = np.linalg.norm(fixture_u)
    fixture_v_length = np.linalg.norm(fixture_v)
    relative_points = world_points[:, :2] - workspace.fixture_p0[:2]
    u_projection = relative_points @ fixture_u / fixture_u_length**2
    v_projection = relative_points @ fixture_v / fixture_v_length**2
    u_margin = margin / fixture_u_length
    v_margin = margin / fixture_v_length
    if not np.all((u_projection >= u_margin) & (u_projection <= 1 - u_margin)):
        return "bounding box crosses the supporting fixture's first horizontal axis"
    if not np.all((v_projection >= v_margin) & (v_projection <= 1 - v_margin)):
        return "bounding box crosses the supporting fixture's second horizontal axis"
    return None


def _supported(
    bounds: Rectangle, support_rectangles: tuple[Rectangle, ...], margin: float
) -> bool:
    """Whether the bounding box, shrunk by the margin, lies on the union of surfaces."""
    low, high = bounds[0] + margin, bounds[1] - margin
    axes = [np.linspace(low[i], high[i], SUPPORT_SAMPLES_PER_AXIS) for i in range(2)]
    points = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    covered = np.zeros(len(points), dtype=bool)
    for rectangle_low, rectangle_high in support_rectangles:
        covered |= np.all(
            (points >= rectangle_low) & (points <= rectangle_high), axis=1
        )
    return bool(covered.all())


def _overlaps(first: Rectangle, second: Rectangle) -> bool:
    return bool(np.all(first[0] < second[1]) and np.all(second[0] < first[1]))


def _intersects_placed_object(
    obj: Any,
    position: np.ndarray,
    quaternion: np.ndarray,
    placements: dict[str, Placement],
) -> bool:
    object_points = _rotated_local_points(obj, quaternion) + position
    for other_position, other_quaternion, other_object in placements.values():
        other_points = (
            _rotated_local_points(other_object, other_quaternion) + other_position
        )
        if _bounding_boxes_intersect(object_points, other_points):
            return True
    return False


def _random_objects_are_collision_free(
    scene_config: SceneConfig, placements: dict[str, Placement]
) -> bool:
    sampled_names = {
        object_config.name
        for object_config in scene_config.objects
        if (
            object_config.random_placement
            or len(object_config.relative_to_options) > 1
            or len(object_config.relation_options) > 1
            or object_config.distance_range is not None
            or object_config.orthogonal_jitter_range is not None
        )
    }
    placement_items = list(placements.items())
    for index, (object_name, placement) in enumerate(placement_items):
        for other_name, other_placement in placement_items[index + 1 :]:
            if object_name not in sampled_names and other_name not in sampled_names:
                continue
            position, quaternion, obj = placement
            other_position, other_quaternion, other_object = other_placement
            object_points = _rotated_local_points(obj, quaternion) + position
            other_points = (
                _rotated_local_points(other_object, other_quaternion) + other_position
            )
            if _bounding_boxes_intersect(object_points, other_points):
                return False
    return True


def _bounding_boxes_intersect(
    first_points: np.ndarray, second_points: np.ndarray
) -> bool:
    """Return whether two placement boxes overlap or lack horizontal clearance."""
    first_minimum = np.min(first_points, axis=0)
    first_maximum = np.max(first_points, axis=0)
    second_minimum = np.min(second_points, axis=0)
    second_maximum = np.max(second_points, axis=0)
    clearance = MIN_OBJECT_CLEARANCE_M / 2
    first_minimum[:2] -= clearance
    first_maximum[:2] += clearance
    second_minimum[:2] -= clearance
    second_maximum[:2] += clearance
    return bool(
        np.all(first_minimum < second_maximum)
        and np.all(second_minimum < first_maximum)
    )


def _rotation_2d(yaw: float) -> np.ndarray:
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    return np.asarray([[cosine, -sine], [sine, cosine]])
