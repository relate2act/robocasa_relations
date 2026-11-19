"""Ground-truth perception and pick-place oracle for configured scenes.

The module deliberately keeps perception, low-level motion, and command dispatch
separate. A learned detector can replace :class:`GroundTruthObjectDetector`, and
dataset collectors can subscribe to transitions without enabling video output.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

import mujoco
import numpy as np
from robocasa.utils.object_utils import check_obj_in_receptacle
from robosuite.utils import transform_utils as transform_utils
from robosuite.utils.camera_utils import get_camera_segmentation

from robocasa_relations import relations
from robocasa_relations.example_env import SceneGymEnv
from robocasa_relations.oracles.motion_planner import (
    AttachedCompound,
    MotionPlanRequest,
    MujocoOmplPlanner,
    PlannerConfig,
    PlanningDiagnostics,
    PoseGoal,
)
from robocasa_relations.relations import relation_holds, world_direction
from robocasa_relations.task_config import TaskRelation
from robocasa_relations.utils.scene_config_placement import (
    LIFT_REACH_MIN_HEIGHT_M,
    get_reach_violation,
)

if TYPE_CHECKING:
    from robocasa_relations.task_config import MoveCommand


LOGGER = logging.getLogger(__name__)
BASKET_RIM_INSET = 0.005
BASKET_RIM_VERTICAL_INSET = 0.045
BASKET_RELEASE_ABOVE_RIM_CLEARANCE = 0.04
RIM_FINGERTIP_CLEARANCE = 0.02
RECEPTACLE_PLACEMENT_INSET = 0.015
PLANNED_CENTER_GRASP_OFFSET = 0.015
KETCHUP_GRASP_EXTRA_LOWERING = 0.02
CLEARANCE_GRASP_MAX_OFFSET = 0.012
PREGRASP_OBJECT_CLEARANCE = 0.02
RELEASE_RETREAT_CLEARANCE = 0.01
TRANSPORT_OBJECT_CLEARANCE = 0.03
TRANSPORT_HORIZONTAL_CLEARANCE = 0.02
# The oracle's reach check guards against gross errors; simulated bounds can exceed the
# sampler's by a few millimetres, so it allows this much of the workspace margin.
REACH_CHECK_TOLERANCE_M = 0.02
MINIMUM_LIFT_CLEARANCE = 0.03
MAXIMUM_RELEASE_DISPLACEMENT = 0.01
MAXIMUM_OPEN_CAN_DISPLACEMENT = 0.005
PREGRASP_GOAL_TOLERANCE = 0.015
PREGRASP_JOINT_TOLERANCE = 0.02
RECALL_PARK_JOINT_TOLERANCE_RAD = 0.005
RECALL_PARK_BOUNDARY_STATE_INDEX = 450
TARGET_APPROACH_MARGIN = 0.02
SUPPORTED_RELATIONS = frozenset(
    {"in", "on", "left_of", "right_of", "in_front_of", "behind"}
)


def _post_grasp_center_drop_xy(
    desired_can_xy: np.ndarray,
    eef_xy: np.ndarray,
    carried_can_center_xy: np.ndarray,
) -> np.ndarray:
    """Place the carried can at the shared center target using its live grasp."""
    return desired_can_xy + eef_xy - carried_can_center_xy


@dataclass(frozen=True)
class Detection:
    """One object detection in an upright RGB image.

    Args:
        bbox_xyxy: Inclusive ``(x_min, y_min, x_max, y_max)`` pixel bounds.
        mask: Optional boolean segmentation mask.
    """

    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray | None = None


class ObjectDetector(Protocol):
    """Interface implemented by named-object detectors."""

    def detect(
        self, image: np.ndarray, camera_name: str, object_name: str
    ) -> Detection:
        """Detect a named object in one RGB image."""


@dataclass(frozen=True)
class ViewEstimate:
    """Detection and reconstructed point from one camera."""

    camera_name: str
    detection: Detection
    pixel_xy: tuple[int, int]
    camera_point: np.ndarray
    world_point: np.ndarray


@dataclass(frozen=True)
class ObjectEstimate:
    """Multi-view world position and its individual camera estimates."""

    object_name: str
    world_point: np.ndarray
    views: tuple[ViewEstimate, ...]


@dataclass(frozen=True)
class MotionConfig:
    """Motion and relation tolerances for the pick-place oracle."""

    approach_height: float = 0.05
    grasp_overlap: float = 0.01
    drop_clearance: float = 0.05
    placement_clearance: float = 0.02
    directional_clearance: float = relations.DEFAULT_DIRECTIONAL_CLEARANCE_M
    basket_transport_height: float = 0.03
    relation_tolerance: float = 0.025
    position_tolerance: float = 0.012
    grasp_tolerance: float = 0.020
    max_waypoint_steps: int = 120
    gripper_max_steps: int = 60
    gripper_convergence_tolerance: float = 1e-4
    gripper_convergence_steps: int = 2
    grasp_confirmation_steps: int = 3
    gripper_release_min_steps: int = 5
    grasp_loss_tolerance_steps: int = 30
    max_orientation_deviation: float = np.deg2rad(20.0)
    placement_settle_steps: int = 10
    center_placement_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    correct_center_drop_after_grasp: bool = False
    park_after_center_placement: bool = False


@dataclass
class MotionMetrics:
    """Low-dimensional measurements accumulated during one oracle rollout."""

    control_steps: int = 0
    end_effector_path_length: float = 0.0
    maximum_transport_height: float = float("-inf")
    release_clearances: list[float] = field(default_factory=list)
    collision_count: int = 0
    planning_time: float = 0.0
    replan_count: int = 0
    grasp_to_lift_steps: list[int] = field(default_factory=list)
    center_drop_corrections: list[dict[str, Any]] = field(default_factory=list)
    robot_parks: list[dict[str, Any]] = field(default_factory=list)
    maximum_orientation_deviation_degrees: float = 0.0
    cumulative_orientation_degrees: float = 0.0

    def to_dict(self, control_frequency: int) -> dict[str, Any]:
        """Return JSON-compatible episode measurements."""
        result = {
            "control_steps": self.control_steps,
            "episode_duration_seconds": self.control_steps / control_frequency,
            "end_effector_path_length": self.end_effector_path_length,
            "maximum_transport_height": (
                self.maximum_transport_height
                if np.isfinite(self.maximum_transport_height)
                else None
            ),
            "release_clearances": list(self.release_clearances),
            "collision_count": self.collision_count,
            "planning_time": self.planning_time,
            "replan_count": self.replan_count,
            "grasp_to_lift_steps": list(self.grasp_to_lift_steps),
            "maximum_orientation_deviation_degrees": (
                self.maximum_orientation_deviation_degrees
            ),
            "cumulative_orientation_degrees": self.cumulative_orientation_degrees,
        }
        if self.center_drop_corrections:
            result["center_drop_corrections"] = list(self.center_drop_corrections)
        if self.robot_parks:
            result["robot_parks"] = list(self.robot_parks)
        return result


class MotionPlanningError(RuntimeError):
    """Failure raised when planning or closed-loop trajectory execution fails."""

    def __init__(self, stage: str, message: str, diagnostics: Any = None) -> None:
        """Store the failed stage and optional structured diagnostics."""
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.diagnostics = diagnostics

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible failure context."""
        diagnostics = self.diagnostics
        if hasattr(diagnostics, "to_dict"):
            diagnostics = diagnostics.to_dict()
        return {"stage": self.stage, "message": str(self), "diagnostics": diagnostics}


@dataclass(frozen=True)
class OracleTransition:
    """One simulator transition emitted by the motion executor.

    ``observation`` and ``simulator_state`` describe the state immediately
    before applying ``action``. This aligns recorded actions with LeRobot frame
    semantics while ``next_observation`` is available for online consumers.
    """

    observation: Mapping[str, np.ndarray]
    action: np.ndarray
    simulator_state: np.ndarray
    next_observation: Mapping[str, np.ndarray]
    next_simulator_state: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]
    stage: str
    command_index: int | None
    command_text: str | None


@dataclass(frozen=True)
class CommandBoundary:
    """Metadata captured after a command has passed its postcondition."""

    command_index: int
    command_text: str
    simulator_state: np.ndarray


class FrameRecorder(Protocol):
    """Optional visualization sink used by :class:`MotionExecutor`."""

    def append(
        self, observation: Mapping[str, np.ndarray], stage: str, overlays: Any = None
    ) -> None:
        """Append one rendered observation."""


TransitionCallback = Callable[[OracleTransition], None]
GraspStrategy = Callable[[SceneGymEnv, str, ObjectEstimate], np.ndarray]


class GroundTruthObjectDetector:
    """Generate instance masks from MuJoCo's ground-truth geom renderer."""

    def __init__(self, env: SceneGymEnv):
        """Store the configured environment used for segmentation rendering."""
        self.env = env
        self._geom_ids: dict[str, np.ndarray] = {}

    def detect(
        self, image: np.ndarray, camera_name: str, object_name: str
    ) -> Detection:
        """Return the visible mask and bounding box for a configured object."""
        height, width = image.shape[:2]
        segmentation = get_camera_segmentation(self.env.sim, camera_name, height, width)
        mask = (segmentation[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(
            segmentation[..., 1], self._get_geom_ids(object_name)
        )
        rows, columns = np.nonzero(mask)
        if columns.size == 0:
            raise RuntimeError(
                f"Object '{object_name}' is not visible in camera '{camera_name}'"
            )
        return Detection(
            bbox_xyxy=(
                int(columns.min()),
                int(rows.min()),
                int(columns.max()),
                int(rows.max()),
            ),
            mask=mask,
        )

    def _get_geom_ids(self, object_name: str) -> np.ndarray:
        if object_name in self._geom_ids:
            return self._geom_ids[object_name]
        if object_name not in self.env.objects:
            raise ValueError(f"Unknown configured object: {object_name}")

        model = self.env.sim.model
        root_body_id = model.body_name2id(self.env.objects[object_name].root_body)
        body_ids: list[int] = []
        for body_id in range(model.nbody):
            ancestor_id = body_id
            while ancestor_id != 0:
                if ancestor_id == root_body_id:
                    body_ids.append(body_id)
                    break
                ancestor_id = int(model.body_parentid[ancestor_id])
        geom_ids = np.flatnonzero(np.isin(model.geom_bodyid, body_ids))
        self._geom_ids[object_name] = geom_ids
        return geom_ids


def get_detection_center(detection: Detection) -> tuple[int, int]:
    """Return an ``(x, y)`` center pixel guaranteed to lie on the mask."""
    if detection.mask is not None:
        rows, columns = np.nonzero(detection.mask)
        if columns.size == 0:
            raise ValueError("Detection mask must contain at least one pixel")
        center_x = float(columns.mean())
        center_y = float(rows.mean())
        closest_index = int(
            np.argmin((columns - center_x) ** 2 + (rows - center_y) ** 2)
        )
        return int(columns[closest_index]), int(rows[closest_index])

    x_min, y_min, x_max, y_max = detection.bbox_xyxy
    if x_min > x_max or y_min > y_max:
        raise ValueError("Detection bounding box has inverted bounds")
    return round((x_min + x_max) / 2), round((y_min + y_max) / 2)


def project_pixel_to_3d(
    pixel_xy: tuple[int, int],
    depth_map: np.ndarray,
    intrinsics: np.ndarray,
    camera_to_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project one RGB-D pixel into camera and world coordinates."""
    pixel_x, pixel_y = pixel_xy
    metric_depth = float(depth_map[pixel_y, pixel_x])
    if not np.isfinite(metric_depth) or metric_depth <= 0:
        raise ValueError(f"Depth at pixel {pixel_xy} must be finite and positive")

    image_ray = np.linalg.solve(
        intrinsics, np.asarray([pixel_x, pixel_y, 1.0], dtype=np.float64)
    )
    camera_point = image_ray * metric_depth
    homogeneous_point = np.concatenate((camera_point, [1.0]))
    world_point = (camera_to_world @ homogeneous_point)[:3]
    return camera_point, world_point


def world_error_to_delta_action(
    world_error: np.ndarray,
    base_rotation: np.ndarray,
    position_scale: np.ndarray,
) -> np.ndarray:
    """Convert a world-frame position error to a clipped OSC pose action."""
    base_error = base_rotation.T @ world_error
    action = np.zeros(6, dtype=np.float64)
    action[:3] = np.clip(base_error / position_scale, -1.0, 1.0)
    return action


def localize_object(
    detector: ObjectDetector,
    observation: Mapping[str, np.ndarray],
    calibration: Mapping[str, Mapping[str, np.ndarray]],
    camera_names: tuple[str, ...],
    object_name: str,
) -> ObjectEstimate:
    """Detect an object in each view and average reconstructed world points."""
    views: list[ViewEstimate] = []
    for camera_name in camera_names:
        image = observation[f"{camera_name}_image"]
        depth = observation[f"{camera_name}_depth"][..., 0]
        try:
            detection = detector.detect(image, camera_name, object_name)
        except RuntimeError as error:
            LOGGER.debug(
                "Could not localize %s in %s: %s",
                object_name,
                camera_name,
                error,
            )
            continue
        pixel_xy = get_detection_center(detection)
        camera_point, world_point = project_pixel_to_3d(
            pixel_xy,
            depth,
            calibration[camera_name]["intrinsics"],
            calibration[camera_name]["camera_to_world"],
        )
        views.append(
            ViewEstimate(
                camera_name,
                detection,
                pixel_xy,
                camera_point,
                world_point,
            )
        )
    if not views:
        raise RuntimeError(
            f"Object '{object_name}' is not visible in any detection camera"
        )
    fused_point = np.mean([view.world_point for view in views], axis=0)
    return ObjectEstimate(object_name, fused_point, tuple(views))


def get_object_contact_pairs(env: SceneGymEnv) -> tuple[tuple[str, str], ...]:
    """Read configured object-object pairs from current MuJoCo contacts."""
    geom_to_object: dict[int, str] = {}
    for object_name, obj in env.objects.items():
        for geom_name in obj.contact_geoms:
            geom_to_object[env.sim.model.geom_name2id(geom_name)] = object_name

    pairs: set[tuple[str, str]] = set()
    for contact in env.sim.data.contact[: env.sim.data.ncon]:
        first = geom_to_object.get(int(contact.geom1))
        second = geom_to_object.get(int(contact.geom2))
        if first is not None and second is not None and first != second:
            pairs.add(tuple(sorted((first, second))))
    return tuple(sorted(pairs))


def warn_about_initial_object_contacts(env: SceneGymEnv) -> None:
    """Warn about allowed initial object contacts that may be unintended."""
    contact_pairs = get_object_contact_pairs(env)
    if not contact_pairs:
        return
    formatted_pairs = ", ".join(f"{first}/{second}" for first, second in contact_pairs)
    LOGGER.warning(
        "Configured objects begin in contact: %s. Contacts are allowed; adjust "
        "relationships or absolute positions if they are unintended.",
        formatted_pairs,
    )


def _simulation_env(env: SceneGymEnv) -> Any:
    """Return the RoboCasa environment beneath the Gymnasium adapter."""
    return getattr(env, "env", env)


def get_simulator_state(env: SceneGymEnv) -> np.ndarray:
    """Return a detached flattened MuJoCo state."""
    state = env.sim.get_state()
    flattened = state.flatten() if hasattr(state, "flatten") else np.asarray(state)
    return np.asarray(flattened, dtype=np.float64).copy()


def get_reach_check_workspace(workspace: Any) -> Any:
    """Return the workspace with the reach check's tolerance on every limit."""
    return replace(
        workspace,
        margin=max(workspace.margin - REACH_CHECK_TOLERANCE_M, 0.0),
        max_robot_radius=workspace.max_robot_radius + REACH_CHECK_TOLERANCE_M,
    )


def get_object_bounds(env: SceneGymEnv, object_name: str) -> np.ndarray:
    """Return world-aligned min/max bounds as a ``(2, 3)`` array."""
    simulation_env = _simulation_env(env)
    if object_name not in simulation_env.objects:
        raise ValueError(f"Unknown configured object: {object_name}")
    body_id = simulation_env.obj_body_id[object_name]
    position = simulation_env.sim.data.body_xpos[body_id]
    quaternion = transform_utils.convert_quat(
        simulation_env.sim.data.body_xquat[body_id], to="xyzw"
    )
    points = np.asarray(
        simulation_env.objects[object_name].get_bbox_points(
            trans=position, rot=quaternion
        )
    )
    return np.stack((points.min(axis=0), points.max(axis=0)))


def is_object_grasped(env: SceneGymEnv, object_name: str) -> bool:
    """Return whether the gripper has stable contact for object transport."""
    simulation_env = _simulation_env(env)
    robot = simulation_env.robots[0]
    if "right" not in robot.gripper:
        raise AttributeError("Robot does not expose a right gripper")
    gripper = robot.gripper["right"]
    obj = simulation_env.objects[object_name]
    if _object_category(env, object_name) in {"basket", "bowl", "tupperware"}:
        # A thin rim often contacts only one pad after the basket settles; the
        # closed gripper still provides a stable hook for the low slide motion.
        return bool(simulation_env.check_contact(gripper, obj))
    return bool(simulation_env._check_grasp(gripper, obj))


def verify_relation(
    env: SceneGymEnv,
    source_object: str,
    relation: str,
    target_object: str,
    tolerance: float = 0.025,
) -> bool:
    """Evaluate a supported object relation against current simulator state."""
    relation = _relation_value(relation)
    simulation_env = _simulation_env(env)
    if relation == "in":
        return bool(
            check_obj_in_receptacle(simulation_env, source_object, target_object)
        )

    if relation == "on":
        return bool(
            check_obj_in_receptacle(simulation_env, source_object, target_object)
        )

    source = get_object_bounds(env, source_object)
    target = get_object_bounds(env, target_object)
    return relation_holds(
        TaskRelation(relation), source, target, env.robot_yaw_at_start, tolerance
    )


class GraspStrategyRegistry:
    """Resolve small category-specific grasp rules with a center fallback."""

    def __init__(self) -> None:
        """Register category-specific edge and center-height adjustments."""
        self._strategies: dict[str, GraspStrategy] = {
            "basket": _basket_edge_grasp,
            "bowl": _basket_edge_grasp,
            "tupperware": _basket_edge_grasp,
            "boxed_drink": _clearance_center_grasp,
            "ketchup": _ketchup_grasp,
            "can": _can_grasp,
            "canned_food": _can_grasp,
            "jam": _planned_center_grasp,
            "avocado": _planned_center_grasp,
            "lemon": _planned_center_grasp,
            "mango": _planned_center_grasp,
            "sponge": _planned_center_grasp,
            "bagel": _planned_center_grasp,
        }

    def register(self, category: str, strategy: GraspStrategy) -> None:
        """Register or replace the strategy for one object category."""
        self._strategies[category] = strategy

    def get_grasp_point(
        self,
        env: SceneGymEnv,
        object_name: str,
        estimate: ObjectEstimate,
    ) -> np.ndarray:
        """Return the grasp point selected for a configured object."""
        category = _object_category(env, object_name)
        strategy = self._strategies.get(category, _clearance_center_grasp)
        return strategy(env, object_name, estimate)


def _object_category(env: SceneGymEnv, object_name: str) -> str:
    for object_config in env.config.objects:
        if object_config.name == object_name:
            return object_config.object_type
    raise ValueError(f"Unknown configured object: {object_name}")


def _center_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    del estimate
    return get_object_bounds(env, object_name).mean(axis=0)


def _clearance_center_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    """Choose a centered grasp offset with clearance from every neighbor."""
    point = _center_grasp(env, object_name, estimate)
    simulation_env = _simulation_env(env)
    neighbor_bounds = [
        get_object_bounds(env, name)[:, :2]
        for name in simulation_env.objects
        if name != object_name
    ]
    if not neighbor_bounds:
        return point
    bounds = get_object_bounds(env, object_name)
    maximum_offset = min(
        CLEARANCE_GRASP_MAX_OFFSET,
        0.225 * float(np.min(bounds[1, :2] - bounds[0, :2])),
    )
    directions = np.asarray(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [-np.sqrt(0.5), -np.sqrt(0.5)],
            [-np.sqrt(0.5), np.sqrt(0.5)],
            [np.sqrt(0.5), -np.sqrt(0.5)],
            [np.sqrt(0.5), np.sqrt(0.5)],
        ]
    )
    candidates = point[:2] + maximum_offset * directions
    scores = [
        min(
            np.linalg.norm(
                np.maximum(
                    np.maximum(obstacle[0] - candidate, candidate - obstacle[1]),
                    0.0,
                )
            )
            for obstacle in neighbor_bounds
        )
        for candidate in candidates
    ]
    point[:2] = candidates[int(np.argmax(scores))]
    return point


def _planned_center_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    """Cancel the planned upper-half bias for thin or compact objects."""
    point = _center_grasp(env, object_name, estimate)
    point[2] -= PLANNED_CENTER_GRASP_OFFSET
    return point


def _ketchup_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    """Grip ketchup jars lower on the cylindrical body for a stable hold."""
    point = _planned_center_grasp(env, object_name, estimate)
    point[2] -= KETCHUP_GRASP_EXTRA_LOWERING
    return point


def _can_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    """Raise the tall pantry can enough to keep the gripper hand clear."""
    if object_name == "canned_food":
        point = _center_grasp(env, object_name, estimate)
        point[2] += 0.025
        return point
    return _planned_center_grasp(env, object_name, estimate)


def _basket_edge_grasp(
    env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
) -> np.ndarray:
    del estimate
    bounds = get_object_bounds(env, object_name)
    center = bounds.mean(axis=0)
    category = _object_category(env, object_name)
    if category == "basket":
        rim_inset = 0.03
        vertical_inset = 0.08
    elif category == "bowl":
        rim_inset = 0.015
        vertical_inset = 0.045
    else:
        rim_inset = BASKET_RIM_INSET
        vertical_inset = BASKET_RIM_VERTICAL_INSET
    eef_key = f"{env.robots[0].robot_model.naming_prefix}eef_quat"
    eef_rotation = transform_utils.quat2mat(env._last_observation[eef_key])
    closing_axis = eef_rotation[:2, 1]
    if abs(closing_axis[0]) >= abs(closing_axis[1]):
        edges = np.asarray(
            [
                [bounds[0, 0] + rim_inset, center[1]],
                [bounds[1, 0] - rim_inset, center[1]],
            ]
        )
    else:
        edges = np.asarray(
            [
                [center[0], bounds[0, 1] + rim_inset],
                [center[0], bounds[1, 1] - rim_inset],
            ]
        )
    controller = env.robots[0].composite_controller
    robot_position, _ = controller.get_controller_base_pose("right")
    simulation_env = _simulation_env(env)
    obstacle_bounds = [
        get_object_bounds(env, name)[:, :2]
        for name in simulation_env.objects
        if name != object_name
        and not check_obj_in_receptacle(simulation_env, name, object_name)
    ]
    robot_distances = np.linalg.norm(edges - robot_position[:2], axis=1)
    if category in {"basket", "bowl"} or not obstacle_bounds:
        edge_index = int(np.argmin(robot_distances))
    else:
        obstacle_clearances = np.asarray(
            [
                min(
                    np.linalg.norm(
                        np.maximum(
                            np.maximum(obstacle[0] - edge, edge - obstacle[1]),
                            0.0,
                        )
                    )
                    for obstacle in obstacle_bounds
                )
                for edge in edges
            ]
        )
        edge_index = int(np.argmax(obstacle_clearances))
    selected_edge = edges[edge_index]
    grasp_point = np.asarray(
        [
            selected_edge[0],
            selected_edge[1],
            bounds[1, 2] - vertical_inset,
        ]
    )
    LOGGER.info(
        "%s rim grasp point=%s bounds=%s",
        object_name,
        grasp_point.tolist(),
        bounds.tolist(),
    )
    return grasp_point


class MotionExecutor:
    """Execute world-frame waypoints with PandaOmron's delta OSC controller."""

    def __init__(
        self,
        env: SceneGymEnv,
        recorder: FrameRecorder | None = None,
        config: MotionConfig | None = None,
        transition_callback: TransitionCallback | None = None,
    ) -> None:
        """Validate and retain the controller and optional recording hooks."""
        if len(env.robots) != 1:
            raise ValueError("The pick-place oracle expects exactly one robot")
        self.env = env
        self.robot = env.robots[0]
        self.recorder = recorder
        self.config = config or MotionConfig()
        self.transition_callback = transition_callback
        self.arm_name = "right"
        self.gripper_name = "right_gripper"
        self.eef_position_key = f"{self.robot.robot_model.naming_prefix}eef_pos"
        self.eef_quaternion_key = f"{self.robot.robot_model.naming_prefix}eef_quat"
        self.gripper_position_key = (
            f"{self.robot.robot_model.naming_prefix}gripper_qpos"
        )
        self.metrics = MotionMetrics()

        controller = self.robot.composite_controller.get_controller(self.arm_name)
        if controller.input_type != "delta" or controller.input_ref_frame != "base":
            raise ValueError("The oracle requires a base-frame delta arm controller")
        if controller.control_dim != 6:
            raise ValueError("The oracle requires a six-dimensional pose controller")
        self.position_scale = np.maximum(
            np.abs(controller.output_min[:3]), np.abs(controller.output_max[:3])
        )

    def move_to_position(
        self,
        observation: Mapping[str, np.ndarray],
        target_world: np.ndarray,
        gripper_closed: bool,
        stage: str,
        tolerance: float | None = None,
        command_index: int | None = None,
        command_text: str | None = None,
        allow_early_release: bool = False,
    ) -> Mapping[str, np.ndarray]:
        """Servo the end effector to a world point or raise on timeout."""
        target_world = np.asarray(target_world, dtype=np.float64)
        target_tolerance = tolerance or self.config.position_tolerance
        for step_index in range(self.config.max_waypoint_steps):
            world_error = target_world - observation[self.eef_position_key]
            if np.linalg.norm(world_error) <= target_tolerance:
                LOGGER.info("%s reached in %d steps", stage, step_index)
                return observation
            action = self._create_action(world_error, gripper_closed)
            observation = self._step(
                observation, action, stage, command_index, command_text
            )
        final_error = np.linalg.norm(target_world - observation[self.eef_position_key])
        raise RuntimeError(
            f"Waypoint '{stage}' timed out with {final_error:.3f} m error"
        )

    def hold_gripper(
        self,
        observation: Mapping[str, np.ndarray],
        closed: bool,
        stage: str,
        object_name: str | None = None,
        command_index: int | None = None,
        command_text: str | None = None,
    ) -> Mapping[str, np.ndarray]:
        """Actuate until grasp contact or observable finger convergence."""
        previous = np.asarray(observation[self.gripper_position_key]).copy()
        converged_steps = 0
        grasped_steps = 0
        for step_index in range(self.config.gripper_max_steps):
            action = self._create_action(np.zeros(3), closed)
            observation = self._step(
                observation, action, stage, command_index, command_text
            )
            if (
                closed
                and object_name is not None
                and is_object_grasped(self.env, object_name)
            ):
                grasped_steps += 1
                if grasped_steps >= self.config.grasp_confirmation_steps:
                    return observation
            else:
                grasped_steps = 0
            if (
                not closed
                and object_name is not None
                and not is_object_grasped(self.env, object_name)
                and step_index + 1 >= self.config.gripper_release_min_steps
            ):
                return observation
            current = np.asarray(observation[self.gripper_position_key])
            if (
                np.max(np.abs(current - previous))
                <= self.config.gripper_convergence_tolerance
            ):
                converged_steps += 1
            else:
                converged_steps = 0
            previous = current.copy()
            if converged_steps >= self.config.gripper_convergence_steps:
                if closed:
                    if grasped_steps == 0:
                        raise RuntimeError(
                            f"Gripper converged without grasping '{object_name}'"
                        )
                if step_index + 1 >= self.config.gripper_release_min_steps and (
                    object_name is None or not is_object_grasped(self.env, object_name)
                ):
                    return observation
        raise RuntimeError(f"Gripper timed out while executing '{stage}'")

    def settle(
        self,
        observation: Mapping[str, np.ndarray],
        stage: str,
        command_index: int | None = None,
        command_text: str | None = None,
    ) -> Mapping[str, np.ndarray]:
        """Hold the open gripper briefly while the released object settles."""
        for _ in range(self.config.placement_settle_steps):
            action = self._create_action(np.zeros(3), False)
            observation = self._step(
                observation, action, stage, command_index, command_text
            )
        return observation

    def _step(
        self,
        observation: Mapping[str, np.ndarray],
        action: np.ndarray,
        stage: str,
        command_index: int | None,
        command_text: str | None,
    ) -> Mapping[str, np.ndarray]:
        pre_state = get_simulator_state(self.env)
        next_observation, reward, terminated, truncated, info = self.env.step(action)
        previous_position = np.asarray(observation[self.eef_position_key])
        next_position = np.asarray(next_observation[self.eef_position_key])
        self.metrics.control_steps += 1
        self.metrics.end_effector_path_length += float(
            np.linalg.norm(next_position - previous_position)
        )
        if "transport" in stage or "lift" in stage:
            self.metrics.maximum_transport_height = max(
                self.metrics.maximum_transport_height, float(next_position[2])
            )
        if (
            hasattr(self, "observed_reference_orientation")
            and self.eef_quaternion_key in observation
            and self.eef_quaternion_key in next_observation
        ):
            reference_distance = _quaternion_distance(
                self.observed_reference_orientation,
                np.asarray(next_observation[self.eef_quaternion_key]),
            )
            step_distance = _quaternion_distance(
                np.asarray(observation[self.eef_quaternion_key]),
                np.asarray(next_observation[self.eef_quaternion_key]),
            )
            self.metrics.maximum_orientation_deviation_degrees = max(
                self.metrics.maximum_orientation_deviation_degrees,
                float(np.rad2deg(reference_distance)),
            )
            self.metrics.cumulative_orientation_degrees += float(
                np.rad2deg(step_distance)
            )
            if reference_distance > self.config.max_orientation_deviation:
                raise MotionPlanningError(
                    stage,
                    "end-effector orientation deviated "
                    f"{np.rad2deg(reference_distance):.1f} degrees from the "
                    "episode grasp orientation",
                )
        next_state = get_simulator_state(self.env)
        if self.transition_callback is not None:
            self.transition_callback(
                OracleTransition(
                    observation=observation,
                    action=action.copy(),
                    simulator_state=pre_state,
                    next_observation=next_observation,
                    next_simulator_state=next_state,
                    reward=float(reward),
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    stage=stage,
                    command_index=command_index,
                    command_text=command_text,
                )
            )
        if self.recorder is not None:
            self.recorder.append(next_observation, stage)
        if terminated or truncated:
            raise RuntimeError(f"Episode ended while executing '{stage}'")
        return next_observation

    def _create_action(
        self, world_error: np.ndarray, gripper_closed: bool
    ) -> np.ndarray:
        _, base_rotation = self.robot.composite_controller.get_controller_base_pose(
            self.arm_name
        )
        arm_action = world_error_to_delta_action(
            world_error, base_rotation, self.position_scale
        )
        return self.robot.create_action_vector(
            {
                self.arm_name: arm_action,
                self.gripper_name: np.asarray([1.0 if gripper_closed else -1.0]),
                "base_mode": -1,
            }
        )


class PlannedMotionExecutor(MotionExecutor):
    """Plan and track collision-aware Panda joint-space trajectories."""

    def __init__(
        self,
        env: SceneGymEnv,
        recorder: FrameRecorder | None = None,
        config: MotionConfig | None = None,
        planner_config: PlannerConfig | None = None,
        transition_callback: TransitionCallback | None = None,
        seed: int = 1,
    ) -> None:
        """Validate the joint controller and create a MuJoCo/OMPL planner."""
        if len(env.robots) != 1:
            raise ValueError("The pick-place oracle expects exactly one robot")
        self.env = env
        self.robot = env.robots[0]
        self.recorder = recorder
        self.config = config or MotionConfig()
        self.transition_callback = transition_callback
        self.arm_name = "right"
        self.gripper_name = "right_gripper"
        prefix = self.robot.robot_model.naming_prefix
        self.eef_position_key = f"{prefix}eef_pos"
        self.eef_quaternion_key = f"{prefix}eef_quat"
        self.gripper_position_key = f"{prefix}gripper_qpos"
        self.joint_position_key = f"{prefix}joint_pos"
        self.reset_joint_position = np.asarray(
            env._last_observation[self.joint_position_key], dtype=np.float64
        ).copy()
        self.reset_eef_position = np.asarray(
            env._last_observation[self.eef_position_key], dtype=np.float64
        ).copy()
        self.metrics = MotionMetrics()
        self.planner_config = planner_config or PlannerConfig()
        self.planner = MujocoOmplPlanner(env, self.planner_config)
        self.reference_orientation = self.planner.world.current_pose().quaternion.copy()
        self.observed_reference_orientation = np.asarray(
            env._last_observation[self.eef_quaternion_key]
        ).copy()
        self._seed = max(1, int(seed))
        self._plan_index = 0

        controller = self.robot.composite_controller.get_controller(self.arm_name)
        if controller.name != "JOINT_POSITION" or controller.input_type != "delta":
            raise ValueError(
                "Planned motion requires the delta Panda joint-position controller"
            )
        self.joint_action_scale = np.maximum(
            np.abs(controller.output_min), np.abs(controller.output_max)
        )

    def hold_open_gripper(
        self,
        observation: Mapping[str, np.ndarray],
        steps: int,
        *,
        command_index: int,
        command_text: str,
    ) -> Mapping[str, np.ndarray]:
        """Record zero-delta joint actions while holding a completed placement."""
        if steps < 0:
            raise ValueError("Hold steps must be non-negative")
        for _ in range(steps):
            joints = np.asarray(observation[self.joint_position_key])
            action = self._create_joint_action(joints, joints, False)
            observation = self._step(
                observation,
                action,
                "pre-instruction hold",
                command_index,
                command_text,
            )
        return observation

    def move_to_pose(
        self,
        observation: Mapping[str, np.ndarray],
        goal: PoseGoal,
        gripper_closed: bool,
        stage: str,
        *,
        cartesian: bool = False,
        global_fallback: bool = False,
        attachment: AttachedCompound | None = None,
        allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset(),
        allowed_gripper_object: str | None = None,
        loaded: bool = False,
        command_index: int | None = None,
        command_text: str | None = None,
        allow_early_release: bool = False,
        goal_tolerance: float | None = None,
        source_reference_xy: np.ndarray | None = None,
        joint_tracking_tolerance: float | None = None,
    ) -> Mapping[str, np.ndarray]:
        """Plan and execute one pose goal, replanning persistent tracking errors."""
        last_diagnostics: PlanningDiagnostics | None = None
        use_cartesian = cartesian
        for attempt in range(self.planner_config.max_replans + 1):
            request = MotionPlanRequest(
                start_configuration=np.asarray(observation[self.joint_position_key]),
                goal=goal,
                seed=self._seed + self._plan_index,
                attachment=attachment,
                allowed_contact_pairs=allowed_contact_pairs,
                allowed_gripper_object=allowed_gripper_object,
                velocity_scale=(
                    self.planner_config.loaded_joint_velocity_scale
                    if loaded
                    else self.planner_config.joint_velocity_scale
                ),
                reference_orientation=self.reference_orientation,
                max_orientation_deviation=(
                    self.config.max_orientation_deviation * 0.75
                ),
                # Cartesian planning already samples the requested straight-line
                # segment. Reapplying coarse global-path bounds to joint-space
                # interpolation between adjacent samples can reject a valid edge
                # even when there is no collision.
                max_eef_height=(
                    None
                    if use_cartesian
                    else max(
                        float(observation[self.eef_position_key][2]),
                        float(goal.position[2]),
                    )
                    + self.planner_config.global_height_margin
                ),
                corridor_start=(
                    None
                    if use_cartesian
                    else np.asarray(observation[self.eef_position_key]).copy()
                ),
                corridor_radius=(
                    None
                    if use_cartesian
                    else self.planner_config.global_corridor_radius
                ),
            )
            self._plan_index += 1
            result = (
                self.planner.plan_cartesian(request)
                if use_cartesian
                else self.planner.plan(request)
            )
            self.metrics.planning_time += result.diagnostics.planning_time
            if use_cartesian and global_fallback and result.trajectory is None:
                start_position = np.asarray(observation[self.eef_position_key])
                fallback_request = replace(
                    request,
                    max_eef_height=(
                        max(float(start_position[2]), float(goal.position[2]))
                        + self.planner_config.global_height_margin
                    ),
                    corridor_start=start_position.copy(),
                    corridor_radius=self.planner_config.global_corridor_radius,
                )
                result = self.planner.plan(fallback_request)
                self.metrics.planning_time += result.diagnostics.planning_time
            last_diagnostics = result.diagnostics
            if result.trajectory is None:
                if attempt < self.planner_config.max_replans:
                    self.metrics.replan_count += 1
                    continue
                raise MotionPlanningError(
                    stage, result.diagnostics.message, result.diagnostics
                )
            try:
                observation = self._track_trajectory(
                    observation,
                    result.trajectory.positions,
                    goal,
                    gripper_closed,
                    stage,
                    attachment,
                    allowed_contact_pairs,
                    allowed_gripper_object,
                    command_index,
                    command_text,
                    allow_early_release,
                    source_reference_xy=source_reference_xy,
                    joint_tracking_tolerance=joint_tracking_tolerance,
                )
                if goal_tolerance is None:
                    return observation
                position_error = float(
                    np.linalg.norm(
                        np.asarray(observation[self.eef_position_key]) - goal.position
                    )
                )
                if position_error <= goal_tolerance:
                    return observation
                if attempt >= self.planner_config.max_replans:
                    raise MotionPlanningError(
                        stage,
                        "end effector stopped "
                        f"{position_error:.3f} m from the pose goal",
                        last_diagnostics,
                    )
                self.metrics.replan_count += 1
                if global_fallback:
                    use_cartesian = False
            except _TrackingError as error:
                if attempt >= self.planner_config.max_replans:
                    raise MotionPlanningError(
                        stage,
                        "trajectory tracking exceeded the configured tolerance: "
                        f"{error}",
                        last_diagnostics,
                    )
                self.metrics.replan_count += 1
        raise AssertionError("unreachable")

    def park_at_reset_configuration(
        self,
        observation: Mapping[str, np.ndarray],
        *,
        command_index: int,
        command_text: str,
    ) -> Mapping[str, np.ndarray]:
        """Physically return an open gripper to its source-blind reset joints."""
        stage = "source-blind joint park"
        target = self.reset_joint_position
        goal = PoseGoal(self.reset_eef_position, self.reference_orientation)
        start = np.asarray(observation[self.joint_position_key], dtype=np.float64)
        request = MotionPlanRequest(
            start_configuration=start,
            goal=goal,
            seed=self._seed + self._plan_index,
            velocity_scale=self.planner_config.joint_velocity_scale,
            reference_orientation=self.reference_orientation,
            max_orientation_deviation=self.config.max_orientation_deviation * 0.75,
            max_eef_height=max(
                float(observation[self.eef_position_key][2]), float(goal.position[2])
            )
            + self.planner_config.global_height_margin,
            corridor_start=np.asarray(observation[self.eef_position_key]).copy(),
            corridor_radius=self.planner_config.global_corridor_radius,
        )
        self._plan_index += 1
        initial_collision_count = self.metrics.collision_count
        record: dict[str, Any] = {
            "target_joint_rad": target.tolist(),
            "start_joint_rad": start.tolist(),
            "start_state_index": self.metrics.control_steps,
            "status": "started",
        }
        self.metrics.robot_parks.append(record)
        result = self.planner.plan_to_configuration(request, target)
        self.metrics.planning_time += result.diagnostics.planning_time
        if result.trajectory is None:
            record["status"] = "planning_failed"
            raise MotionPlanningError(
                stage, result.diagnostics.message, result.diagnostics
            )
        planned_positions = np.asarray(result.trajectory.positions)
        record["planned_control_steps"] = len(planned_positions) - 1
        record["planned_joint_path_length_rad"] = float(
            np.linalg.norm(np.diff(planned_positions, axis=0), axis=1).sum()
        )
        remaining = RECALL_PARK_BOUNDARY_STATE_INDEX - self.metrics.control_steps
        if len(result.trajectory.positions) - 1 > remaining:
            record["status"] = "insufficient_action_budget"
            raise MotionPlanningError(stage, "Joint route exceeds state-450 boundary")
        try:
            observation = self._track_trajectory(
                observation,
                result.trajectory.positions,
                goal,
                False,
                stage,
                None,
                frozenset(),
                None,
                command_index,
                command_text,
                action_deadline=RECALL_PARK_BOUNDARY_STATE_INDEX,
            )
        except _TrackingError as error:
            record["status"] = "tracking_failed"
            raise MotionPlanningError(stage, str(error)) from error
        except MotionPlanningError:
            record["status"] = "tracking_failed"
            raise
        for _ in range(self.config.max_waypoint_steps):
            current = np.asarray(observation[self.joint_position_key])
            error = float(np.max(np.abs(target - current)))
            if error <= RECALL_PARK_JOINT_TOLERANCE_RAD:
                contacts = self.planner.world.live_disallowed_contacts(None)
                if contacts:
                    self.metrics.collision_count += len(contacts)
                    record["status"] = "collision"
                    raise MotionPlanningError(stage, f"unexpected contact: {contacts}")
                record.update(
                    {
                        "status": "passed",
                        "end_state_index": self.metrics.control_steps,
                        "executed_control_steps": self.metrics.control_steps
                        - record["start_state_index"],
                        "achieved_joint_rad": current.tolist(),
                        "maximum_target_joint_error_rad": error,
                        "collision_count": self.metrics.collision_count
                        - initial_collision_count,
                    }
                )
                return observation
            if self.metrics.control_steps >= RECALL_PARK_BOUNDARY_STATE_INDEX:
                break
            action = self._create_joint_action(target, current, False)
            observation = self._step(
                observation, action, stage, command_index, command_text
            )
            contacts = self.planner.world.live_disallowed_contacts(None)
            if contacts:
                self.metrics.collision_count += len(contacts)
                record["status"] = "collision"
                raise MotionPlanningError(stage, f"unexpected contact: {contacts}")
        record["status"] = "tracking_failed"
        raise MotionPlanningError(
            stage,
            "Reset joint target did not converge before state 450",
        )

    def _create_action(
        self, world_error: np.ndarray, gripper_closed: bool
    ) -> np.ndarray:
        """Hold arm joints while actuating the gripper."""
        del world_error
        return self.robot.create_action_vector(
            {
                self.arm_name: np.zeros(7, dtype=np.float64),
                self.gripper_name: np.asarray([1.0 if gripper_closed else -1.0]),
                "base_mode": -1,
            }
        )

    def _track_trajectory(
        self,
        observation: Mapping[str, np.ndarray],
        positions: np.ndarray,
        goal: PoseGoal,
        gripper_closed: bool,
        stage: str,
        attachment: AttachedCompound | None,
        allowed_contact_pairs: frozenset[tuple[int, int]],
        allowed_gripper_object: str | None,
        command_index: int | None,
        command_text: str | None,
        allow_early_release: bool = False,
        action_deadline: int | None = None,
        source_reference_xy: np.ndarray | None = None,
        joint_tracking_tolerance: float | None = None,
    ) -> Mapping[str, np.ndarray]:
        effective_joint_tolerance = self.planner_config.joint_tracking_tolerance
        if attachment is not None:
            effective_joint_tolerance = getattr(
                self.planner_config,
                "loaded_joint_tracking_tolerance",
                effective_joint_tolerance,
            )
        if joint_tracking_tolerance is not None:
            effective_joint_tolerance = joint_tracking_tolerance
        lost_grasp_steps = 0
        for target_index, target in enumerate(positions[1:], start=1):
            for _ in range(20):
                current = np.asarray(observation[self.joint_position_key])
                maximum_error = float(np.max(np.abs(target - current)))
                if maximum_error <= effective_joint_tolerance:
                    break
                action = self._create_joint_action(target, current, gripper_closed)
                if (
                    action_deadline is not None
                    and self.metrics.control_steps >= action_deadline
                ):
                    raise MotionPlanningError(
                        stage, "Joint route exceeded action boundary"
                    )
                observation = self._step(
                    observation, action, stage, command_index, command_text
                )
                if source_reference_xy is not None:
                    source_name = allowed_gripper_object
                    assert source_name is not None
                    source_center_xy = get_object_bounds(self.env, source_name).mean(
                        axis=0
                    )[:2]
                    displacement = float(
                        np.linalg.norm(source_center_xy - source_reference_xy)
                    )
                    if displacement > MAXIMUM_OPEN_CAN_DISPLACEMENT:
                        raise MotionPlanningError(
                            stage,
                            f"open gripper displaced '{source_name}' by "
                            f"{displacement * 1000:.1f} mm before grasp",
                        )
                orientation_deviation = _quaternion_distance(
                    self.observed_reference_orientation,
                    np.asarray(observation[self.eef_quaternion_key]),
                )
                if orientation_deviation > self.config.max_orientation_deviation:
                    raise MotionPlanningError(
                        stage,
                        "end-effector orientation deviated "
                        f"{np.rad2deg(orientation_deviation):.1f} degrees from the "
                        "episode grasp orientation",
                    )
                contacts = self.planner.world.live_disallowed_contacts(
                    attachment,
                    allowed_gripper_object,
                    allowed_contact_pairs,
                )
                if contacts:
                    self.metrics.collision_count += len(contacts)
                    raise MotionPlanningError(
                        stage,
                        f"unexpected collision during trajectory execution: {contacts}",
                        {"offending_contacts": contacts},
                    )
                if attachment is not None and not allow_early_release:
                    object_name = attachment.object_names[0]
                    if is_object_grasped(self.env, object_name):
                        lost_grasp_steps = 0
                    else:
                        lost_grasp_steps += 1
                        if lost_grasp_steps >= self.config.grasp_loss_tolerance_steps:
                            raise MotionPlanningError(
                                stage,
                                f"object '{object_name}' slipped from the gripper",
                            )
                at_grasp_goal = (
                    allowed_gripper_object is not None
                    and target_index == len(positions) - 1
                    and np.linalg.norm(
                        np.asarray(observation[self.eef_position_key]) - goal.position
                    )
                    <= self.config.grasp_tolerance
                )
                if at_grasp_goal:
                    return observation
            else:
                largest_error_index = int(np.argmax(np.abs(target - current)))
                raise _TrackingError(
                    f"joint {largest_error_index} error remained {maximum_error:.4f} "
                    f"rad (target={target[largest_error_index]:.4f}, "
                    f"actual={current[largest_error_index]:.4f})"
                )
        return observation

    def _create_joint_action(
        self,
        target: np.ndarray,
        current: np.ndarray,
        gripper_closed: bool,
    ) -> np.ndarray:
        return self.robot.create_action_vector(
            {
                self.arm_name: np.clip(
                    (np.asarray(target, dtype=np.float64) - current)
                    / self.joint_action_scale,
                    -1.0,
                    1.0,
                ),
                self.gripper_name: np.asarray([1.0 if gripper_closed else -1.0]),
                "base_mode": -1,
            }
        )


class _TrackingError(RuntimeError):
    """Internal signal requesting trajectory replanning."""


class TaskOracle:
    """Execute task move commands with live relocalization and verification."""

    def __init__(
        self,
        env: SceneGymEnv,
        detection_cameras: tuple[str, ...],
        *,
        detector: ObjectDetector | None = None,
        motion_config: MotionConfig | None = None,
        recorder: FrameRecorder | None = None,
        transition_callback: TransitionCallback | None = None,
        grasp_registry: GraspStrategyRegistry | None = None,
        motion_executor: MotionExecutor | None = None,
    ) -> None:
        """Create an oracle for one reset configured-scene environment."""
        if not detection_cameras:
            raise ValueError("At least one detection camera is required")
        camera_group = env.config.cameras
        if camera_group is None or not camera_group.depth:
            raise ValueError("The scene must define cameras with depth enabled")
        unknown = sorted(set(detection_cameras) - set(camera_group.names))
        if unknown:
            raise ValueError("Unknown detection camera(s): " + ", ".join(unknown))
        self.env = env
        self.detection_cameras = detection_cameras
        self.detector = detector or GroundTruthObjectDetector(env)
        self.config = motion_config or MotionConfig()
        self.motion = motion_executor or MotionExecutor(
            env, recorder, self.config, transition_callback=transition_callback
        )
        self.grasp_registry = grasp_registry or GraspStrategyRegistry()
        self.calibration = env.get_camera_calibration()

    def execute_command(
        self,
        observation: Mapping[str, np.ndarray],
        command: MoveCommand,
        command_index: int,
    ) -> tuple[Mapping[str, np.ndarray], CommandBoundary]:
        """Execute one move command and return its verified state boundary."""
        action = getattr(command, "action", "move")
        action_value = getattr(action, "value", action)
        if action_value != "move":
            raise ValueError(f"Unsupported oracle action: {action_value}")
        source_object = command.object
        target_object = command.target
        relation = _relation_value(command.relation)
        if relation not in SUPPORTED_RELATIONS:
            raise ValueError(f"Unsupported move relation: {relation}")
        command_text = str(command)

        source = localize_object(
            self.detector,
            observation,
            self.calibration,
            self.detection_cameras,
            source_object,
        )
        target = localize_object(
            self.detector,
            observation,
            self.calibration,
            self.detection_cameras,
            target_object,
        )
        grasp_position = self.grasp_registry.get_grasp_point(
            self.env, source_object, source
        )
        grasp_position[2] -= self.config.grasp_overlap
        drop_position = self._get_drop_position(
            source_object, grasp_position, target_object, target, relation
        )
        context = {"command_index": command_index, "command_text": command_text}
        if isinstance(self.motion, PlannedMotionExecutor):
            # Numerical IK reaches its terminal pose more precisely than the
            # scripted OSC servo. Grasp the upper half instead of reproducing
            # the scripted executor's deliberate vertical overlap.
            grasp_position[2] += self.config.grasp_overlap + 0.015
            return self._execute_planned_command(
                observation,
                source_object,
                target_object,
                relation,
                grasp_position,
                target,
                command_index,
                command_text,
            )
        if _object_category(self.env, source_object) == "basket":
            source_safe_height = grasp_position[2] + self.config.basket_transport_height
            target_safe_height = max(
                source_safe_height,
                drop_position[2] + self.config.placement_clearance,
            )
        else:
            source_safe_height = grasp_position[2] + self.config.approach_height
            target_safe_height = max(
                source_safe_height,
                drop_position[2] + self.config.approach_height,
            )
        above_source = grasp_position.copy()
        above_source[2] = source_safe_height
        above_target = drop_position.copy()
        above_target[2] = target_safe_height

        observation = self.motion.move_to_position(
            observation, above_source, False, "move above source", **context
        )
        observation = self.motion.move_to_position(
            observation,
            grasp_position,
            False,
            "descend to grasp",
            tolerance=self.config.grasp_tolerance,
            **context,
        )
        observation = self.motion.hold_gripper(
            observation, True, "close gripper", object_name=source_object, **context
        )
        observation = self.motion.move_to_position(
            observation, above_source, True, "lift vertically", **context
        )
        if not is_object_grasped(self.env, source_object):
            raise RuntimeError(f"Failed to grasp '{source_object}'")
        observation = self.motion.move_to_position(
            observation, above_target, True, "translate above target", **context
        )
        observation = self.motion.move_to_position(
            observation, drop_position, True, "descend to drop height", **context
        )
        observation = self.motion.hold_gripper(
            observation, False, "open gripper", object_name=source_object, **context
        )
        observation = self.motion.move_to_position(
            observation, above_target, False, "retreat vertically", **context
        )
        if not verify_relation(
            self.env,
            source_object,
            relation,
            target_object,
            tolerance=self.config.relation_tolerance,
        ):
            source_bounds = get_object_bounds(self.env, source_object)
            target_bounds = get_object_bounds(self.env, target_object)
            LOGGER.error(
                "Postcondition geometry for %s %s %s: source_bounds=%s "
                "target_bounds=%s",
                source_object,
                relation,
                target_object,
                source_bounds.tolist(),
                target_bounds.tolist(),
            )
            raise RuntimeError(
                f"Postcondition failed: {source_object} {relation} {target_object}"
            )
        boundary = CommandBoundary(
            command_index=command_index,
            command_text=command_text,
            simulator_state=get_simulator_state(self.env),
        )
        return observation, boundary

    def _execute_planned_command(
        self,
        observation: Mapping[str, np.ndarray],
        source_object: str,
        target_object: str,
        relation: str,
        grasp_position: np.ndarray,
        target: ObjectEstimate,
        command_index: int,
        command_text: str,
    ) -> tuple[Mapping[str, np.ndarray], CommandBoundary]:
        """Execute the eight collision-aware phases for one move command."""
        motion = self.motion
        assert isinstance(motion, PlannedMotionExecutor)
        orientation = motion.reference_orientation.copy()
        planned_drop, release_clearance = self._get_planned_drop_position(
            source_object,
            grasp_position,
            target_object,
            target,
            relation,
        )
        source_bounds = get_object_bounds(self.env, source_object)
        target_bounds = get_object_bounds(self.env, target_object)
        source_reference_xy = (
            source_bounds.mean(axis=0)[:2].copy()
            if _object_category(self.env, source_object) == "can"
            else None
        )
        grasp_height = grasp_position[2] - source_bounds[0, 2]
        pregrasp = _get_pregrasp_position(
            grasp_position,
            source_bounds,
            motion.planner_config.pregrasp_offset,
        )
        preplace = planned_drop.copy()
        preplace[2] += motion.planner_config.pregrasp_offset
        if relation in {"in", "on"}:
            preplace[2] = max(
                preplace[2],
                target_bounds[1, 2]
                + motion.planner_config.pregrasp_offset
                + grasp_height,
            )
        context = {"command_index": command_index, "command_text": command_text}

        observation = motion.move_to_pose(
            observation,
            PoseGoal(pregrasp, orientation),
            False,
            "plan approach to pre-grasp",
            cartesian=True,
            global_fallback=True,
            allowed_gripper_object=source_object,
            goal_tolerance=(
                PREGRASP_GOAL_TOLERANCE if source_reference_xy is not None else None
            ),
            source_reference_xy=source_reference_xy,
            joint_tracking_tolerance=(
                PREGRASP_JOINT_TOLERANCE if source_reference_xy is not None else None
            ),
            **context,
        )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(grasp_position, orientation),
            False,
            "collision-aware grasp approach",
            cartesian=True,
            allowed_gripper_object=source_object,
            source_reference_xy=source_reference_xy,
            **context,
        )
        observation = motion.hold_gripper(
            observation,
            True,
            "close gripper",
            object_name=source_object,
            **context,
        )
        if not is_object_grasped(self.env, source_object):
            raise RuntimeError(f"Failed to grasp '{source_object}'")

        payload_names = self._get_payload_names(source_object)
        attachment = motion.planner.world.make_attachment(
            (source_object, *payload_names)
        )
        correct_center_drop = (
            self.config.correct_center_drop_after_grasp
            and command_index == 0
            and source_object == "can"
            and target_object == "center_bowl"
            and relation == "in"
        )
        if not correct_center_drop:
            support_z = self._get_support_height(
                planned_drop[:2], target_bounds[1, 2] + 0.10
            )
        actual_source_bounds = get_object_bounds(self.env, source_object)
        actual_grasp_height = (
            float(observation[motion.eef_position_key][2]) - actual_source_bounds[0, 2]
        )
        if correct_center_drop:
            desired_can_xy = target_bounds.mean(axis=0)[:2] + np.asarray(
                self.config.center_placement_offset_xy_m
            )
            carried_can_xy = actual_source_bounds.mean(axis=0)[:2]
            eef_xy = np.asarray(observation[motion.eef_position_key][:2])
            post_grasp_offset_xy = eef_xy - carried_can_xy
            pre_grasp_offset_xy = grasp_position[:2] - source_bounds.mean(axis=0)[:2]
            old_drop_xy = planned_drop[:2].copy()
            planned_drop[:2] = _post_grasp_center_drop_xy(
                desired_can_xy,
                eef_xy,
                carried_can_xy,
            )
            preplace[:2] = planned_drop[:2]
            support_z = self._get_support_height(
                planned_drop[:2], target_bounds[1, 2] + 0.10
            )
            correction = {
                "desired_can_xy_m": desired_can_xy.tolist(),
                "pre_grasp_eef_minus_can_xy_m": pre_grasp_offset_xy.tolist(),
                "post_grasp_eef_minus_can_xy_m": post_grasp_offset_xy.tolist(),
                "old_eef_drop_xy_m": old_drop_xy.tolist(),
                "corrected_eef_drop_xy_m": planned_drop[:2].tolist(),
            }
            motion.metrics.center_drop_corrections.append(correction)
            LOGGER.info("Post-grasp center drop correction: %s", correction)
        planned_drop[2] = support_z + release_clearance + actual_grasp_height
        if relation == "in":
            planned_drop[2] = max(
                planned_drop[2], target_bounds[1, 2] + RIM_FINGERTIP_CLEARANCE
            )
        if correct_center_drop:
            pregrasp_offset = motion.planner_config.pregrasp_offset
            preplace[2] = max(
                planned_drop[2] + pregrasp_offset,
                target_bounds[1, 2] + pregrasp_offset + actual_grasp_height,
            )
        initial_contacts = motion.planner.world.initial_attachment_contacts(attachment)
        compound_bounds = self._get_compound_bounds(attachment.object_names)
        transport_exclusions = attachment.object_names
        if relation in {"in", "on"}:
            transport_exclusions = (*transport_exclusions, target_object)
        transit_height = self._get_transport_height(
            grasp_position[:2],
            planned_drop[:2],
            compound_bounds,
            actual_grasp_height,
            transport_exclusions,
        )
        lift = grasp_position.copy()
        transport_goal = preplace.copy()
        transport_direction = planned_drop[:2] - grasp_position[:2]
        transport_distance = float(np.linalg.norm(transport_direction))
        if relation in {"in", "on"} and transport_distance > 0:
            transport_direction /= transport_distance
            target_half_extent = (target_bounds[1, :2] - target_bounds[0, :2]) / 2
            payload_half_extent = (compound_bounds[1, :2] - compound_bounds[0, :2]) / 2
            approach_distance = (
                float(
                    np.dot(
                        np.abs(transport_direction),
                        target_half_extent
                        + payload_half_extent
                        + TRANSPORT_HORIZONTAL_CLEARANCE,
                    )
                )
                + TARGET_APPROACH_MARGIN
            )
            transport_goal[:2] -= transport_direction * min(
                approach_distance, transport_distance
            )
        elif _object_category(self.env, source_object) == "basket":
            direction = world_direction(
                TaskRelation(relation), self.env.robot_yaw_at_start
            )
            relation_axis = 0 if direction[0] != 0 else 1
            transport_goal[relation_axis] = grasp_position[relation_axis]
        if not np.allclose(transport_goal[:2], preplace[:2]):
            transit_height = max(
                transit_height,
                self._get_transport_height(
                    grasp_position[:2],
                    transport_goal[:2],
                    compound_bounds,
                    actual_grasp_height,
                    transport_exclusions,
                ),
                self._get_transport_height(
                    transport_goal[:2],
                    preplace[:2],
                    compound_bounds,
                    actual_grasp_height,
                    transport_exclusions,
                    payload_reference_xy=grasp_position[:2],
                ),
            )
        transport_waypoints: list[np.ndarray] = []
        if relation not in {"in", "on"} and _object_category(
            self.env, target_object
        ) in {"tupperware", "basket"}:
            waypoints, routed_height = self._find_lower_transport_route(
                grasp_position[:2],
                transport_goal[:2],
                compound_bounds,
                actual_grasp_height,
                transport_exclusions,
            )
            if not np.allclose(transport_goal[:2], preplace[:2]):
                routed_height = max(
                    routed_height,
                    self._get_transport_height(
                        transport_goal[:2],
                        preplace[:2],
                        compound_bounds,
                        actual_grasp_height,
                        transport_exclusions,
                        payload_reference_xy=grasp_position[:2],
                    ),
                )
            if waypoints and routed_height + 0.01 < transit_height:
                transport_waypoints = waypoints
                LOGGER.info(
                    "Transport detour lowers lift from %.3f m to %.3f m via %s",
                    transit_height,
                    routed_height,
                    [waypoint.tolist() for waypoint in waypoints],
                )
                transit_height = routed_height
        lift[2] = transit_height
        preplace[2] = max(preplace[2], transit_height)
        transport_goal[2] = max(transport_goal[2], transit_height)
        compound_height = compound_bounds[1, 2] - compound_bounds[0, 2]
        retreat = preplace.copy()
        retreat[2] = max(
            retreat[2],
            planned_drop[2]
            + compound_height
            - actual_grasp_height
            + RELEASE_RETREAT_CLEARANCE,
        )
        motion.metrics.grasp_to_lift_steps.append(1)
        observation = motion.move_to_pose(
            observation,
            PoseGoal(lift, orientation),
            True,
            "constrained lift",
            cartesian=True,
            attachment=attachment,
            allowed_contact_pairs=initial_contacts,
            allowed_gripper_object=source_object,
            loaded=True,
            **context,
        )
        for transport_waypoint in transport_waypoints:
            waypoint_pose = np.array([*transport_waypoint, transit_height], dtype=float)
            observation = motion.move_to_pose(
                observation,
                PoseGoal(waypoint_pose, orientation),
                True,
                "planned transport waypoint",
                cartesian=True,
                global_fallback=True,
                attachment=attachment,
                allowed_gripper_object=source_object,
                loaded=True,
                **context,
            )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(transport_goal, orientation),
            True,
            "planned transport",
            cartesian=True,
            global_fallback=True,
            attachment=attachment,
            allowed_gripper_object=source_object,
            loaded=True,
            **context,
        )
        if not np.allclose(transport_goal, preplace):
            observation = motion.move_to_pose(
                observation,
                PoseGoal(preplace, orientation),
                True,
                "align above target",
                cartesian=True,
                global_fallback=True,
                attachment=attachment,
                allowed_gripper_object=source_object,
                loaded=True,
                **context,
            )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(planned_drop, orientation),
            True,
            "constrained placement",
            cartesian=True,
            global_fallback=True,
            attachment=attachment,
            allowed_gripper_object=source_object,
            loaded=True,
            allow_early_release=True,
            **context,
        )
        motion.metrics.release_clearances.append(release_clearance)
        observation = motion.hold_gripper(
            observation,
            False,
            "open gripper",
            object_name=source_object,
            **context,
        )
        observation = motion.settle(observation, "settle placement", **context)
        released_center = get_object_bounds(self.env, source_object).mean(axis=0)
        retreat_contacts = (
            motion.planner.world.current_gripper_scene_contacts()
            if relation == "in"
            and _object_category(self.env, target_object) == "basket"
            else frozenset()
        )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(retreat, orientation),
            False,
            "constrained retreat",
            cartesian=True,
            global_fallback=(
                _object_category(self.env, source_object) == "bowl"
                or _object_category(self.env, target_object) == "basket"
            ),
            allowed_contact_pairs=retreat_contacts,
            allowed_gripper_object=source_object,
            **context,
        )
        release_displacement = float(
            np.linalg.norm(
                get_object_bounds(self.env, source_object).mean(axis=0)
                - released_center
            )
        )
        # Round produce keeps rolling inside a receptacle after release; the
        # postcondition still verifies that it ended up inside.
        if relation != "in" and release_displacement > MAXIMUM_RELEASE_DISPLACEMENT:
            raise MotionPlanningError(
                "constrained retreat",
                f"released object moved {release_displacement:.3f} m during retreat",
            )
        if correct_center_drop and self.config.park_after_center_placement:
            observation = motion.park_at_reset_configuration(observation, **context)
            park_displacement = float(
                np.linalg.norm(
                    get_object_bounds(self.env, source_object).mean(axis=0)
                    - released_center
                )
            )
            motion.metrics.robot_parks[-1]["released_can_displacement_m"] = (
                park_displacement
            )
            if (
                not np.isfinite(park_displacement)
                or park_displacement > MAXIMUM_RELEASE_DISPLACEMENT
            ):
                raise MotionPlanningError(
                    "source-blind joint park",
                    f"released can moved {park_displacement:.3f} m during park",
                )
        if not verify_relation(
            self.env,
            source_object,
            relation,
            target_object,
            tolerance=self.config.relation_tolerance,
        ):
            raise RuntimeError(
                f"Postcondition failed: {source_object} {relation} {target_object}"
            )
        for payload_name in payload_names:
            if not check_obj_in_receptacle(
                _simulation_env(self.env), payload_name, source_object
            ):
                raise RuntimeError(
                    f"Loaded basket lost payload '{payload_name}' during transport"
                )
        return observation, CommandBoundary(
            command_index=command_index,
            command_text=command_text,
            simulator_state=get_simulator_state(self.env),
        )

    def _get_payload_names(self, source_object: str) -> tuple[str, ...]:
        if _object_category(self.env, source_object) != "basket":
            return ()
        simulation_env = _simulation_env(self.env)
        return tuple(
            object_name
            for object_name in simulation_env.objects
            if object_name != source_object
            and check_obj_in_receptacle(simulation_env, object_name, source_object)
        )

    def _get_compound_bounds(self, object_names: tuple[str, ...]) -> np.ndarray:
        """Return world-aligned bounds enclosing every carried object."""
        bounds = [get_object_bounds(self.env, name) for name in object_names]
        return np.stack(
            (
                np.min([item[0] for item in bounds], axis=0),
                np.max([item[1] for item in bounds], axis=0),
            )
        )

    def _find_lower_transport_route(
        self,
        start_xy: np.ndarray,
        end_xy: np.ndarray,
        compound_bounds: np.ndarray,
        grasp_height: float,
        carried_object_names: tuple[str, ...],
    ) -> tuple[list[np.ndarray], float]:
        """Find a short rectilinear route around direct-path blockers."""
        best_waypoints: list[np.ndarray] = []
        best_height = float("inf")
        best_length = float("inf")
        routes: list[list[np.ndarray]] = [
            [np.array([start_xy[0], end_xy[1]])],
            [np.array([end_xy[0], start_xy[1]])],
        ]
        minimum_payload_offset = compound_bounds[0, :2] - start_xy
        maximum_payload_offset = compound_bounds[1, :2] - start_xy
        simulation_env = _simulation_env(self.env)
        for object_name in simulation_env.objects:
            if object_name in carried_object_names:
                continue
            obstacle_bounds = get_object_bounds(self.env, object_name)
            expanded_minimum = (
                obstacle_bounds[0, :2]
                - maximum_payload_offset
                - TRANSPORT_HORIZONTAL_CLEARANCE
            )
            expanded_maximum = (
                obstacle_bounds[1, :2]
                - minimum_payload_offset
                + TRANSPORT_HORIZONTAL_CLEARANCE
            )
            expanded_bounds = np.stack((expanded_minimum, expanded_maximum))
            if not _segment_intersects_bounds(start_xy, end_xy, expanded_bounds):
                continue
            for y in (
                expanded_minimum[1] - TARGET_APPROACH_MARGIN,
                expanded_maximum[1] + TARGET_APPROACH_MARGIN,
            ):
                routes.append([np.array([start_xy[0], y]), np.array([end_xy[0], y])])
            for x in (
                expanded_minimum[0] - TARGET_APPROACH_MARGIN,
                expanded_maximum[0] + TARGET_APPROACH_MARGIN,
            ):
                routes.append([np.array([x, start_xy[1]]), np.array([x, end_xy[1]])])
        for waypoints in routes:
            positions = [start_xy, *waypoints, end_xy]
            if any(
                np.allclose(first, second)
                for first, second in zip(positions, positions[1:])
            ):
                continue
            route_height = max(
                self._get_transport_height(
                    first,
                    second,
                    compound_bounds,
                    grasp_height,
                    carried_object_names,
                    payload_reference_xy=start_xy,
                )
                for first, second in zip(positions, positions[1:])
            )
            route_length = sum(
                float(np.linalg.norm(second - first))
                for first, second in zip(positions, positions[1:])
            )
            if route_height < best_height or (
                np.isclose(route_height, best_height) and route_length < best_length
            ):
                best_waypoints = waypoints
                best_height = route_height
                best_length = route_length
        return best_waypoints, best_height

    def _get_transport_height(
        self,
        start_xy: np.ndarray,
        end_xy: np.ndarray,
        compound_bounds: np.ndarray,
        grasp_height: float,
        carried_object_names: tuple[str, ...],
        payload_reference_xy: np.ndarray | None = None,
    ) -> float:
        """Return the lowest EEF height that clears the swept payload corridor."""
        reference_xy = (
            start_xy if payload_reference_xy is None else payload_reference_xy
        )
        minimum_payload_offset = compound_bounds[0, :2] - reference_xy
        maximum_payload_offset = compound_bounds[1, :2] - reference_xy
        required_bottom_height = compound_bounds[0, 2] + MINIMUM_LIFT_CLEARANCE
        blocking_objects: list[str] = []
        simulation_env = _simulation_env(self.env)
        for object_name in simulation_env.objects:
            if object_name in carried_object_names:
                continue
            obstacle_bounds = get_object_bounds(self.env, object_name)
            expanded_bounds = np.stack(
                (
                    obstacle_bounds[0, :2]
                    - maximum_payload_offset
                    - TRANSPORT_HORIZONTAL_CLEARANCE,
                    obstacle_bounds[1, :2]
                    - minimum_payload_offset
                    + TRANSPORT_HORIZONTAL_CLEARANCE,
                )
            )
            if _segment_intersects_bounds(start_xy, end_xy, expanded_bounds):
                blocking_objects.append(object_name)
                required_bottom_height = max(
                    required_bottom_height,
                    obstacle_bounds[1, 2] + TRANSPORT_OBJECT_CLEARANCE,
                )
        transport_height = float(required_bottom_height + grasp_height)
        LOGGER.info(
            "Transport height %.3f m for blockers %s",
            transport_height,
            blocking_objects,
        )
        return transport_height

    def _get_planned_drop_position(
        self,
        source_object: str,
        grasp_position: np.ndarray,
        target_object: str,
        target: ObjectEstimate,
        relation: str,
    ) -> tuple[np.ndarray, float]:
        """Compute a low release pose from source and target geometry."""
        source_bounds = get_object_bounds(self.env, source_object)
        target_bounds = get_object_bounds(self.env, target_object)
        source_center = source_bounds.mean(axis=0)
        target_center = target_bounds.mean(axis=0)
        grasp_offset = grasp_position - source_center
        clearance = self.motion.planner_config.release_clearance
        grasp_height = grasp_position[2] - source_bounds[0, 2]

        if relation == "in":
            drop = target.world_point.copy()
            desired_center_xy = self._get_receptacle_placement_center(
                source_object, target_object
            )
            desired_center_xy = desired_center_xy + np.asarray(
                self.config.center_placement_offset_xy_m
            )
            drop[:2] = desired_center_xy + grasp_offset[:2]
            support_z = self._get_support_height(drop[:2], target_bounds[1, 2] + 0.10)
            drop[2] = support_z + clearance + grasp_height
            # Low grasps on short objects would otherwise put the fingertips below
            # the receptacle rim at release.
            drop[2] = max(drop[2], target_bounds[1, 2] + RIM_FINGERTIP_CLEARANCE)
            if _object_category(self.env, target_object) == "basket":
                drop[2] = max(
                    drop[2],
                    target_bounds[1, 2]
                    + clearance
                    + grasp_height
                    + BASKET_RELEASE_ABOVE_RIM_CLEARANCE,
                )
            return drop, clearance
        if relation == "on":
            drop = target_center + grasp_offset
            # Leave room for items already on the support (tray, plate, board).
            drop[:2] = (
                self._get_receptacle_placement_center(source_object, target_object)
                + grasp_offset[:2]
            )
            support_z = self._get_support_height(drop[:2], target_bounds[1, 2] + 0.10)
            drop[2] = support_z + clearance + grasp_height
            return drop, clearance

        drop = self._get_drop_position(
            source_object, grasp_position, target_object, target, relation
        )
        drop[2] = grasp_position[2] + clearance
        return drop, clearance

    def _get_receptacle_placement_center(
        self, source_object: str, target_object: str
    ) -> np.ndarray:
        """Choose an interior XY slot away from objects already in a receptacle."""
        source_bounds = get_object_bounds(self.env, source_object)
        target_bounds = get_object_bounds(self.env, target_object)
        target_center = target_bounds.mean(axis=0)[:2]
        simulation_env = _simulation_env(self.env)
        occupied_centers = [
            get_object_bounds(self.env, object_name).mean(axis=0)[:2]
            for object_name in simulation_env.objects
            if object_name not in {source_object, target_object}
            and check_obj_in_receptacle(simulation_env, object_name, target_object)
        ]
        if not occupied_centers:
            return target_center

        source_half_extent = (source_bounds[1, :2] - source_bounds[0, :2]) / 2
        target_half_extent = (target_bounds[1, :2] - target_bounds[0, :2]) / 2
        available_extent = (
            target_half_extent - source_half_extent - RECEPTACLE_PLACEMENT_INSET
        )
        slot_distance = 0.65 * float(np.min(available_extent))
        offsets = np.asarray(
            [
                [0.0, -slot_distance],
                [0.0, slot_distance],
                [-slot_distance, 0.0],
                [slot_distance, 0.0],
                [0.0, 0.0],
            ]
        )
        candidates = target_center + offsets
        scores = [
            min(np.linalg.norm(candidate - center) for center in occupied_centers)
            for candidate in candidates
        ]
        return candidates[int(np.argmax(scores))]

    def _get_support_height(self, xy: np.ndarray, ray_start_z: float) -> float:
        """Ray-cast downward to the visible placement support surface."""
        geom_id = np.asarray([-1], dtype=np.int32)
        origin = np.asarray([xy[0], xy[1], ray_start_z], dtype=np.float64)
        distance = mujoco.mj_ray(
            self.env.sim.model._model,
            self.env.sim.data._data,
            origin,
            np.asarray([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            geom_id,
        )
        if distance < 0:
            raise RuntimeError(f"No support surface found below {xy.tolist()}")
        return float(ray_start_z - distance)

    def _get_drop_position(
        self,
        source_object: str,
        grasp_position: np.ndarray,
        target_object: str,
        target: ObjectEstimate,
        relation: str,
    ) -> np.ndarray:
        source_bounds = get_object_bounds(self.env, source_object)
        target_bounds = get_object_bounds(self.env, target_object)
        source_center = source_bounds.mean(axis=0)
        target_center = target_bounds.mean(axis=0)
        grasp_offset = grasp_position - source_center

        desired_center = source_center.copy()
        if relation == "in":
            drop = target.world_point.copy()
            drop[:2] = target_center[:2] + grasp_offset[:2]
            drop[2] = target_bounds[1, 2] + self.config.drop_clearance
            return drop
        if relation == "on":
            desired_center[:2] = target_center[:2]
            desired_center[2] = (
                target_bounds[1, 2]
                + (source_center[2] - source_bounds[0, 2])
                + self.config.placement_clearance
            )
            return desired_center + grasp_offset

        source_half_size = (source_bounds[1] - source_bounds[0]) / 2
        target_half_size = (target_bounds[1] - target_bounds[0]) / 2
        source_category = _object_category(self.env, source_object)
        target_category = _object_category(self.env, target_object)
        directional_clearance = relations.directional_clearance(
            TaskRelation(relation),
            source_category,
            target_category,
            self.config.directional_clearance,
            source_height=float(source_bounds[1, 2] - source_bounds[0, 2]),
            target_height=float(target_bounds[1, 2] - target_bounds[0, 2]),
        )
        direction = world_direction(TaskRelation(relation), self.env.robot_yaw_at_start)
        relation_axis = 0 if direction[0] != 0 else 1
        orthogonal_axis = 1 - relation_axis
        is_lateral = TaskRelation(relation) in {
            TaskRelation.LEFT_OF,
            TaskRelation.RIGHT_OF,
        }
        desired_center[:2] = relations.directional_destination_center(
            TaskRelation(relation),
            self.env.robot_yaw_at_start,
            source_half_size[:2],
            target_center,
            target_half_size[:2],
            directional_clearance,
        )
        if target_category == "basket" and not is_lateral:
            minimum_overlapping_center = (
                target_bounds[0, 1]
                - source_half_size[1]
                + TRANSPORT_HORIZONTAL_CLEARANCE
            )
            maximum_overlapping_center = (
                target_bounds[1, 1]
                + source_half_size[1]
                - TRANSPORT_HORIZONTAL_CLEARANCE
            )
            desired_center[1] = np.clip(
                source_center[1],
                minimum_overlapping_center,
                maximum_overlapping_center,
            )
        if source_category in {"basket", "bowl"}:
            maximum_offset = 0.425 * (
                source_half_size[orthogonal_axis] + target_half_size[orthogonal_axis]
            )
            candidate_centers = []
            for offset in (-maximum_offset, 0.0, maximum_offset):
                candidate = desired_center[:2].copy()
                candidate[orthogonal_axis] += offset
                candidate_centers.append(candidate)
            simulation_env = _simulation_env(self.env)
            obstacle_bounds = [
                get_object_bounds(self.env, object_name)[:, :2]
                for object_name in simulation_env.objects
                if object_name not in {source_object, target_object}
                and not check_obj_in_receptacle(
                    simulation_env, object_name, source_object
                )
            ]
            if obstacle_bounds:
                scores = []
                for candidate in candidate_centers:
                    candidate_bounds = np.stack(
                        (
                            candidate - source_half_size[:2],
                            candidate + source_half_size[:2],
                        )
                    )
                    overlap_area = sum(
                        np.prod(
                            np.maximum(
                                np.minimum(candidate_bounds[1], obstacle[1])
                                - np.maximum(candidate_bounds[0], obstacle[0]),
                                0.0,
                            )
                        )
                        for obstacle in obstacle_bounds
                    )
                    scores.append(
                        -overlap_area
                        - 1e-3 * np.linalg.norm(candidate - desired_center[:2])
                    )
                desired_center[:2] = candidate_centers[int(np.argmax(scores))]
        self._check_destination_reach(
            source_object,
            desired_center[:2],
            source_half_size[:2],
            float(source_bounds[1, 2] - source_bounds[0, 2]),
        )
        desired_center[2] += self.config.placement_clearance
        return desired_center + grasp_offset

    def _check_destination_reach(
        self,
        source_object: str,
        destination: np.ndarray,
        source_half_size: np.ndarray,
        source_height: float,
    ) -> None:
        """Raise if the source's destination box leaves the robot's workspace.

        An object the task moves again is lifted from this destination, so it is held
        to the lift reach limit like the sampler does.
        """
        workspace = self.env.config.workspace
        if workspace is None:
            return
        corners = np.array(
            [
                destination + np.array([sign_x, sign_y]) * source_half_size
                for sign_x in (-1, 1)
                for sign_y in (-1, 1)
            ]
        )
        yaw = self.env.robot_yaw_at_start
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        robot_local_points = (corners - self.env.init_robot_base_pos[:2]) @ rotation
        moves = sum(
            1
            for source, _, _ in self.env.config.placement_commands
            if source == source_object
        )
        violation = get_reach_violation(
            robot_local_points,
            get_reach_check_workspace(workspace),
            will_be_lifted=moves > 1 and source_height >= LIFT_REACH_MIN_HEIGHT_M,
        )
        if violation is not None:
            raise ValueError(f"Destination is out of the robot's reach: {violation}")


def _get_pregrasp_position(
    grasp_position: np.ndarray,
    source_bounds: np.ndarray,
    pregrasp_offset: float,
) -> np.ndarray:
    """Return a pre-grasp pose that clears the object's top surface."""
    pregrasp = np.asarray(grasp_position, dtype=np.float64).copy()
    pregrasp[2] = max(
        pregrasp[2] + pregrasp_offset,
        source_bounds[1, 2] + PREGRASP_OBJECT_CLEARANCE,
    )
    return pregrasp


def _segment_intersects_bounds(
    start: np.ndarray, end: np.ndarray, bounds: np.ndarray
) -> bool:
    """Return whether a 2D line segment intersects an axis-aligned box."""
    start = np.asarray(start, dtype=np.float64)
    direction = np.asarray(end, dtype=np.float64) - start
    minimum_fraction = 0.0
    maximum_fraction = 1.0
    for axis in range(2):
        if abs(direction[axis]) < 1e-12:
            if start[axis] < bounds[0, axis] or start[axis] > bounds[1, axis]:
                return False
            continue
        first = (bounds[0, axis] - start[axis]) / direction[axis]
        second = (bounds[1, axis] - start[axis]) / direction[axis]
        entry, exit_ = sorted((first, second))
        minimum_fraction = max(minimum_fraction, entry)
        maximum_fraction = min(maximum_fraction, exit_)
        if minimum_fraction > maximum_fraction:
            return False
    return True


def _quaternion_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Return the shortest rotation angle between two xyzw quaternions."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    return float(2.0 * np.arccos(np.clip(abs(np.dot(first, second)), 0.0, 1.0)))


def _relation_value(relation: Any) -> str:
    value = getattr(relation, "value", relation)
    return str(value)
