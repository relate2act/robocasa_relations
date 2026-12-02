"""MuJoCo-backed joint-space motion planning for configured scenes."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import mujoco
import numpy as np
from robosuite.utils import transform_utils
from robosuite.utils.control_utils import orientation_error

from robocasa_relations.example_env import SceneGymEnv

LOGGER = logging.getLogger(__name__)
PANDA_JOINT_VELOCITY_LIMITS = np.asarray(
    [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=np.float64
)
IK_LOCAL_RESTART_FRACTIONS = (0.04, 0.08, 0.16, 0.24)


@dataclass(frozen=True)
class PlannerConfig:
    """Configuration for IK, geometric planning, and trajectory tracking."""

    planning_time_budget: float = 2.0
    max_replans: int = 4
    position_tolerance: float = 0.01
    orientation_tolerance: float = np.deg2rad(5.0)
    cartesian_step: float = 0.01
    collision_edge_resolution: float = 0.02
    planner_range: float = 0.15
    pregrasp_offset: float = 0.05
    release_clearance: float = 0.02
    joint_velocity_scale: float = 0.20
    loaded_joint_velocity_scale: float = 0.05
    joint_tracking_tolerance: float = 0.04
    loaded_joint_tracking_tolerance: float = 0.015
    tracking_error_threshold: float = 0.15
    tracking_error_steps: int = 5
    ik_max_iterations: int = 100
    ik_restarts: int = 8
    ik_damping: float = 1e-3
    ik_max_step: float = 0.10
    global_corridor_radius: float = 0.08
    global_height_margin: float = 0.03


@dataclass(frozen=True)
class PoseGoal:
    """World-frame end-effector pose using an ``xyzw`` quaternion."""

    position: np.ndarray
    quaternion: np.ndarray


@dataclass(frozen=True)
class AttachedCompound:
    """Bodies carried rigidly relative to the end effector while planning."""

    object_names: tuple[str, ...]
    eef_to_body: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class MotionPlanRequest:
    """One joint-space planning request against the current MuJoCo world."""

    start_configuration: np.ndarray
    goal: PoseGoal
    seed: int
    attachment: AttachedCompound | None = None
    allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset()
    allowed_gripper_object: str | None = None
    time_budget: float | None = None
    velocity_scale: float | None = None
    reference_orientation: np.ndarray | None = None
    max_orientation_deviation: float | None = None
    max_eef_height: float | None = None
    corridor_start: np.ndarray | None = None
    corridor_radius: float | None = None


@dataclass(frozen=True)
class JointTrajectory:
    """Joint targets sampled at a fixed control interval."""

    positions: np.ndarray
    timestep: float


class PlanningFailureReason(str, Enum):
    """Stable machine-readable planner failure categories."""

    INVALID_START = "invalid_start"
    IK_FAILURE = "ik_failure"
    INVALID_GOAL = "invalid_goal"
    TIMEOUT = "timeout"
    INVALID_PATH = "invalid_path"


@dataclass(frozen=True)
class PlanningDiagnostics:
    """Actionable details for a successful or failed planning request."""

    success: bool
    reason: PlanningFailureReason | None
    message: str
    planning_time: float
    seed: int
    offending_contacts: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible diagnostics."""
        return {
            "success": self.success,
            "reason": self.reason.value if self.reason is not None else None,
            "message": self.message,
            "planning_time": self.planning_time,
            "seed": self.seed,
            "offending_contacts": [list(pair) for pair in self.offending_contacts],
        }


@dataclass(frozen=True)
class MotionPlanResult:
    """A planned trajectory or a structured failure."""

    trajectory: JointTrajectory | None
    diagnostics: PlanningDiagnostics


class MotionPlanner(Protocol):
    """Narrow planner contract consumed by the planned executor."""

    def plan(self, request: MotionPlanRequest) -> MotionPlanResult:
        """Plan a global collision-free path to an end-effector pose."""

    def plan_cartesian(self, request: MotionPlanRequest) -> MotionPlanResult:
        """Plan a short collision-checked Cartesian segment."""


class MujocoCollisionWorld:
    """Evaluate Panda and attached-body collisions in scratch MuJoCo data."""

    def __init__(self, env: SceneGymEnv) -> None:
        """Build geom and joint indexes without copying live simulator state."""
        self.env = env
        self.simulation_env = getattr(env, "env", env)
        self.robot = self.simulation_env.robots[0]
        self.model = env.sim.model._model
        self.data = mujoco.MjData(self.model)
        self.arm_qpos_indexes = np.asarray(
            self.robot._ref_joint_pos_indexes, dtype=np.int32
        )
        self.arm_qvel_indexes = np.asarray(
            self.robot._ref_joint_vel_indexes, dtype=np.int32
        )
        self.arm_joint_ids = np.asarray(self.robot.arm_joint_indexes, dtype=np.int32)
        self.joint_limits = np.asarray(self.model.jnt_range[self.arm_joint_ids]).copy()
        self.eef_site_id = int(self.robot.eef_site_id["right"])

        robot_geom_names = list(self.robot.robot_model.contact_geoms)
        gripper = self.robot.gripper["right"]
        gripper_geom_names = list(gripper.contact_geoms)
        self.robot_geom_ids = frozenset(
            self.simulation_env.sim.model.geom_name2id(name)
            for name in robot_geom_names + gripper_geom_names
        )
        self.gripper_geom_ids = frozenset(
            self.simulation_env.sim.model.geom_name2id(name)
            for name in gripper_geom_names
        )
        self.object_geom_ids = {
            name: self._body_subtree_geom_ids(obj.root_body)
            for name, obj in self.simulation_env.objects.items()
        }
        self.last_ik_contacts: tuple[tuple[str, str], ...] = ()

    def sync(self) -> None:
        """Copy the current live generalized state into scratch data."""
        live_data = self.env.sim.data._data
        self.data.qpos[:] = live_data.qpos
        self.data.qvel[:] = live_data.qvel
        self.data.act[:] = live_data.act
        self.data.time = live_data.time
        mujoco.mj_forward(self.model, self.data)

    def current_configuration(self) -> np.ndarray:
        """Return the live seven-joint Panda configuration."""
        return np.asarray(
            self.env.sim.data.qpos[self.arm_qpos_indexes], dtype=np.float64
        ).copy()

    def current_pose(self) -> PoseGoal:
        """Return the current live end-effector pose."""
        position = np.asarray(
            self.env.sim.data.site_xpos[self.eef_site_id], dtype=np.float64
        ).copy()
        rotation = np.asarray(
            self.env.sim.data.site_xmat[self.eef_site_id], dtype=np.float64
        ).reshape(3, 3)
        return PoseGoal(position, transform_utils.mat2quat(rotation))

    def make_attachment(self, object_names: tuple[str, ...]) -> AttachedCompound:
        """Capture body transforms relative to the current end effector."""
        self.sync()
        eef_pose = self._eef_transform()
        world_to_eef = np.linalg.inv(eef_pose)
        transforms = []
        for object_name in object_names:
            obj = self.simulation_env.objects[object_name]
            body_id = self.simulation_env.sim.model.body_name2id(obj.root_body)
            transforms.append(world_to_eef @ self._body_transform(body_id))
        return AttachedCompound(object_names, tuple(transforms))

    def active_contact_pairs(
        self,
        configuration: np.ndarray,
        attachment: AttachedCompound | None = None,
        allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset(),
        allowed_gripper_object: str | None = None,
    ) -> tuple[tuple[str, str], ...]:
        """Return disallowed collision pairs at one candidate configuration."""
        self._set_candidate(configuration, attachment)
        attached_geom_ids = self._attached_geom_ids(attachment)
        allowed_object_geom_ids = (
            self.object_geom_ids[allowed_gripper_object]
            if allowed_gripper_object is not None
            else frozenset()
        )
        contacts: set[tuple[str, str]] = set()
        for contact in self.data.contact[: self.data.ncon]:
            if float(contact.dist) > 0.0:
                continue
            first = int(contact.geom1)
            second = int(contact.geom2)
            canonical = _canonical_pair(first, second)
            if canonical in allowed_contact_pairs:
                continue
            first_robot = first in self.robot_geom_ids
            second_robot = second in self.robot_geom_ids
            first_attached = first in attached_geom_ids
            second_attached = second in attached_geom_ids

            if first in self.gripper_geom_ids and second in self.gripper_geom_ids:
                continue
            if first_attached and second_attached:
                continue
            if (
                first in self.gripper_geom_ids and second in allowed_object_geom_ids
            ) or (second in self.gripper_geom_ids and first in allowed_object_geom_ids):
                continue
            if attachment is not None and (
                (first in self.gripper_geom_ids and second_attached)
                or (second in self.gripper_geom_ids and first_attached)
            ):
                continue
            if not (first_robot or second_robot or first_attached or second_attached):
                continue
            contacts.add(
                tuple(
                    sorted(
                        (
                            _geom_name(self.model, first),
                            _geom_name(self.model, second),
                        )
                    )
                )
            )
        return tuple(sorted(contacts))

    def is_valid(
        self,
        configuration: np.ndarray,
        attachment: AttachedCompound | None = None,
        allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset(),
        allowed_gripper_object: str | None = None,
        request: MotionPlanRequest | None = None,
    ) -> bool:
        """Return whether one candidate respects limits and collision rules."""
        configuration = np.asarray(configuration, dtype=np.float64)
        if np.any(configuration < self.joint_limits[:, 0]) or np.any(
            configuration > self.joint_limits[:, 1]
        ):
            return False
        contacts = self.active_contact_pairs(
            configuration,
            attachment,
            allowed_contact_pairs,
            allowed_gripper_object,
        )
        if contacts:
            return False
        if request is None:
            return True
        eef_position = self.data.site_xpos[self.eef_site_id]
        if (
            request.max_eef_height is not None
            and eef_position[2] > request.max_eef_height
        ):
            return False
        if (
            request.reference_orientation is not None
            and request.max_orientation_deviation is not None
        ):
            eef_orientation = transform_utils.mat2quat(
                self.data.site_xmat[self.eef_site_id].reshape(3, 3)
            )
            if (
                _quaternion_distance(request.reference_orientation, eef_orientation)
                > request.max_orientation_deviation
            ):
                return False
        if request.corridor_start is not None and request.corridor_radius is not None:
            if (
                _point_segment_distance(
                    eef_position,
                    request.corridor_start,
                    request.goal.position,
                )
                > request.corridor_radius
            ):
                return False
        return True

    def solve_ik(
        self,
        goal: PoseGoal,
        initial_configuration: np.ndarray,
        config: PlannerConfig,
        rng: np.random.Generator,
        attachment: AttachedCompound | None = None,
        allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset(),
        allowed_gripper_object: str | None = None,
        restarts: int | None = None,
    ) -> np.ndarray | None:
        """Solve collision-checked damped-least-squares IK."""
        self.last_ik_contacts = ()
        goal_position = np.asarray(goal.position, dtype=np.float64)
        goal_rotation = transform_utils.quat2mat(
            np.asarray(goal.quaternion, dtype=np.float64)
        )
        restart_count = config.ik_restarts if restarts is None else restarts
        initial_configuration = np.asarray(initial_configuration, dtype=np.float64)
        seeds = self._get_ik_seeds(initial_configuration, restart_count, rng)
        solutions: list[np.ndarray] = []

        for seed_index, configuration in enumerate(seeds):
            for _ in range(config.ik_max_iterations):
                self._set_candidate(configuration, attachment=None)
                current_position = self.data.site_xpos[self.eef_site_id]
                current_rotation = self.data.site_xmat[self.eef_site_id].reshape(3, 3)
                position_error = goal_position - current_position
                rotation_error = orientation_error(goal_rotation, current_rotation)
                if (
                    np.linalg.norm(position_error) <= config.position_tolerance
                    and np.linalg.norm(rotation_error) <= config.orientation_tolerance
                ):
                    self.last_ik_contacts = self.active_contact_pairs(
                        configuration,
                        attachment,
                        allowed_contact_pairs,
                        allowed_gripper_object,
                    )
                    if not self.last_ik_contacts:
                        if seed_index == 0:
                            return configuration.copy()
                        solutions.append(configuration.copy())
                    break

                jacobian_position = np.zeros((3, self.model.nv))
                jacobian_rotation = np.zeros((3, self.model.nv))
                mujoco.mj_jacSite(
                    self.model,
                    self.data,
                    jacobian_position,
                    jacobian_rotation,
                    self.eef_site_id,
                )
                jacobian = np.vstack((jacobian_position, jacobian_rotation))[
                    :, self.arm_qvel_indexes
                ]
                error = np.concatenate((position_error, rotation_error))
                regularized = jacobian @ jacobian.T + config.ik_damping * np.eye(
                    jacobian.shape[0]
                )
                delta = jacobian.T @ np.linalg.solve(regularized, error)
                max_delta = float(np.max(np.abs(delta)))
                if max_delta > config.ik_max_step:
                    delta *= config.ik_max_step / max_delta
                configuration = np.clip(
                    configuration + delta,
                    self.joint_limits[:, 0],
                    self.joint_limits[:, 1],
                )
        if not solutions:
            return None
        joint_ranges = self.joint_limits[:, 1] - self.joint_limits[:, 0]
        return min(
            solutions,
            key=lambda solution: float(
                np.linalg.norm((solution - initial_configuration) / joint_ranges)
            ),
        )

    def _get_ik_seeds(
        self,
        initial_configuration: np.ndarray,
        restart_count: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Generate nearby IK restarts before exploring the full joint range."""
        seeds = [initial_configuration.copy()]
        joint_ranges = self.joint_limits[:, 1] - self.joint_limits[:, 0]
        local_restart_count = min(
            max(0, restart_count - 1), len(IK_LOCAL_RESTART_FRACTIONS)
        )
        for fraction in IK_LOCAL_RESTART_FRACTIONS[:local_restart_count]:
            seeds.append(
                np.clip(
                    initial_configuration
                    + rng.normal(size=7) * joint_ranges * fraction,
                    self.joint_limits[:, 0],
                    self.joint_limits[:, 1],
                )
            )
        for _ in range(max(0, restart_count - len(seeds))):
            seeds.append(rng.uniform(self.joint_limits[:, 0], self.joint_limits[:, 1]))
        return seeds

    def interpolate_is_valid(
        self,
        start: np.ndarray,
        end: np.ndarray,
        resolution: float,
        request: MotionPlanRequest,
    ) -> bool:
        """Densely revalidate one configuration-space edge."""
        steps = max(1, int(np.ceil(np.max(np.abs(end - start)) / resolution)))
        return all(
            self.is_valid(
                start + (end - start) * (step / steps),
                request.attachment,
                request.allowed_contact_pairs,
                request.allowed_gripper_object,
                request,
            )
            for step in range(steps + 1)
        )

    def live_disallowed_contacts(
        self,
        attachment: AttachedCompound | None,
        allowed_gripper_object: str | None = None,
        allowed_contact_pairs: frozenset[tuple[int, int]] = frozenset(),
    ) -> tuple[tuple[str, str], ...]:
        """Evaluate current live contacts using the planning contact policy."""
        return self.active_contact_pairs(
            self.current_configuration(),
            attachment,
            allowed_contact_pairs,
            allowed_gripper_object=allowed_gripper_object,
        )

    def initial_attachment_contacts(
        self, attachment: AttachedCompound
    ) -> frozenset[tuple[int, int]]:
        """Return current non-robot contacts involving attached geometry."""
        self._set_candidate(self.current_configuration(), attachment)
        attached_ids = self._attached_geom_ids(attachment)
        pairs = set()
        for contact in self.data.contact[: self.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in attached_ids) != (second in attached_ids):
                if (
                    first not in self.robot_geom_ids
                    and second not in self.robot_geom_ids
                ):
                    pairs.add(_canonical_pair(first, second))
        return frozenset(pairs)

    def current_gripper_scene_contacts(self) -> frozenset[tuple[int, int]]:
        """Return gripper contacts with scene objects at the current pose."""
        self._set_candidate(self.current_configuration(), None)
        scene_ids = set().union(*self.object_geom_ids.values())
        pairs = set()
        for contact in self.data.contact[: self.data.ncon]:
            if float(contact.dist) > 0.0:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in self.gripper_geom_ids and second in scene_ids) or (
                second in self.gripper_geom_ids and first in scene_ids
            ):
                pairs.add(_canonical_pair(first, second))
        return frozenset(pairs)

    def _set_candidate(
        self, configuration: np.ndarray, attachment: AttachedCompound | None
    ) -> None:
        self.sync()
        self.data.qpos[self.arm_qpos_indexes] = configuration
        self.data.qvel[self.arm_qvel_indexes] = 0.0
        mujoco.mj_forward(self.model, self.data)
        if attachment is not None:
            eef_pose = self._eef_transform()
            for object_name, relative_pose in zip(
                attachment.object_names, attachment.eef_to_body
            ):
                self._set_object_pose(object_name, eef_pose @ relative_pose)
            mujoco.mj_forward(self.model, self.data)

    def _set_object_pose(self, object_name: str, pose: np.ndarray) -> None:
        obj = self.simulation_env.objects[object_name]
        joint_id = self.simulation_env.sim.model.joint_name2id(obj.joints[0])
        qpos_address = int(self.model.jnt_qposadr[joint_id])
        quaternion_xyzw = transform_utils.mat2quat(pose[:3, :3])
        self.data.qpos[qpos_address : qpos_address + 3] = pose[:3, 3]
        self.data.qpos[qpos_address + 3 : qpos_address + 7] = np.roll(
            quaternion_xyzw, 1
        )

    def _eef_transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, 3] = self.data.site_xpos[self.eef_site_id]
        transform[:3, :3] = self.data.site_xmat[self.eef_site_id].reshape(3, 3)
        return transform

    def _body_transform(self, body_id: int) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, 3] = self.data.xpos[body_id]
        quaternion_xyzw = np.roll(self.data.xquat[body_id], -1)
        transform[:3, :3] = transform_utils.quat2mat(quaternion_xyzw)
        return transform

    def _body_subtree_geom_ids(self, body_name: str) -> frozenset[int]:
        root_id = self.simulation_env.sim.model.body_name2id(body_name)
        body_ids = []
        for body_id in range(self.model.nbody):
            ancestor = body_id
            while ancestor != 0:
                if ancestor == root_id:
                    body_ids.append(body_id)
                    break
                ancestor = int(self.model.body_parentid[ancestor])
        return frozenset(
            int(geom_id)
            for geom_id in np.flatnonzero(
                np.isin(self.model.geom_bodyid, np.asarray(body_ids))
            )
        )

    def _attached_geom_ids(self, attachment: AttachedCompound | None) -> frozenset[int]:
        if attachment is None:
            return frozenset()
        return frozenset(
            geom_id
            for object_name in attachment.object_names
            for geom_id in self.object_geom_ids[object_name]
        )


class MujocoOmplPlanner:
    """RRT-Connect planning with MuJoCo state validity and numerical IK."""

    _ompl_seeded = False

    def __init__(
        self,
        env: SceneGymEnv,
        config: PlannerConfig | None = None,
    ) -> None:
        """Create a planner for one reset scene."""
        self.env = env
        self.config = config or PlannerConfig()
        self.world = MujocoCollisionWorld(env)

    def plan(self, request: MotionPlanRequest) -> MotionPlanResult:
        """Plan a collision-free RRT-Connect path and time-parameterize it."""
        start_time = time.perf_counter()
        start = np.asarray(request.start_configuration, dtype=np.float64)
        contacts = self.world.active_contact_pairs(
            start,
            request.attachment,
            request.allowed_contact_pairs,
            request.allowed_gripper_object,
        )
        if contacts:
            return self._failure(
                PlanningFailureReason.INVALID_START,
                "Start configuration is in collision",
                request,
                start_time,
                contacts,
            )
        rng = np.random.default_rng(request.seed)
        goal_configuration = self.world.solve_ik(
            request.goal,
            start,
            self.config,
            rng,
            request.attachment,
            request.allowed_contact_pairs,
            request.allowed_gripper_object,
        )
        if goal_configuration is None:
            return self._failure(
                PlanningFailureReason.IK_FAILURE,
                "No collision-free IK solution reached the pose tolerance",
                request,
                start_time,
            )
        return self._plan_joint_goal(request, goal_configuration, start_time)

    def plan_to_configuration(
        self, request: MotionPlanRequest, goal_configuration: np.ndarray
    ) -> MotionPlanResult:
        """Plan to one explicit collision-checked joint configuration."""
        start_time = time.perf_counter()
        goal_configuration = np.asarray(goal_configuration, dtype=np.float64)
        if goal_configuration.shape != (7,) or not self.world.is_valid(
            goal_configuration,
            request.attachment,
            request.allowed_contact_pairs,
            request.allowed_gripper_object,
            request,
        ):
            return self._failure(
                PlanningFailureReason.INVALID_GOAL,
                "Joint goal is outside limits or in collision",
                request,
                start_time,
            )
        contacts = self.world.active_contact_pairs(
            np.asarray(request.start_configuration),
            request.attachment,
            request.allowed_contact_pairs,
            request.allowed_gripper_object,
        )
        if contacts:
            return self._failure(
                PlanningFailureReason.INVALID_START,
                "Start configuration is in collision",
                request,
                start_time,
                contacts,
            )
        return self._plan_joint_goal(request, goal_configuration, start_time)

    def _plan_joint_goal(
        self,
        request: MotionPlanRequest,
        goal_configuration: np.ndarray,
        start_time: float,
    ) -> MotionPlanResult:
        """Reuse the existing OMPL validity, simplification, and timing path."""
        start = np.asarray(request.start_configuration, dtype=np.float64)

        try:
            from ompl import base as ob
            from ompl import geometric as og
            from ompl import util as ou
        except ImportError as error:
            raise ImportError(
                "Planned motion requires the motion-planning extra: "
                "pip install -e '.[motion-planning]'"
            ) from error

        if not type(self)._ompl_seeded:
            ou.RNG.setSeed(max(1, int(request.seed)))
            type(self)._ompl_seeded = True
        space = ob.RealVectorStateSpace(7)
        bounds = ob.RealVectorBounds(7)
        for index, (lower, upper) in enumerate(self.world.joint_limits):
            bounds.setLow(index, float(lower))
            bounds.setHigh(index, float(upper))
        space.setBounds(bounds)
        setup = og.SimpleSetup(space)

        world = self.world

        class RequestValidityChecker(ob.StateValidityChecker):
            def __init__(self, space_information: object) -> None:
                super().__init__(space_information)

            def isValid(self, state: object) -> bool:  # noqa: N802
                configuration = np.asarray([state[index] for index in range(7)])
                return world.is_valid(
                    configuration,
                    request.attachment,
                    request.allowed_contact_pairs,
                    request.allowed_gripper_object,
                    request,
                )

        setup.setStateValidityChecker(
            RequestValidityChecker(setup.getSpaceInformation())
        )
        start_state = space.allocState()
        goal_state = space.allocState()
        for index in range(7):
            start_state[index] = float(start[index])
            goal_state[index] = float(goal_configuration[index])
        setup.setStartAndGoalStates(start_state, goal_state)
        planner = og.RRTConnect(setup.getSpaceInformation())
        planner.setRange(self.config.planner_range)
        setup.setPlanner(planner)
        solved = setup.solve(request.time_budget or self.config.planning_time_budget)
        if not solved or not setup.haveExactSolutionPath():
            return self._failure(
                PlanningFailureReason.TIMEOUT,
                f"RRT-Connect did not find an exact solution: {solved}",
                request,
                start_time,
            )
        path = setup.getSolutionPath()
        original_positions = np.asarray(
            [
                [path.getState(row)[column] for column in range(7)]
                for row in range(path.getStateCount())
            ],
            dtype=np.float64,
        )
        setup.simplifySolution()
        simplified_path = setup.getSolutionPath()
        simplified_positions = np.asarray(
            [
                [simplified_path.getState(row)[column] for column in range(7)]
                for row in range(simplified_path.getStateCount())
            ],
            dtype=np.float64,
        )

        def path_is_valid(candidate_positions: np.ndarray) -> bool:
            return all(
                self.world.interpolate_is_valid(
                    first,
                    second,
                    self.config.collision_edge_resolution,
                    request,
                )
                for first, second in zip(
                    candidate_positions[:-1], candidate_positions[1:]
                )
            )

        if path_is_valid(simplified_positions):
            positions = simplified_positions
        elif path_is_valid(original_positions):
            LOGGER.debug("Using unsimplified OMPL path after validation")
            positions = original_positions
        else:
            return self._failure(
                PlanningFailureReason.INVALID_PATH,
                "OMPL returned a path with an invalid interpolated edge",
                request,
                start_time,
            )
        trajectory = self._time_parameterize(
            positions,
            request.velocity_scale or self.config.joint_velocity_scale,
        )
        return MotionPlanResult(
            trajectory,
            PlanningDiagnostics(
                True,
                None,
                "exact solution",
                time.perf_counter() - start_time,
                request.seed,
            ),
        )

    def plan_cartesian(self, request: MotionPlanRequest) -> MotionPlanResult:
        """Solve sequential IK along a straight Cartesian pose segment."""
        start_time = time.perf_counter()
        start_configuration = np.asarray(request.start_configuration, dtype=np.float64)
        self.world._set_candidate(start_configuration, request.attachment)
        start_pose = PoseGoal(
            self.world.data.site_xpos[self.world.eef_site_id].copy(),
            transform_utils.mat2quat(
                self.world.data.site_xmat[self.world.eef_site_id].reshape(3, 3)
            ),
        )
        distance = np.linalg.norm(request.goal.position - start_pose.position)
        steps = max(1, int(np.ceil(distance / self.config.cartesian_step)))
        rng = np.random.default_rng(request.seed)
        positions = [start_configuration]
        configuration = start_configuration
        for step in range(1, steps + 1):
            fraction = step / steps
            goal = PoseGoal(
                start_pose.position
                + fraction * (request.goal.position - start_pose.position),
                transform_utils.quat_slerp(
                    start_pose.quaternion, request.goal.quaternion, fraction
                ),
            )
            solution = self.world.solve_ik(
                goal,
                configuration,
                self.config,
                rng,
                request.attachment,
                request.allowed_contact_pairs,
                request.allowed_gripper_object,
                restarts=4,
            )
            if solution is None:
                remaining_distance = float(distance * (steps - step + 1) / steps)
                if (
                    not self.world.last_ik_contacts
                    and len(positions) > 1
                    and remaining_distance <= 3.0 * self.config.cartesian_step + 1e-9
                ):
                    trajectory = self._time_parameterize(
                        np.asarray(positions),
                        request.velocity_scale or self.config.joint_velocity_scale,
                    )
                    return MotionPlanResult(
                        trajectory,
                        PlanningDiagnostics(
                            True,
                            None,
                            "constrained solution stopped within Cartesian tolerance",
                            time.perf_counter() - start_time,
                            request.seed,
                        ),
                    )
                return self._failure(
                    PlanningFailureReason.IK_FAILURE,
                    f"Constrained Cartesian IK failed at sample {step}/{steps}; "
                    f"contacts={self.world.last_ik_contacts}",
                    request,
                    start_time,
                )
            if not self.world.interpolate_is_valid(
                configuration,
                solution,
                self.config.collision_edge_resolution,
                request,
            ):
                contacts = self.world.active_contact_pairs(
                    solution,
                    request.attachment,
                    request.allowed_contact_pairs,
                    request.allowed_gripper_object,
                )
                return self._failure(
                    PlanningFailureReason.INVALID_PATH,
                    f"Constrained Cartesian edge {step}/{steps} is in collision; "
                    f"contacts={contacts}",
                    request,
                    start_time,
                    contacts,
                )
            positions.append(solution)
            configuration = solution
        trajectory = self._time_parameterize(
            np.asarray(positions),
            request.velocity_scale or self.config.joint_velocity_scale,
        )
        return MotionPlanResult(
            trajectory,
            PlanningDiagnostics(
                True,
                None,
                "constrained solution",
                time.perf_counter() - start_time,
                request.seed,
            ),
        )

    def _time_parameterize(
        self, positions: np.ndarray, velocity_scale: float
    ) -> JointTrajectory:
        timestep = 1.0 / self.env.config.control_freq
        max_step = PANDA_JOINT_VELOCITY_LIMITS * velocity_scale * timestep
        samples = [positions[0].copy()]
        for start, end in zip(positions[:-1], positions[1:]):
            count = max(1, int(np.ceil(np.max(np.abs(end - start) / max_step))))
            samples.extend(
                start + (end - start) * (index / count) for index in range(1, count + 1)
            )
        return JointTrajectory(np.asarray(samples), timestep)

    @staticmethod
    def _failure(
        reason: PlanningFailureReason,
        message: str,
        request: MotionPlanRequest,
        start_time: float,
        contacts: tuple[tuple[str, str], ...] = (),
    ) -> MotionPlanResult:
        return MotionPlanResult(
            None,
            PlanningDiagnostics(
                False,
                reason,
                message,
                time.perf_counter() - start_time,
                request.seed,
                contacts,
            ),
        )


def _canonical_pair(first: int, second: int) -> tuple[int, int]:
    return (first, second) if first <= second else (second, first)


def _quaternion_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Return the shortest rotation angle between two xyzw quaternions."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    return float(2.0 * np.arccos(np.clip(abs(np.dot(first, second)), 0.0, 1.0)))


def _point_segment_distance(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> float:
    """Return the Euclidean distance from a point to a finite 3D segment."""
    segment = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    squared_length = float(np.dot(segment, segment))
    if squared_length == 0.0:
        return float(np.linalg.norm(np.asarray(point) - start))
    fraction = np.clip(
        np.dot(np.asarray(point) - start, segment) / squared_length, 0.0, 1.0
    )
    projection = np.asarray(start) + fraction * segment
    return float(np.linalg.norm(np.asarray(point) - projection))


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or str(geom_id)
