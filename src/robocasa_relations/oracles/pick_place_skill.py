"""Researcher-facing physical pick-and-place skill for configured scenes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from robocasa.utils.object_utils import check_obj_in_receptacle
from robosuite.utils import transform_utils

from robocasa_relations.example_env import SceneGymEnv
from robocasa_relations.oracles.motion_planner import PoseGoal
from robocasa_relations.oracles.pick_place import (
    PREGRASP_GOAL_TOLERANCE,
    PREGRASP_JOINT_TOLERANCE,
    CommandBoundary,
    FrameRecorder,
    GraspStrategyRegistry,
    MotionConfig,
    MotionPlanningError,
    ObjectEstimate,
    PlannedMotionExecutor,
    TaskOracle,
    TransitionCallback,
    _clearance_center_grasp,
    _get_pregrasp_position,
    _object_category,
    _simulation_env,
    get_object_bounds,
    get_simulator_state,
    is_object_grasped,
    localize_object,
)
from robocasa_relations.task_config import MoveCommand, TaskRelation
from robocasa_relations.utils.scene_config_placement import (
    _get_workspace_violation,
    _rotation_2d,
)

MINIMUM_RELOCATION_DISTANCE = 0.10
MAXIMUM_RANDOM_CANDIDATES = 500
PLACEMENT_GAP = 0.03
RELEASE_RETREAT_CLEARANCE = 0.01
MAXIMUM_RELEASE_DISPLACEMENT = 0.01
SHORT_OBJECT_HEIGHT = 0.08
SHORT_OBJECT_GRASP_FRACTION = 0.25
PLANNED_GRASP_RAISE = 0.015


@dataclass(frozen=True)
class RimGraspPose:
    """Object-frame rim candidate resolved from an object's live bounding box."""

    edge_sign: int
    edge_inset: float
    top_inset: float


def _rim_pose_pair(edge_inset: float, top_inset: float) -> tuple[RimGraspPose, ...]:
    return (
        RimGraspPose(-1, edge_inset, top_inset),
        RimGraspPose(1, edge_inset, top_inset),
    )


RIM_GRASP_POSES: dict[str, tuple[RimGraspPose, ...]] = {
    "basket": _rim_pose_pair(0.03, 0.08),
    "bowl": _rim_pose_pair(0.015, 0.045),
    "tupperware": _rim_pose_pair(0.005, 0.045),
}


class SkillFailureStage(str, Enum):
    """Stage at which a skill call could not complete."""

    PRECONDITION = "precondition"
    LOCALIZATION = "localization"
    GRASP = "grasp"
    PLANNING = "planning"
    EXECUTION = "execution"
    POSTCONDITION = "postcondition"


@dataclass(frozen=True)
class PickPlaceFailure:
    """A failure that a high-level planner can inspect and report."""

    stage: SkillFailureStage
    reason: str
    diagnostics: Any = None


@dataclass(frozen=True)
class PickPlaceOutcome:
    """Result of one physically executed pick-and-place request."""

    success: bool
    command_index: int
    executed_steps: int
    simulator_state: np.ndarray
    boundary: CommandBoundary | None = None
    failure: PickPlaceFailure | None = None
    destination_xy: tuple[float, float] | None = None
    grasp_local: tuple[float, float, float] | None = None
    release_clearance: float | None = None


class PickPlaceExecutionError(RuntimeError):
    """Adapt a failed skill outcome to existing collector failure logging."""

    def __init__(self, outcome: PickPlaceOutcome) -> None:
        """Store the structured outcome of a failed request."""
        assert outcome.failure is not None
        super().__init__(
            f"command {outcome.command_index} {outcome.failure.stage.value}: "
            f"{outcome.failure.reason}"
        )
        self.outcome = outcome

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible failure context."""
        assert self.outcome.failure is not None
        diagnostics = self.outcome.failure.diagnostics
        if hasattr(diagnostics, "to_dict"):
            diagnostics = diagnostics.to_dict()
        return {
            "command_index": self.outcome.command_index,
            "stage": self.outcome.failure.stage.value,
            "reason": self.outcome.failure.reason,
            "diagnostics": diagnostics,
            "executed_steps": self.outcome.executed_steps,
        }


class CanonicalGraspRegistry(GraspStrategyRegistry):
    """Resolve object-frame grasps with deterministic rim choices."""

    def __init__(self) -> None:
        """Prepare the resolved grasp for outcome reporting."""
        super().__init__()
        self.last_local: tuple[float, float, float] | None = None

    def get_grasp_point(
        self, env: SceneGymEnv, object_name: str, estimate: ObjectEstimate
    ) -> np.ndarray:
        """Transform a category grasp from the object's live body frame."""
        simulation_env = _simulation_env(env)
        obj = simulation_env.objects[object_name]
        body_id = simulation_env.obj_body_id[object_name]
        position = np.asarray(simulation_env.sim.data.body_xpos[body_id])
        quaternion = transform_utils.convert_quat(
            simulation_env.sim.data.body_xquat[body_id], to="xyzw"
        )
        rotation = transform_utils.quat2mat(quaternion)
        local_bounds = np.asarray(obj.get_bbox_points())
        minimum = local_bounds.min(axis=0)
        maximum = local_bounds.max(axis=0)
        local_point = (minimum + maximum) / 2
        category = _object_category(env, object_name)

        if category in RIM_GRASP_POSES:
            eef_key = f"{env.robots[0].robot_model.naming_prefix}eef_quat"
            eef_rotation = transform_utils.quat2mat(env._last_observation[eef_key])
            closing_axis_world = eef_rotation[:2, 1]
            local_axis = int(np.argmax(np.abs(rotation[:2, :2].T @ closing_axis_world)))
            candidates: list[np.ndarray] = []
            for pose in RIM_GRASP_POSES[category]:
                candidate = local_point.copy()
                candidate[local_axis] = (
                    minimum[local_axis] + pose.edge_inset
                    if pose.edge_sign < 0
                    else maximum[local_axis] - pose.edge_inset
                )
                candidate[2] = maximum[2] - pose.top_inset
                candidates.append(candidate)
            robot_position, _ = env.robots[
                0
            ].composite_controller.get_controller_base_pose("right")
            world_edges = [(position + rotation @ point)[:2] for point in candidates]
            robot_distances = [
                np.linalg.norm(edge - robot_position[:2]) for edge in world_edges
            ]
            selected_edge = int(np.argmin(robot_distances))
            if category == "tupperware":
                obstacles = [
                    get_object_bounds(env, name)[:, :2]
                    for name in simulation_env.objects
                    if name != object_name
                    and not check_obj_in_receptacle(simulation_env, name, object_name)
                ]
                if obstacles:
                    clearances = [
                        min(
                            np.linalg.norm(
                                np.maximum(
                                    np.maximum(bounds[0] - edge, edge - bounds[1]),
                                    0.0,
                                )
                            )
                            for bounds in obstacles
                        )
                        for edge in world_edges
                    ]
                    selected_edge = int(np.argmax(clearances))
            local_point = candidates[selected_edge]
        elif category in {
            "can",
            "jam",
            "avocado",
            "lemon",
            "mango",
            "sponge",
            "bagel",
        }:
            local_point[2] -= 0.015
        else:
            clearance_point = _clearance_center_grasp(env, object_name, estimate)
            local_point = rotation.T @ (clearance_point - position)
        height = maximum[2] - minimum[2]
        if category not in RIM_GRASP_POSES and height <= SHORT_OBJECT_HEIGHT:
            # The planned executor adds PLANNED_GRASP_RAISE above this point and the
            # finger pads sit above the grip site, so a centered target closes the
            # pads over the top of short produce. Aim low on the body instead.
            local_point[2] = (
                minimum[2] + SHORT_OBJECT_GRASP_FRACTION * height - PLANNED_GRASP_RAISE
            )

        self.last_local = tuple(float(value) for value in local_point)
        return position + rotation @ local_point


class PickPlaceSkill:
    """Execute semantic pick-and-place goals without task-command plumbing."""

    def __init__(
        self,
        env: SceneGymEnv,
        observation: Mapping[str, np.ndarray],
        *,
        detection_cameras: tuple[str, ...] | None = None,
        seed: int = 1,
        motion_config: MotionConfig | None = None,
        recorder: FrameRecorder | None = None,
        transition_callback: TransitionCallback | None = None,
        motion_executor: PlannedMotionExecutor | None = None,
    ) -> None:
        """Bind a reset scene, planned executor, and deterministic goal sampler."""
        self.env = env
        self.observation = observation
        self.rng = np.random.default_rng(seed)
        self.next_command_index = 0
        self._last_random_destination: tuple[float, float] | None = None
        self.grasps = CanonicalGraspRegistry()
        config = motion_config or MotionConfig()
        motion = motion_executor or PlannedMotionExecutor(
            env,
            recorder,
            config,
            transition_callback=transition_callback,
            seed=seed,
        )
        cameras = detection_cameras or env.config.cameras.names[:2]
        self.oracle = TaskOracle(
            env,
            cameras,
            motion_config=config,
            grasp_registry=self.grasps,
            motion_executor=motion,
        )

    @property
    def motion(self) -> PlannedMotionExecutor:
        """Return the shared physical executor and its episode metrics."""
        motion = self.oracle.motion
        assert isinstance(motion, PlannedMotionExecutor)
        return motion

    def pick_and_place(
        self,
        source_object: str,
        relation: TaskRelation | str | None = None,
        target_object: str | None = None,
    ) -> tuple[Mapping[str, np.ndarray], PickPlaceOutcome]:
        """Execute a named relation or a random relocation on the main support."""
        command_index = self.next_command_index
        self.next_command_index += 1
        self.grasps.last_local = None
        self._last_random_destination = None
        start_steps = self.motion.metrics.control_steps
        start_releases = len(self.motion.metrics.release_clearances)
        destination_xy: tuple[float, float] | None = None
        boundary: CommandBoundary | None = None
        failure: PickPlaceFailure | None = None

        try:
            if source_object not in self.env.objects:
                raise ValueError(f"Unknown source object: {source_object}")
            if relation is None:
                if target_object not in (None, "random"):
                    raise ValueError(
                        "A missing relation requires target_object=None or 'random'"
                    )
                self.observation, boundary, destination_xy = self._relocate_randomly(
                    source_object, command_index
                )
            else:
                if target_object is None or target_object == "random":
                    raise ValueError(
                        "A named relation requires a configured target object"
                    )
                if target_object not in self.env.objects:
                    raise ValueError(f"Unknown target object: {target_object}")
                if source_object == target_object:
                    raise ValueError("Source and target must differ")
                try:
                    parsed_relation = TaskRelation(relation)
                except ValueError as error:
                    raise ValueError(f"Unsupported relation: {relation}") from error
                command = MoveCommand(source_object, parsed_relation, target_object)
                self.observation, boundary = self.oracle.execute_command(
                    self.observation, command, command_index
                )
        except ValueError as error:
            failure = PickPlaceFailure(SkillFailureStage.PRECONDITION, str(error))
        except MotionPlanningError as error:
            failure = PickPlaceFailure(
                SkillFailureStage.PLANNING, str(error), error.to_dict()
            )
        except RuntimeError as error:
            message = str(error)
            if "not visible" in message or "Could not localize" in message:
                stage = SkillFailureStage.LOCALIZATION
            elif "grasp" in message.lower():
                stage = SkillFailureStage.GRASP
            elif "Postcondition" in message or "lost payload" in message:
                stage = SkillFailureStage.POSTCONDITION
            else:
                stage = SkillFailureStage.EXECUTION
            failure = PickPlaceFailure(stage, message)

        if failure is not None:
            self.observation = self.env._last_observation
        release_clearance = (
            self.motion.metrics.release_clearances[-1]
            if len(self.motion.metrics.release_clearances) > start_releases
            else None
        )
        outcome = PickPlaceOutcome(
            success=failure is None,
            command_index=command_index,
            executed_steps=self.motion.metrics.control_steps - start_steps,
            simulator_state=get_simulator_state(self.env),
            boundary=boundary,
            failure=failure,
            destination_xy=destination_xy or self._last_random_destination,
            grasp_local=self.grasps.last_local,
            release_clearance=release_clearance,
        )
        return self.observation, outcome

    def _sample_counter_destination(self, source_object: str) -> np.ndarray:
        """Choose an object-clear pose on the configured support fixture."""
        simulation_env = _simulation_env(self.env)
        workspace = simulation_env._get_placement_workspace()
        if workspace is None:
            raise ValueError("Random placement requires a configured scene workspace")
        body_id = simulation_env.obj_body_id[source_object]
        body_position = np.asarray(simulation_env.sim.data.body_xpos[body_id])
        body_quaternion = np.asarray(simulation_env.sim.data.body_xquat[body_id])
        quaternion_xyzw = transform_utils.convert_quat(body_quaternion, to="xyzw")
        obj = simulation_env.objects[source_object]
        source_bounds = get_object_bounds(self.env, source_object)
        bottom_offset = source_bounds[0, 2] - body_position[2]
        other_bounds = {
            name: get_object_bounds(self.env, name)
            for name in simulation_env.objects
            if name != source_object
        }
        rotation = _rotation_2d(workspace.robot_yaw)
        for _ in range(MAXIMUM_RANDOM_CANDIDATES):
            local_xy = np.asarray(
                [
                    self.rng.uniform(*workspace.forward_range),
                    self.rng.uniform(*workspace.lateral_range),
                ]
            )
            world_xy = workspace.robot_position[:2] + rotation @ local_xy
            if (
                np.linalg.norm(world_xy - body_position[:2])
                < MINIMUM_RELOCATION_DISTANCE
            ):
                continue
            candidate = np.asarray(
                [world_xy[0], world_xy[1], workspace.support_z - bottom_offset]
            )
            if _get_workspace_violation(obj, candidate, body_quaternion, workspace):
                continue
            points = np.asarray(
                obj.get_bbox_points(trans=candidate, rot=quaternion_xyzw)
            )
            bounds = np.stack((points.min(axis=0), points.max(axis=0)))
            if any(
                np.all(bounds[0, :2] - PLACEMENT_GAP < other[1, :2])
                and np.all(other[0, :2] - PLACEMENT_GAP < bounds[1, :2])
                for other in other_bounds.values()
            ):
                continue
            self._last_random_destination = (float(world_xy[0]), float(world_xy[1]))
            return candidate
        raise RuntimeError(f"No clear random counter destination for '{source_object}'")

    def _relocate_randomly(
        self, source_object: str, command_index: int
    ) -> tuple[Mapping[str, np.ndarray], CommandBoundary, tuple[float, float]]:
        """Run the planned phases toward a sampled support-surface pose."""
        motion = self.motion
        oracle = self.oracle
        initial_center = get_object_bounds(self.env, source_object).mean(axis=0)
        destination = self._sample_counter_destination(source_object)
        simulation_env = _simulation_env(self.env)
        body_id = simulation_env.obj_body_id[source_object]
        initial_body_position = np.asarray(
            simulation_env.sim.data.body_xpos[body_id]
        ).copy()
        source = localize_object(
            oracle.detector,
            self.observation,
            oracle.calibration,
            oracle.detection_cameras,
            source_object,
        )
        grasp = self.grasps.get_grasp_point(self.env, source_object, source)
        grasp[2] += 0.015
        source_bounds = get_object_bounds(self.env, source_object)
        source_reference_xy = (
            source_bounds.mean(axis=0)[:2].copy()
            if _object_category(self.env, source_object) == "can"
            else None
        )
        clearance = motion.planner_config.release_clearance
        drop = np.asarray(
            [
                destination[0] + grasp[0] - initial_body_position[0],
                destination[1] + grasp[1] - initial_body_position[1],
                destination[2] + grasp[2] - initial_body_position[2] + clearance,
            ]
        )
        pregrasp = _get_pregrasp_position(
            grasp, source_bounds, motion.planner_config.pregrasp_offset
        )
        orientation = motion.reference_orientation.copy()
        context = {
            "command_index": command_index,
            "command_text": f"move({source_object}, random, counter)",
        }
        observation = motion.move_to_pose(
            self.observation,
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
            PoseGoal(grasp, orientation),
            False,
            "collision-aware grasp approach",
            cartesian=True,
            allowed_gripper_object=source_object,
            source_reference_xy=source_reference_xy,
            **context,
        )
        observation = motion.hold_gripper(
            observation, True, "close gripper", object_name=source_object, **context
        )
        if not is_object_grasped(self.env, source_object):
            raise RuntimeError(f"Failed to grasp '{source_object}'")
        attachment = motion.planner.world.make_attachment(
            (source_object, *oracle._get_payload_names(source_object))
        )
        actual_bounds = get_object_bounds(self.env, source_object)
        actual_grasp_height = (
            float(observation[motion.eef_position_key][2]) - actual_bounds[0, 2]
        )
        workspace = _simulation_env(self.env)._get_placement_workspace()
        assert workspace is not None
        drop[2] = workspace.support_z + clearance + actual_grasp_height
        compound = oracle._get_compound_bounds(attachment.object_names)
        transit_height = oracle._get_transport_height(
            grasp[:2], drop[:2], compound, actual_grasp_height, attachment.object_names
        )
        lift = grasp.copy()
        lift[2] = transit_height
        preplace = drop.copy()
        preplace[2] = max(
            drop[2] + motion.planner_config.pregrasp_offset, transit_height
        )
        contacts = motion.planner.world.initial_attachment_contacts(attachment)
        motion.metrics.grasp_to_lift_steps.append(1)
        observation = motion.move_to_pose(
            observation,
            PoseGoal(lift, orientation),
            True,
            "constrained lift",
            cartesian=True,
            attachment=attachment,
            allowed_contact_pairs=contacts,
            allowed_gripper_object=source_object,
            loaded=True,
            **context,
        )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(preplace, orientation),
            True,
            "planned transport",
            cartesian=True,
            attachment=attachment,
            allowed_gripper_object=source_object,
            loaded=True,
            **context,
        )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(drop, orientation),
            True,
            "constrained placement",
            cartesian=True,
            attachment=attachment,
            allowed_gripper_object=source_object,
            loaded=True,
            allow_early_release=True,
            **context,
        )
        motion.metrics.release_clearances.append(clearance)
        observation = motion.hold_gripper(
            observation, False, "open gripper", object_name=source_object, **context
        )
        observation = motion.settle(observation, "settle placement", **context)
        settled_center = get_object_bounds(self.env, source_object).mean(axis=0)
        retreat = preplace.copy()
        retreat[2] = max(
            retreat[2],
            drop[2]
            + compound[1, 2]
            - compound[0, 2]
            - actual_grasp_height
            + RELEASE_RETREAT_CLEARANCE,
        )
        observation = motion.move_to_pose(
            observation,
            PoseGoal(retreat, orientation),
            False,
            "constrained retreat",
            cartesian=True,
            allowed_gripper_object=source_object,
            **context,
        )
        final_bounds = get_object_bounds(self.env, source_object)
        final_center = final_bounds.mean(axis=0)
        if np.linalg.norm(final_center - settled_center) > MAXIMUM_RELEASE_DISPLACEMENT:
            raise RuntimeError(
                "Postcondition failed: released object moved during retreat"
            )
        if (
            np.linalg.norm(final_center[:2] - initial_center[:2])
            < MINIMUM_RELOCATION_DISTANCE
        ):
            raise RuntimeError("Postcondition failed: object did not move far enough")
        if (
            abs(final_bounds[0, 2] - workspace.support_z)
            > oracle.config.relation_tolerance
        ):
            raise RuntimeError(
                "Postcondition failed: object is not on the main support"
            )
        final_body_position = np.asarray(simulation_env.sim.data.body_xpos[body_id])
        final_body_quaternion = np.asarray(simulation_env.sim.data.body_xquat[body_id])
        if _get_workspace_violation(
            simulation_env.objects[source_object],
            final_body_position,
            final_body_quaternion,
            workspace,
        ):
            raise RuntimeError("Postcondition failed: object left the main workspace")
        boundary = CommandBoundary(
            command_index=command_index,
            command_text=context["command_text"],
            simulator_state=get_simulator_state(self.env),
        )
        return observation, boundary, (float(destination[0]), float(destination[1]))
