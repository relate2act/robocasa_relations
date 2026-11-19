"""Unit tests for reusable pick-place oracle components."""

from types import SimpleNamespace

import numpy as np
import pytest

from robocasa_relations.oracles import pick_place
from robocasa_relations.oracles.motion_planner import (
    JointTrajectory,
    MotionPlanResult,
    PlannerConfig,
    PlanningDiagnostics,
    PlanningFailureReason,
    PoseGoal,
)
from robocasa_relations.oracles.pick_place import (
    GraspStrategyRegistry,
    MotionConfig,
    MotionExecutor,
    MotionMetrics,
    ObjectEstimate,
    PlannedMotionExecutor,
    TaskOracle,
    get_reach_check_workspace,
    verify_relation,
)
from robocasa_relations.scene_config import WorkspaceConfig, load_scene_config


class FakeController:
    """Minimal base-frame delta controller."""

    input_type = "delta"
    input_ref_frame = "base"
    control_dim = 6
    output_min = np.full(6, -0.1)
    output_max = np.full(6, 0.1)


class FakeCompositeController:
    """Provide the controller and identity robot base pose."""

    def get_controller(self, arm_name: str) -> FakeController:
        assert arm_name == "right"
        return FakeController()

    def get_controller_base_pose(self, arm_name: str) -> tuple[np.ndarray, np.ndarray]:
        assert arm_name == "right"
        return np.zeros(3), np.eye(3)


class FakeRobot:
    """Create a compact action vector from controller parts."""

    robot_model = SimpleNamespace(naming_prefix="robot0_")
    composite_controller = FakeCompositeController()

    def create_action_vector(self, action_parts: dict[str, object]) -> np.ndarray:
        arm = np.asarray(action_parts["right"])
        gripper = np.asarray(action_parts["right_gripper"])
        return np.concatenate((arm, gripper))


class FakeState:
    """State object matching robosuite's flatten API."""

    def __init__(self, value: float) -> None:
        self.value = value

    def flatten(self) -> np.ndarray:
        return np.asarray([self.value])


class FakeMotionEnv:
    """Move the fake end effector according to delta actions."""

    def __init__(self) -> None:
        self.robots = [FakeRobot()]
        self.position = np.zeros(3)
        self.gripper_position = np.zeros(2)
        self.step_count = 0
        self.sim = SimpleNamespace(get_state=lambda: FakeState(self.step_count))

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        self.position = self.position + action[:3] * 0.1
        self.gripper_position += action[-1] * 0.01
        self.step_count += 1
        return (
            {
                "robot0_eef_pos": self.position.copy(),
                "robot0_gripper_qpos": self.gripper_position.copy(),
            },
            0.0,
            False,
            False,
            {},
        )


def test_cartesian_fallback_stays_in_retreat_corridor() -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.eef_position_key = "eef_position"
    executor.planner_config = PlannerConfig(max_replans=0)
    executor.config = MotionConfig()
    executor.metrics = MotionMetrics()
    executor.reference_orientation = np.array([0.0, 0.0, 0.0, 1.0])
    executor._seed = 10
    executor._plan_index = 0
    observation = {
        "joint_position": np.zeros(7),
        "eef_position": np.array([0.0, 0.0, 1.0]),
    }
    goal = PoseGoal(np.array([0.0, 0.0, 1.1]), executor.reference_orientation.copy())
    global_requests = []

    def plan_cartesian(request):
        return MotionPlanResult(
            None,
            PlanningDiagnostics(
                False,
                PlanningFailureReason.IK_FAILURE,
                "local branch failed",
                0.0,
                request.seed,
            ),
        )

    def plan(request):
        global_requests.append(request)
        return MotionPlanResult(
            JointTrajectory(np.zeros((2, 7)), 0.05),
            PlanningDiagnostics(True, None, "bounded solution", 0.0, request.seed),
        )

    executor.planner = SimpleNamespace(plan_cartesian=plan_cartesian, plan=plan)
    executor._track_trajectory = lambda *args, **kwargs: observation
    executor.move_to_pose(
        observation,
        goal,
        False,
        "constrained retreat",
        cartesian=True,
        global_fallback=True,
    )

    request = global_requests[0]
    assert np.isclose(
        request.max_eef_height, 1.1 + PlannerConfig().global_height_margin
    )
    np.testing.assert_allclose(request.corridor_start, observation["eef_position"])
    assert request.corridor_radius == PlannerConfig().global_corridor_radius


def test_pregrasp_replans_when_cartesian_path_stops_short() -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.eef_position_key = "eef_position"
    executor.planner_config = PlannerConfig(max_replans=1)
    executor.config = MotionConfig()
    executor.metrics = MotionMetrics()
    executor.reference_orientation = np.array([0.0, 0.0, 0.0, 1.0])
    executor._seed = 10
    executor._plan_index = 0
    calls: list[str] = []
    observation = {
        "joint_position": np.zeros(7),
        "eef_position": np.array([0.0, 0.0, 0.9]),
    }
    result = MotionPlanResult(
        JointTrajectory(np.zeros((2, 7)), 0.05),
        PlanningDiagnostics(True, None, "partial route", 0.0, 10),
    )

    def plan_cartesian(request):
        calls.append("cartesian")
        return result

    def plan(request):
        calls.append("global")
        return result

    def track(*args, **kwargs):
        return {
            "joint_position": np.zeros(7),
            "eef_position": np.array([0.0, 0.0, 0.97 if len(calls) == 1 else 1.0]),
        }

    executor.planner = SimpleNamespace(plan_cartesian=plan_cartesian, plan=plan)
    executor._track_trajectory = track
    goal = PoseGoal(np.array([0.0, 0.0, 1.0]), executor.reference_orientation)

    final_observation = executor.move_to_pose(
        observation,
        goal,
        False,
        "plan approach to pre-grasp",
        cartesian=True,
        global_fallback=True,
        goal_tolerance=0.015,
    )

    assert calls == ["cartesian", "global"]
    assert executor.metrics.replan_count == 1
    np.testing.assert_allclose(final_observation["eef_position"], goal.position)


def test_pregrasp_rejects_can_motion_before_gripper_closes(monkeypatch) -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.eef_quaternion_key = "eef_quaternion"
    executor.planner_config = PlannerConfig()
    executor.metrics = MotionMetrics()
    executor.env = SimpleNamespace()
    executor._create_joint_action = lambda target, current, closed: np.zeros(1)
    executor._step = lambda *args: {
        "joint_position": np.ones(7),
        "eef_quaternion": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, name: np.array([[0.0055, 0.0, 0.0], [0.0065, 0.0, 0.1]]),
    )

    with pytest.raises(
        pick_place.MotionPlanningError,
        match="open gripper displaced 'can'",
    ):
        executor._track_trajectory(
            {"joint_position": np.zeros(7)},
            np.stack((np.zeros(7), np.ones(7))),
            PoseGoal(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
            False,
            "collision-aware grasp approach",
            None,
            frozenset(),
            "can",
            0,
            "move(can, in, basket)",
            source_reference_xy=np.zeros(2),
        )


def test_motion_executor_emits_aligned_pre_and_next_states() -> None:
    env = FakeMotionEnv()
    transitions = []
    executor = MotionExecutor(
        env,
        config=MotionConfig(max_waypoint_steps=2),
        transition_callback=transitions.append,
    )

    result = executor.move_to_position(
        {"robot0_eef_pos": np.zeros(3)},
        np.asarray([0.05, 0.0, 0.0]),
        gripper_closed=False,
        stage="test waypoint",
        command_index=2,
        command_text="move(can, in, basket)",
    )

    np.testing.assert_allclose(result["robot0_eef_pos"], [0.05, 0.0, 0.0])
    assert len(transitions) == 1
    np.testing.assert_allclose(transitions[0].simulator_state, [0.0])
    np.testing.assert_allclose(transitions[0].next_simulator_state, [1.0])
    assert transitions[0].command_index == 2
    assert transitions[0].stage == "test waypoint"


def test_gripper_stops_as_soon_as_grasp_is_observed(monkeypatch) -> None:
    env = FakeMotionEnv()
    executor = MotionExecutor(env, config=MotionConfig(gripper_max_steps=30))
    monkeypatch.setattr(
        pick_place,
        "is_object_grasped",
        lambda current_env, object_name: current_env.step_count >= 3,
    )

    executor.hold_gripper(
        {
            "robot0_eef_pos": np.zeros(3),
            "robot0_gripper_qpos": np.zeros(2),
        },
        closed=True,
        stage="close gripper",
        object_name="can",
    )

    assert env.step_count == 5


def test_gripper_stops_as_soon_as_release_is_observed(monkeypatch) -> None:
    env = FakeMotionEnv()
    executor = MotionExecutor(env, config=MotionConfig(gripper_max_steps=30))
    monkeypatch.setattr(pick_place, "is_object_grasped", lambda env, name: False)

    executor.hold_gripper(
        {
            "robot0_eef_pos": np.zeros(3),
            "robot0_gripper_qpos": np.zeros(2),
        },
        closed=False,
        stage="open gripper",
        object_name="can",
    )

    assert env.step_count == 5


def test_planned_hold_records_open_gripper_actions_for_current_command() -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    calls: list[tuple[int, str, bool]] = []

    def create_action(target, current, closed):
        assert np.array_equal(target, current)
        return np.zeros(1) if not closed else np.ones(1)

    def step(observation, action, stage, command_index, command_text):
        assert np.array_equal(action, np.zeros(1))
        assert stage == "pre-instruction hold"
        calls.append((command_index, command_text, bool(action[0])))
        return observation

    executor._create_joint_action = create_action
    executor._step = step
    observation = {"joint_position": np.zeros(7)}

    result = executor.hold_open_gripper(
        observation, 3, command_index=0, command_text="move(can, in, bowl)"
    )

    assert result is observation
    assert calls == [(0, "move(can, in, bowl)", False)] * 3


def test_planned_tracking_tolerates_transient_grasp_contact_loss(monkeypatch) -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.planner_config = SimpleNamespace(joint_tracking_tolerance=0.01)
    executor.planner = SimpleNamespace(
        world=SimpleNamespace(live_disallowed_contacts=lambda *args: ())
    )
    executor.metrics = MotionMetrics()
    executor.env = SimpleNamespace()
    executor.config = MotionConfig(grasp_loss_tolerance_steps=3)
    executor.eef_quaternion_key = "eef_quaternion"
    executor.reference_orientation = np.asarray([0.0, 0.0, 0.0, 1.0])
    executor.observed_reference_orientation = executor.reference_orientation.copy()
    executor._create_joint_action = lambda target, current, closed: np.zeros(1)
    observations = iter(
        {
            "joint_position": np.full(7, position),
            "eef_quaternion": executor.reference_orientation.copy(),
        }
        for position in (0.4, 0.8, 1.0)
    )
    executor._step = lambda *args: next(observations)
    grasp_checks = iter((False, False, True))
    monkeypatch.setattr(
        pick_place,
        "is_object_grasped",
        lambda env, object_name: next(grasp_checks),
    )

    final_observation = executor._track_trajectory(
        {
            "joint_position": np.zeros(7),
            "eef_quaternion": executor.reference_orientation.copy(),
        },
        np.stack((np.zeros(7), np.ones(7))),
        SimpleNamespace(),
        True,
        "planned transport",
        SimpleNamespace(object_names=("avocado",)),
        frozenset(),
        None,
        0,
        "move(avocado, in, bowl)",
    )

    np.testing.assert_allclose(final_observation["joint_position"], np.ones(7))


def test_planned_placement_allows_object_to_settle_before_release(
    monkeypatch,
) -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.planner_config = SimpleNamespace(joint_tracking_tolerance=0.01)
    executor.planner = SimpleNamespace(
        world=SimpleNamespace(live_disallowed_contacts=lambda *args: ())
    )
    executor.metrics = MotionMetrics()
    executor.env = SimpleNamespace()
    executor.config = MotionConfig(grasp_loss_tolerance_steps=1)
    executor.eef_quaternion_key = "eef_quaternion"
    executor.reference_orientation = np.asarray([0.0, 0.0, 0.0, 1.0])
    executor.observed_reference_orientation = executor.reference_orientation.copy()
    executor._create_joint_action = lambda target, current, closed: np.zeros(1)
    observations = iter(
        {
            "joint_position": np.full(7, position),
            "eef_quaternion": executor.reference_orientation.copy(),
        }
        for position in (0.5, 1.0)
    )
    executor._step = lambda *args: next(observations)
    monkeypatch.setattr(
        pick_place,
        "is_object_grasped",
        lambda env, object_name: False,
    )

    final_observation = executor._track_trajectory(
        {
            "joint_position": np.zeros(7),
            "eef_quaternion": executor.reference_orientation.copy(),
        },
        np.stack((np.zeros(7), np.ones(7))),
        SimpleNamespace(),
        True,
        "constrained placement",
        SimpleNamespace(object_names=("jam",)),
        frozenset(),
        None,
        0,
        "move(jam, in_front_of, tray)",
        allow_early_release=True,
    )

    np.testing.assert_allclose(final_observation["joint_position"], np.ones(7))


def test_directional_relation_requires_separation_and_orthogonal_overlap(
    monkeypatch,
) -> None:
    bounds = {
        "source": np.asarray([[0.0, 0.2, 0.0], [0.2, 0.8, 0.2]]),
        "target": np.asarray([[0.5, 0.0, 0.0], [0.8, 1.0, 0.2]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )

    env = SimpleNamespace(robot_yaw_at_start=np.pi)

    # A robot facing world -x sees the world-axis left_of as "behind".
    assert verify_relation(env, "source", "behind", "target")
    bounds["source"] = np.asarray([[0.0, 1.2, 0.0], [0.2, 1.4, 0.2]])
    assert not verify_relation(env, "source", "behind", "target")


def test_on_relation_uses_receptacle_contact_and_distance(monkeypatch) -> None:
    simulation_env = SimpleNamespace()
    env = SimpleNamespace(env=simulation_env)
    monkeypatch.setattr(
        pick_place,
        "check_obj_in_receptacle",
        lambda simulation_env, source, target: True,
    )

    assert verify_relation(env, "source", "on", "target")
    monkeypatch.setattr(
        pick_place,
        "check_obj_in_receptacle",
        lambda simulation_env, source, target: False,
    )
    assert not verify_relation(env, "source", "on", "target")


def test_basket_grasp_selects_rim_edge_for_wall_pinching(monkeypatch) -> None:
    env = SimpleNamespace(
        config=load_scene_config("expanded_example_scene"),
        robots=[FakeRobot()],
        objects={},
        _last_observation={"robot0_eef_quat": np.asarray([0.0, 1.0, 0.0, 0.0])},
    )
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, name: np.asarray([[-1.0, -2.0, 0.0], [1.0, 2.0, 0.5]]),
    )
    estimate = ObjectEstimate("basket", np.zeros(3), ())

    point = GraspStrategyRegistry().get_grasp_point(env, "basket", estimate)

    np.testing.assert_allclose(point, [0.0, -1.97, 0.42])


def test_planned_center_grasp_offsets_below_center(monkeypatch) -> None:
    env = SimpleNamespace(config=load_scene_config("weighing_scale_scene"))
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, name: np.asarray([[-0.1, -0.1, 0.0], [0.1, 0.1, 0.2]]),
    )
    estimate = ObjectEstimate("sponge", np.zeros(3), ())

    point = GraspStrategyRegistry().get_grasp_point(env, "sponge", estimate)

    np.testing.assert_allclose(point, [0.0, 0.0, 0.085])


def test_ketchup_grasp_targets_lower_jar_body(monkeypatch) -> None:
    env = SimpleNamespace()
    monkeypatch.setattr(
        pick_place,
        "_object_category",
        lambda _env, _name: "ketchup",
    )
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda _env, _name: np.asarray([[-0.1, -0.1, 0.0], [0.1, 0.1, 0.2]]),
    )

    point = GraspStrategyRegistry().get_grasp_point(
        env, "ketchup", ObjectEstimate("ketchup", np.zeros(3), ())
    )

    np.testing.assert_allclose(point, [0.0, 0.0, 0.065])


def test_canned_food_grasp_uses_tall_can_height(monkeypatch) -> None:
    env = SimpleNamespace()
    monkeypatch.setattr(
        pick_place,
        "_object_category",
        lambda _env, _name: "canned_food",
    )
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda _env, _name: np.asarray([[-0.1, -0.1, 0.0], [0.1, 0.1, 0.2]]),
    )

    point = GraspStrategyRegistry().get_grasp_point(
        env, "canned_food", ObjectEstimate("canned_food", np.zeros(3), ())
    )

    np.testing.assert_allclose(point, [0.0, 0.0, 0.125])


def test_directional_drop_target_clears_target_and_preserves_grasp_offset(
    monkeypatch,
) -> None:
    bounds = {
        "source": np.asarray([[-0.1, -0.2, 0.0], [0.1, 0.2, 0.4]]),
        "target": np.asarray([[0.8, 0.8, 0.0], [1.2, 1.2, 0.4]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    monkeypatch.setattr(
        pick_place,
        "_object_category",
        lambda env, name: "basket" if name == "target" else "can",
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        objects={"source": object(), "target": object()},
        robot_yaw_at_start=np.pi,
        config=SimpleNamespace(workspace=None),
    )
    oracle.config = MotionConfig(directional_clearance=0.05, placement_clearance=0.02)
    target = ObjectEstimate("target", np.asarray([1.0, 1.0, 0.4]), ())

    drop = oracle._get_drop_position(
        "source",
        np.asarray([0.05, 0.0, 0.3]),
        "target",
        target,
        "in_front_of",
    )

    # Basket side placements use the nearest depth that still overlaps the basket.
    np.testing.assert_allclose(drop, [1.43, 0.62, 0.32])


def test_bowl_drop_shifts_away_from_nearby_obstacle(monkeypatch) -> None:
    bounds = {
        "bowl": np.asarray([[-0.13, -0.13, 0.0], [0.13, 0.13, 0.08]]),
        "bagel": np.asarray([[0.95, 0.95, 0.0], [1.05, 1.05, 0.04]]),
        "boxed_drink": np.asarray([[0.60, 0.84, 0.0], [0.85, 0.96, 0.2]]),
    }
    monkeypatch.setattr(
        pick_place, "get_object_bounds", lambda env, object_name: bounds[object_name]
    )
    monkeypatch.setattr(pick_place, "_object_category", lambda env, name: "bowl")
    monkeypatch.setattr(pick_place, "check_obj_in_receptacle", lambda *args: False)
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        env=SimpleNamespace(objects={name: object() for name in bounds}),
        robot_yaw_at_start=np.pi,
        config=SimpleNamespace(workspace=None),
    )
    oracle.config = MotionConfig()

    drop = oracle._get_drop_position(
        "bowl",
        np.asarray([0.0, 0.0, 0.05]),
        "bagel",
        ObjectEstimate("bagel", np.asarray([1.0, 1.0, 0.04]), ()),
        "behind",
    )

    assert drop[1] > 1.0


def test_pregrasp_position_clears_tall_object() -> None:
    grasp = np.asarray([1.0, 2.0, 1.05])
    bounds = np.asarray([[0.9, 1.9, 0.92], [1.1, 2.1, 1.10]])

    pregrasp = pick_place._get_pregrasp_position(grasp, bounds, 0.05)

    np.testing.assert_allclose(pregrasp, [1.0, 2.0, 1.12])


def test_quaternion_distance_uses_shortest_rotation() -> None:
    identity = np.asarray([0.0, 0.0, 0.0, 1.0])
    angle = np.deg2rad(20.0)
    yaw = np.asarray([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])

    assert pick_place._quaternion_distance(identity, -identity) == 0.0
    assert np.isclose(pick_place._quaternion_distance(identity, yaw), angle)


def test_segment_intersection_uses_swept_corridor() -> None:
    start = np.asarray([0.0, 0.0])
    end = np.asarray([1.0, 0.0])

    assert pick_place._segment_intersects_bounds(
        start, end, np.asarray([[0.4, -0.1], [0.6, 0.1]])
    )
    assert not pick_place._segment_intersects_bounds(
        start, end, np.asarray([[0.4, 0.2], [0.6, 0.3]])
    )


def test_transport_height_only_clears_obstacles_on_route(monkeypatch) -> None:
    bounds = {
        "source": np.asarray([[-0.05, -0.05, 0.90], [0.05, 0.05, 0.96]]),
        "on_route": np.asarray([[0.45, -0.02, 0.90], [0.55, 0.02, 0.99]]),
        "off_route": np.asarray([[0.45, 0.30, 0.90], [0.55, 0.40, 1.20]]),
        "target": np.asarray([[0.95, -0.05, 0.90], [1.05, 0.05, 0.96]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        env=SimpleNamespace(objects={name: object() for name in bounds})
    )

    height = oracle._get_transport_height(
        np.asarray([0.0, 0.0]),
        np.asarray([1.0, 0.0]),
        bounds["source"],
        grasp_height=0.03,
        carried_object_names=("source",),
    )

    assert np.isclose(height, 0.99 + pick_place.TRANSPORT_OBJECT_CLEARANCE + 0.03)


def test_transport_height_skips_payload_and_accounts_for_offset_grasp(
    monkeypatch,
) -> None:
    bounds = {
        "basket": np.asarray([[-0.20, -0.05, 0.90], [0.02, 0.05, 0.96]]),
        "payload": np.asarray([[-0.10, -0.02, 0.92], [-0.04, 0.02, 1.08]]),
        "obstacle": np.asarray([[0.45, -0.04, 0.90], [0.50, 0.04, 1.00]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        env=SimpleNamespace(objects={name: object() for name in bounds})
    )

    height = oracle._get_transport_height(
        np.asarray([0.0, 0.0]),
        np.asarray([1.0, 0.0]),
        np.asarray([[-0.20, -0.05, 0.90], [0.02, 0.05, 1.08]]),
        grasp_height=0.03,
        carried_object_names=("basket", "payload"),
    )

    assert np.isclose(height, 1.00 + pick_place.TRANSPORT_OBJECT_CLEARANCE + 0.03)


def test_transport_corner_avoids_tall_center_obstacle(monkeypatch) -> None:
    bounds = {
        "obstacle": np.asarray([[0.4, 0.4, 0.9], [0.6, 0.6, 1.1]]),
        "payload": np.asarray([[-0.02, -0.02, 0.9], [0.02, 0.02, 1.0]]),
    }
    monkeypatch.setattr(
        pick_place, "get_object_bounds", lambda env, object_name: bounds[object_name]
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        env=SimpleNamespace(objects={name: object() for name in bounds})
    )
    start_xy = np.asarray([0.0, 0.0])
    end_xy = np.asarray([1.0, 1.0])
    direct_height = oracle._get_transport_height(
        start_xy, end_xy, bounds["payload"], 0.05, ("payload",)
    )

    waypoints, route_height = oracle._find_lower_transport_route(
        start_xy, end_xy, bounds["payload"], 0.05, ("payload",)
    )

    assert waypoints
    assert route_height < direct_height
    assert np.allclose(waypoints[0], [0.0, 1.0]) or np.allclose(
        waypoints[0], [1.0, 0.0]
    )


def test_transport_detour_crosses_around_obstacle(monkeypatch) -> None:
    bounds = {
        "obstacle": np.asarray([[-0.2, -0.2, 0.9], [0.2, 0.2, 1.1]]),
        "payload": np.asarray([[-1.02, -0.02, 0.9], [-0.98, 0.02, 1.0]]),
    }
    monkeypatch.setattr(
        pick_place, "get_object_bounds", lambda env, object_name: bounds[object_name]
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        env=SimpleNamespace(objects={name: object() for name in bounds})
    )
    start_xy = np.asarray([-1.0, 0.0])
    end_xy = np.asarray([1.0, 0.0])
    direct_height = oracle._get_transport_height(
        start_xy, end_xy, bounds["payload"], 0.05, ("payload",)
    )

    waypoints, route_height = oracle._find_lower_transport_route(
        start_xy, end_xy, bounds["payload"], 0.05, ("payload",)
    )

    assert len(waypoints) == 2
    assert np.isclose(waypoints[0][1], waypoints[1][1])
    assert abs(waypoints[0][1]) > 0.2
    assert route_height < direct_height


def test_planned_tracking_rejects_intermediate_rotation() -> None:
    executor = PlannedMotionExecutor.__new__(PlannedMotionExecutor)
    executor.joint_position_key = "joint_position"
    executor.eef_quaternion_key = "eef_quaternion"
    executor.reference_orientation = np.asarray([0.0, 0.0, 0.0, 1.0])
    executor.observed_reference_orientation = executor.reference_orientation.copy()
    executor.planner_config = SimpleNamespace(joint_tracking_tolerance=0.01)
    executor.planner = SimpleNamespace(
        world=SimpleNamespace(live_disallowed_contacts=lambda *args: ())
    )
    executor.metrics = MotionMetrics()
    executor.env = SimpleNamespace()
    executor.config = MotionConfig()
    executor._create_joint_action = lambda target, current, closed: np.zeros(1)
    angle = np.deg2rad(21.0)
    rotated = np.asarray([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
    executor._step = lambda *args: {
        "joint_position": np.ones(7),
        "eef_quaternion": rotated,
    }

    with np.testing.assert_raises(pick_place.MotionPlanningError):
        executor._track_trajectory(
            {
                "joint_position": np.zeros(7),
                "eef_quaternion": executor.reference_orientation.copy(),
            },
            np.stack((np.zeros(7), np.ones(7))),
            SimpleNamespace(),
            False,
            "planned approach",
            None,
            frozenset(),
            None,
            0,
            "move(source, left_of, target)",
        )


def test_on_drop_target_places_source_bottom_above_target(monkeypatch) -> None:
    bounds = {
        "source": np.asarray([[-0.1, -0.1, 0.0], [0.1, 0.1, 0.4]]),
        "target": np.asarray([[0.8, 0.8, 0.0], [1.2, 1.2, 0.5]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace()
    oracle.config = MotionConfig(placement_clearance=0.02)
    target = ObjectEstimate("target", np.asarray([1.0, 1.0, 0.5]), ())

    drop = oracle._get_drop_position(
        "source", np.asarray([0.0, 0.0, 0.3]), "target", target, "on"
    )

    np.testing.assert_allclose(drop, [1.0, 1.0, 0.82])


def test_in_drop_target_uses_receptacle_center_and_grasp_offset(monkeypatch) -> None:
    bounds = {
        "source": np.asarray([[-0.1, -0.1, 0.0], [0.1, 0.1, 0.4]]),
        "target": np.asarray([[0.5, 0.8, 0.0], [1.5, 1.2, 0.3]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace()
    oracle.config = MotionConfig(drop_clearance=0.2)
    off_center_detection = ObjectEstimate("target", np.asarray([0.6, 0.9, 0.3]), ())

    drop = oracle._get_drop_position(
        "source",
        np.asarray([0.05, -0.025, 0.3]),
        "target",
        off_center_detection,
        "in",
    )

    np.testing.assert_allclose(drop, [1.05, 0.975, 0.5])


def test_receptacle_slot_avoids_existing_contents(monkeypatch) -> None:
    bounds = {
        "source": np.asarray([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.2]]),
        "target": np.asarray([[0.5, 0.7, 0.0], [1.5, 1.3, 0.3]]),
        "existing": np.asarray([[0.95, 0.95, 0.0], [1.05, 1.05, 0.2]]),
    }
    monkeypatch.setattr(
        pick_place,
        "get_object_bounds",
        lambda env, object_name: bounds[object_name],
    )
    monkeypatch.setattr(
        pick_place,
        "check_obj_in_receptacle",
        lambda env, object_name, target_name: object_name == "existing",
    )
    simulation_env = SimpleNamespace(
        objects={"source": object(), "target": object(), "existing": object()}
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(env=simulation_env)

    placement_center = oracle._get_receptacle_placement_center("source", "target")

    np.testing.assert_allclose(placement_center, [1.0, 0.84725])


def test_directional_drop_outside_the_workspace_is_rejected(monkeypatch) -> None:
    bounds = {
        "source": np.asarray([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.1]]),
        "target": np.asarray([[0.57, -0.05, 0.0], [0.67, 0.05, 0.1]]),
    }
    monkeypatch.setattr(
        pick_place, "get_object_bounds", lambda env, object_name: bounds[object_name]
    )
    monkeypatch.setattr(pick_place, "_object_category", lambda env, name: "can")
    workspace = WorkspaceConfig.from_dict(
        {
            "fixture": "island_island_group_1",
            "forward_range": [0.38, 0.7874],
            "lateral_range": [-0.5, 0.5],
            "margin": 0.03,
            "max_robot_radius": 0.82,
        }
    )
    oracle = TaskOracle.__new__(TaskOracle)
    oracle.env = SimpleNamespace(
        objects={"source": object(), "target": object()},
        robot_yaw_at_start=0.0,
        init_robot_base_pos=np.zeros(3),
        config=SimpleNamespace(workspace=workspace, placement_commands=()),
    )
    oracle.config = MotionConfig()
    target = ObjectEstimate("target", np.asarray([0.62, 0.0, 0.1]), ())

    with pytest.raises(ValueError, match="out of the robot's reach"):
        oracle._get_drop_position(
            "source", np.asarray([0.0, 0.0, 0.05]), "target", target, "behind"
        )
    drop = oracle._get_drop_position(
        "source", np.asarray([0.0, 0.0, 0.05]), "target", target, "in_front_of"
    )
    assert drop[0] == pytest.approx(0.62 - 0.05 - 0.05 - 0.04, abs=1e-6)


def test_reach_check_tolerance_widens_margin_and_radius() -> None:
    workspace = WorkspaceConfig(
        fixture="island",
        forward_range=(0.38, 0.7874),
        lateral_range=(-0.5, 0.5),
        margin=0.03,
        max_robot_radius=0.82,
    )

    widened = get_reach_check_workspace(workspace)

    assert widened.margin == pytest.approx(0.01)
    assert widened.max_robot_radius == pytest.approx(0.84)
