"""Focused tests for the public pick-and-place skill contract."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from robocasa_relations.oracles import CommandBoundary
from robocasa_relations.oracles import pick_place_skill as skill_module
from robocasa_relations.oracles.pick_place_skill import (
    CanonicalGraspRegistry,
    PickPlaceSkill,
    SkillFailureStage,
)


def _make_skill(monkeypatch) -> tuple[PickPlaceSkill, SimpleNamespace]:
    motion = SimpleNamespace(
        metrics=SimpleNamespace(control_steps=0, release_clearances=[])
    )
    monkeypatch.setattr(PickPlaceSkill, "motion", property(lambda self: motion))
    monkeypatch.setattr(
        skill_module, "get_simulator_state", lambda env: np.array([7.0])
    )
    env = SimpleNamespace(
        objects={"source": object(), "target": object()},
        _last_observation={"state": np.array([2.0])},
    )
    skill = PickPlaceSkill.__new__(PickPlaceSkill)
    skill.env = env
    skill.observation = {"state": np.array([1.0])}
    skill.next_command_index = 0
    skill.grasps = SimpleNamespace(last_local=(0.0, 0.0, 0.0))
    skill.oracle = SimpleNamespace()
    return skill, motion


def test_named_goal_returns_verified_boundary_and_internal_index(monkeypatch) -> None:
    skill, motion = _make_skill(monkeypatch)

    def execute_command(observation, command, command_index):
        assert command_index == 0
        assert command.object == "source"
        assert command.target == "target"
        motion.metrics.control_steps = 4
        motion.metrics.release_clearances.append(0.02)
        return {"state": np.array([3.0])}, CommandBoundary(
            0, str(command), np.array([7.0])
        )

    skill.oracle.execute_command = execute_command
    observation, outcome = skill.pick_and_place("source", "in", "target")

    assert outcome.success
    assert outcome.command_index == 0
    assert outcome.executed_steps == 4
    assert outcome.boundary is not None
    assert outcome.release_clearance == 0.02
    assert observation["state"][0] == 3.0
    assert skill.next_command_index == 1


def test_failure_returns_latest_observation_after_partial_execution(
    monkeypatch,
) -> None:
    skill, motion = _make_skill(monkeypatch)

    def execute_command(observation, command, command_index):
        motion.metrics.control_steps = 3
        skill.env._last_observation = {"state": np.array([9.0])}
        raise RuntimeError("Failed to grasp 'source'")

    skill.oracle.execute_command = execute_command
    observation, outcome = skill.pick_and_place("source", "on", "target")

    assert not outcome.success
    assert outcome.failure is not None
    assert outcome.failure.stage is SkillFailureStage.GRASP
    assert outcome.executed_steps == 3
    assert outcome.boundary is None
    assert observation["state"][0] == 9.0


def test_invalid_random_goal_is_a_precondition_failure(monkeypatch) -> None:
    skill, _ = _make_skill(monkeypatch)
    _, outcome = skill.pick_and_place("source", None, "target")

    assert not outcome.success
    assert outcome.failure is not None
    assert outcome.failure.stage is SkillFailureStage.PRECONDITION
    assert outcome.executed_steps == 0


def test_random_aliases_use_the_same_destination_path(monkeypatch) -> None:
    skill, _ = _make_skill(monkeypatch)
    calls = []

    def relocate(source_object, command_index):
        calls.append((source_object, command_index))
        return (
            {"state": np.array([4.0])},
            CommandBoundary(command_index, "random", np.array([7.0])),
            (0.5, 0.1),
        )

    skill._relocate_randomly = relocate
    for target in (None, "random"):
        _, outcome = skill.pick_and_place("source", None, target)
        assert outcome.success
        assert outcome.destination_xy == (0.5, 0.1)
    _, outcome = skill.pick_and_place("source")
    assert outcome.success
    assert calls == [("source", 0), ("source", 1), ("source", 2)]


def test_canonical_center_rotates_with_object_pose(monkeypatch) -> None:
    local_points = np.asarray([[0.0, -0.05, -0.1], [0.2, 0.05, 0.1]])
    obj = SimpleNamespace(get_bbox_points=lambda: local_points)
    simulator = SimpleNamespace(
        objects={"source": obj},
        obj_body_id={"source": 0},
        sim=SimpleNamespace(
            data=SimpleNamespace(
                body_xpos=np.asarray([[1.0, 2.0, 0.5]]),
                body_xquat=np.asarray([[0.70710678, 0.0, 0.0, 0.70710678]]),
            )
        ),
    )
    monkeypatch.setattr(skill_module, "_simulation_env", lambda env: simulator)
    monkeypatch.setattr(skill_module, "_object_category", lambda env, name: "can")
    env = SimpleNamespace()
    registry = CanonicalGraspRegistry()
    point = registry.get_grasp_point(env, "source", SimpleNamespace())

    np.testing.assert_allclose(point, [1.0, 2.1, 0.485], atol=1e-6)
    assert registry.last_local == (0.1, 0.0, -0.015)


def test_ketchup_grasp_uses_clearance_center(monkeypatch) -> None:
    local_points = np.asarray([[0.0, -0.05, -0.1], [0.2, 0.05, 0.1]])
    obj = SimpleNamespace(get_bbox_points=lambda: local_points)
    simulator = SimpleNamespace(
        objects={"source": obj},
        obj_body_id={"source": 0},
        sim=SimpleNamespace(
            data=SimpleNamespace(
                body_xpos=np.asarray([[1.0, 2.0, 0.5]]),
                body_xquat=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            )
        ),
    )
    monkeypatch.setattr(skill_module, "_simulation_env", lambda env: simulator)
    monkeypatch.setattr(skill_module, "_object_category", lambda env, name: "ketchup")
    monkeypatch.setattr(
        skill_module,
        "_clearance_center_grasp",
        lambda env, name, estimate: np.asarray([1.0, 2.0, 0.5]),
    )

    registry = CanonicalGraspRegistry()
    registry.get_grasp_point(SimpleNamespace(), "source", SimpleNamespace())

    assert registry.last_local == (0.0, 0.0, 0.0)


def test_short_object_grasp_targets_lower_body(monkeypatch) -> None:
    local_points = np.asarray([[-0.03, -0.03, -0.03], [0.03, 0.03, 0.03]])
    obj = SimpleNamespace(get_bbox_points=lambda: local_points)
    simulator = SimpleNamespace(
        objects={"source": obj},
        obj_body_id={"source": 0},
        sim=SimpleNamespace(
            data=SimpleNamespace(
                body_xpos=np.asarray([[1.0, 2.0, 0.5]]),
                body_xquat=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            )
        ),
    )
    monkeypatch.setattr(skill_module, "_simulation_env", lambda env: simulator)
    monkeypatch.setattr(skill_module, "_object_category", lambda env, name: "apple")
    monkeypatch.setattr(
        skill_module,
        "_clearance_center_grasp",
        lambda env, name, estimate: np.asarray([1.0, 2.0, 0.5]),
    )

    registry = CanonicalGraspRegistry()
    registry.get_grasp_point(SimpleNamespace(), "source", SimpleNamespace())

    # 1/4 of the 6 cm height above the bottom, minus the executor's 1.5 cm raise.
    np.testing.assert_allclose(registry.last_local, [0.0, 0.0, -0.03])


def test_neighbor_clearance_is_recorded_in_object_frame(monkeypatch) -> None:
    obj = SimpleNamespace(
        get_bbox_points=lambda: np.asarray([[0.0, 0.0, 0.0], [0.2, 0.2, 0.2]])
    )
    simulator = SimpleNamespace(
        objects={"source": obj},
        obj_body_id={"source": 0},
        sim=SimpleNamespace(
            data=SimpleNamespace(
                body_xpos=np.asarray([[1.0, 2.0, 0.5]]),
                body_xquat=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            )
        ),
    )
    monkeypatch.setattr(skill_module, "_simulation_env", lambda env: simulator)
    monkeypatch.setattr(
        skill_module, "_object_category", lambda env, name: "canned_food"
    )
    monkeypatch.setattr(
        skill_module,
        "_clearance_center_grasp",
        lambda env, name, estimate: np.asarray([1.12, 2.1, 0.6]),
    )
    registry = CanonicalGraspRegistry()
    point = registry.get_grasp_point(SimpleNamespace(), "source", SimpleNamespace())

    np.testing.assert_allclose(point, [1.12, 2.1, 0.6])
    np.testing.assert_allclose(registry.last_local, [0.12, 0.1, 0.1])


def test_tupperware_rim_avoids_measured_neighbor_collision(monkeypatch) -> None:
    obj = SimpleNamespace(
        get_bbox_points=lambda: np.asarray([[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]])
    )
    simulator = SimpleNamespace(
        objects={"source": obj, "neighbor": object()},
        obj_body_id={"source": 0},
        sim=SimpleNamespace(
            data=SimpleNamespace(
                body_xpos=np.asarray([[1.0, 2.0, 0.5]]),
                body_xquat=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
            )
        ),
    )
    controller = SimpleNamespace(
        get_controller_base_pose=lambda arm: (np.asarray([1.0, 1.5, 0.0]), None)
    )
    robot = SimpleNamespace(
        robot_model=SimpleNamespace(naming_prefix="robot0_"),
        composite_controller=controller,
    )
    env = SimpleNamespace(
        robots=[robot],
        _last_observation={"robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0])},
    )
    monkeypatch.setattr(skill_module, "_simulation_env", lambda env: simulator)
    monkeypatch.setattr(
        skill_module, "_object_category", lambda env, name: "tupperware"
    )
    monkeypatch.setattr(
        skill_module,
        "get_object_bounds",
        lambda env, name: np.asarray([[0.9, 1.85, 0.0], [1.1, 2.0, 0.2]]),
    )
    monkeypatch.setattr(
        skill_module, "check_obj_in_receptacle", lambda sim, name, source: False
    )

    registry = CanonicalGraspRegistry()
    point = registry.get_grasp_point(env, "source", SimpleNamespace())

    np.testing.assert_allclose(point, [1.0, 2.095, 0.555])
    np.testing.assert_allclose(registry.last_local, [0.0, 0.095, 0.055])
