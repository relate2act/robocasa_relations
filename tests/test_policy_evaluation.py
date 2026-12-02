"""Focused checks for checkpoint evaluation's causal and physical contracts."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robocasa_relations.data_collection.policy_projection import (
    project_live_policy_observation,
    project_policy_observation,
)
from robocasa_relations.data_collection.task_dataset import DeliveredInstruction
from robocasa_relations.policy_evaluation import (
    CommandChecker,
    validate_action,
    validate_instruction_schedule,
)
from robocasa_relations.policy_evaluation_fixture import ConstantCheckpointPolicy
from robocasa_relations.scripts.audit_policy_rollouts import audit_rollouts
from robocasa_relations.scripts.evaluate_policy import (
    POLICY_PREPROCESSING,
    _validate_input_spec,
    evaluate,
)
from robocasa_relations.task_config import (
    MoveCommand,
    TaskInstruction,
    TaskRelation,
    load_task_config,
)


def test_live_projection_matches_stored_view_and_excludes_privileged_fields() -> None:
    observation = {
        "robot_left_image": np.zeros((2, 3, 3), dtype=np.uint8),
        "robot_left_depth": np.full((2, 3, 1), 1.25, dtype=np.float32),
        "robot0_joint_pos": np.asarray([0.1, 0.2]),
        "can_pos": np.asarray([7.0, 8.0, 9.0]),
        "command_index": np.asarray([1]),
        "reward": np.asarray([1.0]),
    }
    events = (
        DeliveredInstruction(0, "First instruction", 0),
        DeliveredInstruction(1, "Later instruction", 5),
    )
    live = project_live_policy_observation(
        observation,
        ("robot_left",),
        ("robot0_joint_pos",),
        events,
        4,
        include_depth=True,
    )
    stored = project_policy_observation(
        {
            "observation.state": np.asarray([0.1, 0.2], dtype=np.float32),
            "observation.depth.robot_left": np.full((2, 3), 1250, dtype=np.uint16),
            "observation.object_state": [7.0, 8.0, 9.0],
        },
        {"robot_left": observation["robot_left_image"]},
        events,
        4,
        include_depth=True,
    )
    assert set(live) == {"rgb", "depth", "proprio", "utterances"}
    assert live["utterances"] == ("First instruction",)
    np.testing.assert_array_equal(
        live["depth"]["robot_left"], stored["depth"]["robot_left"]
    )
    np.testing.assert_array_equal(live["proprio"], stored["proprio"])
    np.testing.assert_array_equal(
        live["rgb"]["robot_left"], stored["rgb"]["robot_left"]
    )
    assert all("can" not in key and "command" not in key for key in live)


def test_checker_needs_grasp_release_then_relation_in_order() -> None:
    commands = (
        MoveCommand("can", TaskRelation.ON, "scale"),
        MoveCommand("food", TaskRelation.RIGHT_OF, "scale"),
    )
    checker = CommandChecker(commands)
    # tick: held, gripper command, relation of the active command
    steps = (
        (False, 1.0, False),  # approach
        (True, 1.0, False),  # grasp, tick 2
        (True, 1.0, True),  # relation reached while still held: not complete
        (
            False,
            -1.0,
            True,
        ),  # opening, released, relation holds: first command done at tick 4
        (False, 1.0, True),  # second command: relation already true but nothing grasped
        (True, 1.0, True),  # grasp food, tick 6
        (False, -1.0, True),  # release at tick 7 with the relation true
    )
    for tick, (held, gripper, relation) in enumerate(steps, start=1):
        checker.observe(held, gripper, relation, tick)
    result = checker.result((True, True))
    assert result["grasp_ticks"] == [2, 6]
    assert result["release_ticks"] == [4, 7]
    assert result["completion_ticks"] == [4, 7]
    assert result["episode_success"] is True


def test_checker_ignores_a_relation_reached_while_carried() -> None:
    checker = CommandChecker((MoveCommand("can", TaskRelation.LEFT_OF, "cup"),))
    for tick in range(1, 50):
        checker.observe(True, 1.0, tick > 10, tick)
    result = checker.result((True,))
    assert result["episode_success"] is False
    assert result["completion_ticks"] == [None]
    assert result["release_ticks"] == [None]


def test_checker_release_elsewhere_does_not_complete() -> None:
    checker = CommandChecker((MoveCommand("can", TaskRelation.LEFT_OF, "cup"),))
    for tick, (held, gripper) in enumerate(
        ((False, 1.0), (True, 1.0), (False, -1.0), (False, -1.0)), start=1
    ):
        checker.observe(held, gripper, False, tick)
    assert checker.result((False,))["episode_success"] is False
    assert checker.release_ticks == [3]


def test_instruction_schedule_is_frozen_and_causal() -> None:
    task = load_task_config(Path("src/robocasa_relations/examples/authoring/task.yaml"))
    task = replace(
        task,
        instructions=(TaskInstruction(0, "Start"), TaskInstruction(1, "Finish")),
    )
    with pytest.raises(ValueError, match="frozen schedule"):
        validate_instruction_schedule(task, None, 10)
    events = validate_instruction_schedule(
        task,
        [
            {"before_command": 0, "delivery_state_index": 0},
            {"before_command": 1, "delivery_state_index": 5},
        ],
        10,
    )
    assert [event.delivery_state_index for event in events] == [0, 5]
    with pytest.raises(ValueError, match="does not match"):
        validate_instruction_schedule(
            task,
            [
                {"before_command": 0, "delivery_state_index": 0},
                {"before_command": 1, "delivery_state_index": 10},
            ],
            10,
        )


def test_fixed_checkpoint_contract_and_action_bounds(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        '{"input_spec": {"task_scope": "single_task"}, "action": [0, 0]}',
        encoding="utf-8",
    )
    policy = ConstantCheckpointPolicy.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(policy.act({}), [0, 0])
    with pytest.raises(ValueError, match="contract mismatch"):
        _validate_input_spec(
            policy.input_spec,
            "task-hash",
            "rgb",
            ("robot_left",),
            {"rgb": {"robot_left": np.zeros((2, 3, 3))}, "proprio": np.zeros(2)},
            ("robot0_joint_pos",),
            np.asarray([-1, -1]),
            np.asarray([1, 1]),
        )
    np.testing.assert_array_equal(
        validate_action(np.asarray([0, 0]), np.asarray([-1, -1]), np.asarray([1, 1])),
        [0, 0],
    )
    with pytest.raises(ValueError, match="outside"):
        validate_action(np.asarray([2, 0]), np.asarray([-1, -1]), np.asarray([1, 1]))


def test_rgbd_checkpoint_requires_depth_bounds_and_preprocessing() -> None:
    view = {
        "rgb": {"camera": np.zeros((2, 3, 3), dtype=np.uint8)},
        "depth": {"camera": np.zeros((2, 3), dtype=np.uint16)},
        "proprio": np.zeros(2, dtype=np.float32),
    }
    spec = {
        "task_scope": "single_task",
        "task_sha256": "fixed-task",
        "track": "rgbd",
        "camera_names": ["camera"],
        "camera_shapes": {"camera": [2, 3, 3]},
        "depth_shapes": {"camera": [2, 3]},
        "proprio_layout": ["robot0_joint_pos"],
        "proprio_size": 2,
        "action_size": 2,
        "action_low": [-1, -1],
        "action_high": [1, 1],
        "preprocessing": POLICY_PREPROCESSING,
    }
    arguments = (
        "fixed-task",
        "rgbd",
        ("camera",),
        view,
        ("robot0_joint_pos",),
        np.asarray([-1, -1]),
        np.asarray([1, 1]),
    )
    _validate_input_spec(spec, *arguments)
    for key in ("depth_shapes", "action_low", "preprocessing"):
        bad = dict(spec)
        bad[key] = None
        with pytest.raises(ValueError, match=key):
            _validate_input_spec(bad, *arguments)


def test_runner_preserves_fixed_seed_attempts_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_path = Path("src/robocasa_relations/examples/authoring/task.yaml")
    task_hash = hashlib.sha256(task_path.read_bytes()).hexdigest()
    camera_names = list(load_task_config(task_path).scene_config.cameras.names)
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "input_spec": {
                    "task_scope": "single_task",
                    "task_sha256": task_hash,
                    "track": "rgb",
                    "camera_names": camera_names,
                    "camera_shapes": {name: [2, 2, 3] for name in camera_names},
                    "depth_shapes": None,
                    "proprio_layout": ["robot0_joint_pos"],
                    "proprio_size": 2,
                    "action_size": 13,
                    "action_low": [-1] * 13,
                    "action_high": [1] * 13,
                    "preprocessing": POLICY_PREPROCESSING,
                },
                "action": [0.0] * 7
                + [-1.0]
                + [0.0] * 5,  # gripper channel commands open
            }
        ),
        encoding="utf-8",
    )
    seeds_file = tmp_path / "seeds.json"
    seeds_file.write_text('{"seeds": [1, 2]}', encoding="utf-8")

    class FakeSim:
        def __init__(self, env: "FakeEnv"):
            self.env = env

        def get_state(self) -> SimpleNamespace:
            return SimpleNamespace(flatten=lambda: np.asarray([self.env.tick]))

    class FakeEnv:
        def __init__(self, config: object):
            self.config = config
            self.tick = 0
            self.sim = FakeSim(self)
            self.model = SimpleNamespace(get_xml=lambda: "<mujoco/>")
            self.action_space = SimpleNamespace(
                shape=(13,), low=np.full(13, -1), high=np.full(13, 1)
            )

        def _observation(self) -> dict[str, np.ndarray]:
            result = {
                "robot0_joint_pos": np.asarray([0.0, 0.0]),
                "can_pos": np.asarray([9.0, 9.0, 9.0]),
            }
            for name in camera_names:
                result[f"{name}_image"] = np.zeros((2, 2, 3), dtype=np.uint8)
            return result

        def reset(self, *, seed: int) -> tuple[dict[str, np.ndarray], dict]:
            self.tick = 0
            return self._observation(), {}

        def step(self, action: np.ndarray) -> tuple:
            self.tick += 1
            return self._observation(), 0.0, False, False, {}

        def close(self) -> None:
            pass

    class FakeVideo:
        def __init__(self, path: Path):
            self.path = path
            self.frames = 0

        def append_data(self, image: np.ndarray) -> None:
            self.frames += 1

        def close(self) -> None:
            self.path.write_bytes(str(self.frames).encode())

    monkeypatch.setattr(
        "robocasa_relations.scripts.evaluate_policy.SceneGymEnv", FakeEnv
    )
    monkeypatch.setattr(
        "robocasa_relations.scripts.evaluate_policy.make_scene_env",
        lambda scene, horizon: FakeEnv(scene),
    )
    monkeypatch.setattr(
        "robocasa_relations.scripts.evaluate_policy.verify_relation",
        lambda env, source, relation, target, tolerance: (
            env.tick >= 1 if source == "can" else env.tick >= 2
        ),
    )
    monkeypatch.setattr(
        "robocasa_relations.scripts.evaluate_policy.is_object_grasped",
        lambda env, source: (
            env.tick in (1, 3)
        ),  # each command: held after one action, released after the next
    )
    monkeypatch.setattr(
        "robocasa_relations.scripts.evaluate_policy.imageio.get_writer",
        lambda path, fps: FakeVideo(path),
    )
    output = tmp_path / "run"
    summary = evaluate(
        task_path,
        checkpoint,
        "robocasa_relations.policy_evaluation_fixture:ConstantCheckpointPolicy",
        seeds_file,
        5,
        output,
        "rgb",
        None,
    )
    assert summary == {
        "planned": 2,
        "attempted": 2,
        "completed": 2,
        "episode_success": 2,
    }
    assert len((output / "attempts.jsonl").read_text().splitlines()) == 2
    assert (output / "authored_task.yaml").read_bytes() == task_path.read_bytes()
    assert (output / "manifest.json").exists()
    assert (output / "integrity.json").exists()
    for seed in (1, 2):
        with np.load(output / f"seed_{seed}" / "trace.npz") as trace:
            # Both commands complete at state 4, so the trial stops before step 5.
            assert len(trace["states"]) == len(trace["actions"]) + 1 == 5
    authored_task = output / "authored_task.yaml"
    authored_task.write_text(authored_task.read_text() + "\n", encoding="utf-8")
    integrity_path = output / "integrity.json"
    integrity = json.loads(integrity_path.read_text())
    integrity["sha256"]["authored_task.yaml"] = hashlib.sha256(
        authored_task.read_bytes()
    ).hexdigest()
    integrity_path.write_text(json.dumps(integrity), encoding="utf-8")
    with pytest.raises(ValueError, match="Bundled YAML hash disagrees"):
        audit_rollouts(output)
