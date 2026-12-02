"""Tests for native LeRobot v3 task dataset preparation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robocasa_relations.data_collection.surface_point_tracks import (
    load_object_world_track,
    save_surface_point_tracks,
    scene_identifier,
)
from robocasa_relations.data_collection.task_dataset import (
    DeliveredInstruction,
    DiskEpisodeRecorder,
    EpisodeRecord,
    EpisodeRecorder,
    TaskDatasetWriter,
    build_lerobot_features,
    depth_meters_to_uint16,
    get_robot_state_layout,
    relative_site_pose,
    require_supported_lerobot,
)
from robocasa_relations.scene_config import load_scene_config
from robocasa_relations.scene_graph_steps import (
    RELATION_BITS,
    STEP_GRAPH_VERSION,
    StepGraph,
)


@pytest.fixture(autouse=True)
def skip_tracks_for_synthetic_writer_episodes(monkeypatch) -> None:
    """Writer fixtures use placeholder XML; surface tracks have focused tests."""
    monkeypatch.setattr(
        "robocasa_relations.data_collection.task_dataset.save_surface_point_tracks",
        lambda *args: None,
    )


class FakeDatasetBackend:
    """In-memory implementation of the LeRobot writer subset."""

    def __init__(self) -> None:
        self.active_frames: list[dict] = []
        self.episodes: list[list[dict]] = []
        self.clear_count = 0
        self.finalize_count = 0

    def add_frame(self, frame: dict) -> None:
        self.active_frames.append(frame)

    def save_episode(self) -> None:
        self.episodes.append(self.active_frames)
        self.active_frames = []

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        assert delete_images
        self.active_frames = []
        self.clear_count += 1

    def finalize(self) -> None:
        self.finalize_count += 1


def _observation() -> dict[str, np.ndarray]:
    config = load_scene_config("expanded_example_scene")
    observation = {
        "robot0_joint_pos": np.arange(7, dtype=np.float64),
        "robot0_joint_vel": np.arange(7, dtype=np.float64),
        "robot0_eef_pos": np.arange(3, dtype=np.float64),
        "robot0_eef_quat": np.arange(4, dtype=np.float64),
        "robot0_eef_quat_site": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.arange(2, dtype=np.float64),
        "robot0_gripper_qvel": np.arange(2, dtype=np.float64),
        "robot0_base_pos": np.arange(3, dtype=np.float64),
        "robot0_base_quat": np.arange(4, dtype=np.float64),
        "robot0_base_to_eef_pos": np.arange(3, dtype=np.float64),
        "robot0_base_to_eef_quat": np.arange(4, dtype=np.float64),
    }
    assert config.cameras is not None
    for camera_name in config.cameras.names:
        observation[f"{camera_name}_image"] = np.zeros((480, 640, 3), dtype=np.uint8)
        observation[f"{camera_name}_depth"] = np.full(
            (480, 640, 1), 1.25, dtype=np.float32
        )
    for obj in config.objects:
        observation[f"{obj.name}_pos"] = np.zeros(3, dtype=np.float64)
        observation[f"{obj.name}_quat"] = np.asarray([1, 0, 0, 0], dtype=np.float64)
    return observation


def test_depth_is_saved_as_saturated_uint16_millimeters() -> None:
    depth = np.asarray([[0.0, 1.2346, np.nan, np.inf, 70.0]], dtype=np.float32)
    converted = depth_meters_to_uint16(depth)
    np.testing.assert_array_equal(converted, [[0, 1235, 0, 65535, 65535]])
    assert converted.dtype == np.uint16


def test_unsupported_lerobot_version_has_actionable_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "robocasa_relations.data_collection.task_dataset.importlib.metadata.version",
        lambda package: "0.3.3",
    )

    with pytest.raises(RuntimeError, match="environment has lerobot==0.3.3"):
        require_supported_lerobot()


def test_robot_layout_does_not_duplicate_eef_suffixes() -> None:
    layout = get_robot_state_layout(_observation())
    assert len(layout) == len(set(layout)) == 10
    assert layout[-2:] == (
        "robot0_base_to_eef_pos",
        "robot0_base_to_eef_quat",
    )


def test_relative_site_pose_round_trip() -> None:
    initial = np.array([0.4, -0.2, 1.1, 0.0, 0.0, 0.0, 1.0])
    successor = np.concatenate(
        ([0.5, -0.1, 1.2], Rotation.from_euler("z", 30, degrees=True).as_quat())
    )
    relative = relative_site_pose(initial, successor)
    recovered_position = initial[:3] + Rotation.from_quat(initial[3:]).apply(
        relative[:3]
    )
    recovered_orientation = Rotation.from_quat(initial[3:]) * Rotation.from_quat(
        relative[3:]
    )
    np.testing.assert_allclose(recovered_position, successor[:3], atol=1e-12)
    np.testing.assert_allclose(
        recovered_orientation.as_quat(), successor[3:], atol=1e-12
    )


def test_features_use_video_and_native_array2d_depth() -> None:
    config = load_scene_config("expanded_example_scene")
    features = build_lerobot_features(config, 39, 12, 20)
    assert features["observation.images.robot_left"]["dtype"] == "video"
    assert features["observation.images.robot_left"]["shape"] == (480, 640, 3)
    assert features["observation.depth.robot_left"] == {
        "dtype": "uint16",
        "shape": (480, 640),
        "names": ["height", "width"],
    }
    assert features["action"]["shape"] == (8,)
    assert features["action_relative"]["shape"] == (8,)
    assert features["action_joint"]["shape"] == (12,)
    assert features["observation.object_state"]["names"][:7] == [
        "avocado.x",
        "avocado.y",
        "avocado.z",
        "avocado.qx",
        "avocado.qy",
        "avocado.qz",
        "avocado.qw",
    ]


def test_features_can_omit_depth_for_rgb_behavior_cloning() -> None:
    config = load_scene_config("expanded_example_scene")

    features = build_lerobot_features(config, 39, 12, 20, store_depth=False)

    assert "observation.images.robot_left" in features
    assert "observation.depth.robot_left" not in features


def test_features_store_only_the_selected_video_cameras() -> None:
    config = load_scene_config("expanded_example_scene")

    features = build_lerobot_features(
        config, 39, 12, 20, store_depth=False, video_cameras=("robot_left",)
    )

    image_keys = [key for key in features if key.startswith("observation.images.")]
    assert image_keys == ["observation.images.robot_left"]


def test_writer_commits_aligned_episode_and_sidecars(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "put_objects_in_basket",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("put_objects_in_basket", 2),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
    )
    recorder = EpisodeRecorder(seed=13, initial_simulator_state=np.zeros(5))
    recorder.record_transition(
        observation,
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=False,
        next_observation=observation,
    )
    recorder.mark_command_completed(0)
    recorder.record_transition(
        observation,
        np.ones(12),
        np.full(5, 2),
        command_index=1,
        command_text="move(basket, left_of, bagged_food)",
        command_completed=False,
        next_observation=observation,
    )
    recorder.mark_command_completed(1)
    assert recorder.frame_count == 2
    assert recorder.simulator_state_index == 2
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={
            "robot_left": {"intrinsics": np.eye(3), "camera_to_world": np.eye(4)}
        },
        scene_graph_ground_truth=_graph_trace([0, 1, 2]),
        scene_graph_symbolic=_graph_trace([0, 1, 2]),
    )

    with pytest.raises(ValueError, match="missing N\\+1 per-step"):
        writer.save_episode(episode)
    assert not backend.episodes

    assert writer.save_episode(_with_step_graph(episode)) == 0
    writer.finalize()
    writer.finalize()

    assert len(backend.episodes) == 1
    first, second = backend.episodes[0]
    assert first["next.reward"].item() == 1.0
    assert not first["next.done"].item()
    assert second["next.done"].item()
    assert first["observation.environment_state"].tolist() == [0.0] * 5
    assert first["observation.depth.robot_left"].dtype == np.uint16
    assert backend.finalize_count == 1

    extras = tmp_path / "dataset" / "extras" / "episode_000000"
    with np.load(extras / "states.npz") as archive:
        assert archive["states"].shape == (3, 5)
    assert json.loads((extras / "episode.json").read_text())["seed"] == 13
    assert json.loads((extras / "scene.json").read_text())["seed"] == 13


def test_mobile_writer_requires_aligned_separate_scores(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    task = {
        "name": "mobile_test",
        "commands": [
            {"action": "navigate", "fixture": "station_fixture"},
            {
                "action": "move",
                "object": "can",
                "relation": "in",
                "target": "basket",
            },
        ],
    }
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        task["name"],
        config,
        _observation(),
        action_size=12,
        environment_state_size=5,
        task_snapshot=task,
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
    )
    recorder = EpisodeRecorder(0, np.zeros(5))
    for command_index, command_text in enumerate(
        ("navigate(station_fixture)", "move(can, in, basket)")
    ):
        recorder.record_transition(
            _observation(),
            np.zeros(12),
            np.full(5, command_index + 1),
            command_index=command_index,
            command_text=command_text,
            next_observation=_observation(),
        )
        recorder.mark_command_completed(command_index)
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1, 2]),
        scene_graph_symbolic=_graph_trace([0, 1, 2]),
    )
    episode = _with_step_graph(episode)
    with pytest.raises(ValueError, match="missing separate scores"):
        writer.save_episode(episode)

    scores = {
        "navigation": {
            "command_index": 0,
            "state_index": 1,
            "fixture": "station_fixture",
            "success": True,
        },
        "manipulation": [
            {
                "command_index": 1,
                "state_index": 2,
                "source": "can",
                "relation": "in",
                "target": "basket",
                "success": True,
            }
        ],
    }
    bad_scores = {**scores, "navigation": {**scores["navigation"], "state_index": 2}}
    with pytest.raises(ValueError, match="Navigation score is false or misaligned"):
        writer.save_episode(replace(episode, metadata={"mobile_scores": bad_scores}))
    writer.save_episode(replace(episode, metadata={"mobile_scores": scores}))
    schema = json.loads((tmp_path / "dataset/extras/schema.json").read_text())
    assert schema["schema_version"] == 4
    assert len(backend.episodes) == 1


def test_writer_rejects_false_step_graph_completion_edge(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        _observation(),
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=FakeDatasetBackend(),
    )
    recorder = EpisodeRecorder(0, np.zeros(5))
    recorder.record_transition(
        _observation(),
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=True,
        next_observation=_observation(),
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1]),
        scene_graph_symbolic=_graph_trace([0, 1]),
    )
    episode = _with_step_graph(episode)
    assert episode.scene_graph_steps is not None
    names = episode.scene_graph_steps.metadata["object_names"]
    episode.scene_graph_steps.masks[1, names.index("can"), names.index("basket")] = 0
    with pytest.raises(ValueError, match="missing completed edge"):
        writer.save_episode(episode)


def test_writer_exports_surface_tracks_for_real_mujoco_model(
    tmp_path: Path, monkeypatch
) -> None:
    """Exercise the actual exporter through the writer's atomic commit path."""
    monkeypatch.setattr(
        "robocasa_relations.data_collection.task_dataset.save_surface_point_tracks",
        save_surface_point_tracks,
    )
    config = load_scene_config("expanded_example_scene")
    bodies = "".join(
        f'<body name="{obj.name}_main" pos="0 0 1"><freejoint/>'
        f'<geom name="{obj.name}_vis" group="1" type="ellipsoid" '
        'size=".1 .1 .1" mass="1"/></body>'
        for obj in config.objects
    )
    model_xml = f"<mujoco><worldbody>{bodies}</worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_state = np.concatenate(([data.time], data.qpos, data.qvel))
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        _observation(),
        action_size=12,
        environment_state_size=len(initial_state),
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
    )
    recorder = EpisodeRecorder(0, initial_state)
    recorder.record_transition(
        _observation(),
        np.zeros(12),
        initial_state,
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=True,
        next_observation=_observation(),
    )
    episode = recorder.finish(
        model_xml=model_xml,
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1]),
        scene_graph_symbolic=_graph_trace([0, 1]),
    )

    writer.save_episode(_with_step_graph(episode))

    track_dir = tmp_path / "dataset/extras/episode_000000"
    with np.load(track_dir / "surface_point_tracks.npz") as archive:
        assert archive["world_points"].shape == (2, len(config.objects), 128, 3)
    metadata = json.loads((track_dir / "surface_point_tracks.json").read_text())
    assert [item["object_name"] for item in metadata["objects"]] == [
        obj.name for obj in config.objects
    ]
    assert load_object_world_track(track_dir, "avocado").shape == (2, 128, 3)
    with pytest.raises(KeyError, match="absent"):
        load_object_world_track(track_dir, "nonexistent")
    assert len(backend.episodes) == 1


def test_writer_saves_timed_instructions_at_pre_action_boundaries(
    tmp_path: Path,
) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    declarations = [
        {"before_command": 0, "text": "Put the can in the basket."},
        {"before_command": 1, "text": "Move the basket left of the food."},
    ]
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot={**_task_snapshot("task", 2), "instructions": declarations},
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=FakeDatasetBackend(),
    )
    recorder = EpisodeRecorder(13, np.zeros(5))
    for command_index in range(2):
        recorder.record_transition(
            observation,
            np.zeros(12),
            np.ones(5),
            command_index,
            f"command {command_index}",
            command_completed=True,
            next_observation=observation,
        )
    events = (
        DeliveredInstruction(0, declarations[0]["text"], 0),
        DeliveredInstruction(1, declarations[1]["text"], 1),
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1, 2]),
        scene_graph_symbolic=_graph_trace([0, 1, 2]),
        instruction_events=events,
    )

    assert writer.save_episode(_with_step_graph(episode)) == 0
    extras = tmp_path / "dataset" / "extras"
    schema = json.loads((extras / "schema.json").read_text())
    assert schema["schema_version"] == 4
    events_path = extras / "episode_000000" / "events.jsonl"
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [row["utterance_text"] for row in rows] == [
        declaration["text"] for declaration in declarations
    ]
    assert [row["delivery_action_index"] for row in rows] == [0, 1]
    assert [row["delivery_state_index"] for row in rows] == [0, 1]

    with pytest.raises(ValueError, match="not aligned"):
        writer.save_episode(
            replace(
                episode,
                instruction_events=(
                    events[0],
                    DeliveredInstruction(1, declarations[1]["text"], 0),
                ),
            )
        )


def test_failure_log_is_append_only(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        _observation(),
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=FakeDatasetBackend(),
    )
    writer.log_failure(4, RuntimeError("grasp failed"))
    writer.log_failure(5, "timeout")
    lines = (
        (tmp_path / "dataset" / "extras" / "failures.jsonl").read_text().splitlines()
    )
    assert [json.loads(line)["attempt_seed"] for line in lines] == [4, 5]


def test_disk_recorder_spools_and_lazily_restores_frames() -> None:
    observation = _observation()
    transition = type(
        "Transition",
        (),
        {
            "observation": observation,
            "action": np.ones(12),
            "next_observation": observation,
            "next_simulator_state": np.ones(5),
            "command_index": 0,
            "command_text": "move(can, in, basket)",
        },
    )()
    with DiskEpisodeRecorder(7, np.zeros(5)) as recorder:
        recorder.record_oracle_transition(transition)
        recorder.mark_command_completed(0)
        episode = recorder.finish(
            model_xml="<mujoco/>",
            camera_calibration={},
            scene_graph_ground_truth={},
            scene_graph_symbolic={},
        )

        assert len(episode.frames) == 1
        assert episode.frames[0].command_completed
        np.testing.assert_array_equal(
            episode.frames[0].observation["robot0_joint_pos"],
            observation["robot0_joint_pos"],
        )
        assert episode.frames[0].observation["robot_left_depth"].dtype == np.uint16
        assert episode.simulator_states.shape == (2, 5)


def test_rgb_only_writer_omits_depth_frames(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
        store_depth=False,
    )
    recorder = EpisodeRecorder(0, np.zeros(5))
    recorder.record_transition(
        observation,
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=True,
        next_observation=observation,
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1]),
        scene_graph_symbolic=_graph_trace([0, 1]),
    )

    writer.save_episode(_with_step_graph(episode))

    frame = backend.episodes[0][0]
    assert "observation.images.robot_left" in frame
    assert "observation.depth.robot_left" not in frame


def test_writer_rejects_scene_graph_not_aligned_to_completion(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=FakeDatasetBackend(),
    )
    recorder = EpisodeRecorder(0, np.zeros(5))
    recorder.record_transition(
        observation,
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=True,
        next_observation=observation,
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0]),
        scene_graph_symbolic=_graph_trace([0]),
    )

    with pytest.raises(ValueError, match="one initial and one snapshot"):
        writer.save_episode(episode)


def test_sidecar_failure_does_not_commit_backend_episode(
    tmp_path: Path, monkeypatch
) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
    )
    recorder = EpisodeRecorder(0, np.zeros(5))
    recorder.record_transition(
        observation,
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        command_completed=True,
        next_observation=observation,
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth=_graph_trace([0, 1]),
        scene_graph_symbolic=_graph_trace([0, 1]),
    )

    def fail_sidecar_write(*args: object) -> None:
        del args
        raise OSError("disk full")

    monkeypatch.setattr(
        "robocasa_relations.data_collection.task_dataset.save_surface_point_tracks",
        fail_sidecar_write,
    )

    with pytest.raises(OSError, match="disk full"):
        writer.save_episode(_with_step_graph(episode))

    assert not backend.episodes
    assert backend.clear_count == 1
    assert not (tmp_path / "dataset/extras/episode_000000").exists()


def test_writer_rejects_misaligned_state_trace(tmp_path: Path) -> None:
    config = load_scene_config("expanded_example_scene")
    observation = _observation()
    backend = FakeDatasetBackend()
    writer = TaskDatasetWriter(
        tmp_path / "dataset",
        "task",
        config,
        observation,
        action_size=12,
        environment_state_size=5,
        task_snapshot=_task_snapshot("task", 1),
        scene_snapshot=_scene_snapshot(),
        gripper_action_index=7,
        backend=backend,
    )
    recorder = EpisodeRecorder(seed=1, initial_simulator_state=np.zeros(5))
    recorder.record_transition(
        observation,
        np.zeros(12),
        np.ones(5),
        command_index=0,
        command_text="move(can, in, basket)",
        next_observation=observation,
    )
    episode = recorder.finish(
        model_xml="<mujoco/>",
        camera_calibration={},
        scene_graph_ground_truth={},
        scene_graph_symbolic={},
    )
    episode = replace(episode, simulator_states=np.zeros((1, 5)))

    with pytest.raises(ValueError, match="N\\+1"):
        writer.save_episode(episode)
    assert not backend.episodes


def _scene_snapshot() -> dict:
    import yaml

    scene_path = (
        Path(__file__).parents[1]
        / "src/robocasa_relations/scene_configs/expanded_example_scene.yaml"
    )
    return yaml.safe_load(scene_path.read_text())


def _task_snapshot(name: str, command_count: int) -> dict:
    commands = [
        {"object": "can", "relation": "in", "target": "basket"},
        {"object": "basket", "relation": "left_of", "target": "bagged_food"},
    ]
    return {"name": name, "commands": commands[:command_count]}


def _with_step_graph(episode: EpisodeRecord) -> EpisodeRecord:
    names = [obj.name for obj in load_scene_config("expanded_example_scene").objects]
    scene_id = scene_identifier(_scene_snapshot())
    masks = np.full(
        (len(episode.simulator_states), len(names), len(names)),
        sum(RELATION_BITS.values()),
        dtype=np.uint8,
    )
    for object_index in range(len(names)):
        masks[:, object_index, object_index] = 0
    boundaries = [
        item["simulator_state_index"]
        for item in episode.scene_graph_ground_truth["snapshots"][1:]
    ]
    graph = StepGraph(
        masks,
        {
            "version": STEP_GRAPH_VERSION,
            "scene_id": scene_id,
            "object_names": names,
            "instance_ids": [
                {"scene_id": scene_id, "object_name": name} for name in names
            ],
            "state_count": len(episode.simulator_states),
            "all_labels_valid": True,
            "relation_bits": {
                relation.value: bit for relation, bit in RELATION_BITS.items()
            },
            "completion_state_indices": boundaries,
        },
    )
    return replace(episode, scene_graph_steps=graph)


def _graph_trace(state_indices: list[int]) -> dict:
    return {
        "snapshots": [
            {"stage_index": stage_index, "simulator_state_index": state_index}
            for stage_index, state_index in enumerate(state_indices)
        ]
    }
