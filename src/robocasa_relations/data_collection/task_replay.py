"""Deterministic replay for task datasets collected in LeRobot v3 format."""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pyarrow.dataset as ds

from robocasa_relations.data_collection.task_dataset import DeliveredInstruction
from robocasa_relations.example_env import SceneGymEnv, make_scene_env
from robocasa_relations.oracles.mobile_navigation import score_navigation
from robocasa_relations.oracles.pick_place import MotionConfig, verify_relation
from robocasa_relations.scene_config import SceneConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayResult:
    """Summary of an exact-state or action replay."""

    episode_index: int
    frame_count: int
    mode: str
    maximum_state_error: float | None = None
    final_state_error: float | None = None
    instruction_count: int = 0
    mobile_scores: dict[str, Any] | None = None


def load_episode_states(dataset_dir: str | Path, episode_index: int) -> np.ndarray:
    """Load the N+1 deterministic state trace for an episode."""
    path = _episode_dir(dataset_dir, episode_index) / "states.npz"
    with np.load(path) as archive:
        return np.asarray(archive["states"])


def load_episode_actions(dataset_dir: str | Path, episode_index: int) -> np.ndarray:
    """Load one episode's native controller actions from LeRobot Parquet."""
    dataset_path = Path(dataset_dir)
    schema_path = dataset_path / "extras" / "schema.json"
    schema = _read_json(schema_path) if schema_path.is_file() else {}
    action_key = "action_joint" if schema.get("schema_version", 1) >= 4 else "action"
    rows = ds.dataset(dataset_path / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", action_key]
    )
    episode_rows = sorted(
        (row for row in rows.to_pylist() if row["episode_index"] == episode_index),
        key=lambda row: row["frame_index"],
    )
    if [row["frame_index"] for row in episode_rows] != list(range(len(episode_rows))):
        raise ValueError("Episode action frame indices are not consecutive")
    return np.asarray([row[action_key] for row in episode_rows], dtype=np.float32)


def load_instruction_events(
    dataset_dir: str | Path, episode_index: int
) -> tuple[DeliveredInstruction, ...]:
    """Load validated pre-action instruction events from a language shard."""
    dataset_path = Path(dataset_dir)
    schema_path = dataset_path / "extras" / "schema.json"
    schema = _read_json(schema_path) if schema_path.is_file() else {}
    task_path = dataset_path / "extras" / "task.json"
    task = _read_json(task_path) if task_path.is_file() else {}
    declared_instructions = task.get("instructions", [])
    events_path = _episode_dir(dataset_path, episode_index) / "events.jsonl"
    if not events_path.is_file():
        if declared_instructions or (
            schema.get("schema_version", 1) >= 2 and schema.get("instruction_events")
        ):
            raise ValueError(f"Timed-language shard is missing {events_path}")
        return ()
    frame_count = len(load_episode_states(dataset_path, episode_index)) - 1
    events: list[DeliveredInstruction] = []
    with events_path.open(encoding="utf-8") as stream:
        for event_id, line in enumerate(stream):
            row = json.loads(line)
            state_index = row.get("delivery_state_index")
            before_command = row.get("before_command")
            utterance_text = row.get("utterance_text")
            if (
                row.get("event_id") != event_id
                or row.get("event_type") != "instruction"
                or row.get("delivery_action_index") != state_index
                or isinstance(state_index, bool)
                or not isinstance(state_index, int)
                or not 0 <= state_index < frame_count
                or (events and state_index <= events[-1].delivery_state_index)
                or isinstance(before_command, bool)
                or not isinstance(before_command, int)
                or not 0 <= before_command < len(task.get("commands", []))
                or not isinstance(utterance_text, str)
                or not utterance_text.strip()
            ):
                raise ValueError(f"Invalid instruction event {event_id}")
            events.append(
                DeliveredInstruction(
                    before_command=before_command,
                    text=utterance_text,
                    delivery_state_index=state_index,
                )
            )
    declared = [
        (item["before_command"], item["text"]) for item in declared_instructions
    ]
    observed = [(event.before_command, event.text) for event in events]
    if observed != declared:
        raise ValueError("Instruction events do not match the task declaration")
    rows = ds.dataset(dataset_path / "data", format="parquet").to_table(
        columns=[
            "episode_index",
            "frame_index",
            "annotation.command_index",
            "next.reward",
        ]
    )
    episode_rows = sorted(
        (row for row in rows.to_pylist() if row["episode_index"] == episode_index),
        key=lambda row: row["frame_index"],
    )
    if [row["frame_index"] for row in episode_rows] != list(range(frame_count)):
        raise ValueError("Instruction replay frames do not match saved states")
    completion_rows = {
        row["annotation.command_index"]: row["frame_index"]
        for row in episode_rows
        if row["next.reward"] == 1.0
    }
    for event in events:
        expected_index = (
            0
            if event.before_command == 0
            else completion_rows.get(event.before_command - 1, -2) + 1
        )
        if (
            event.delivery_state_index != expected_index
            or episode_rows[expected_index]["annotation.command_index"]
            != event.before_command
        ):
            raise ValueError("Instruction onset is not aligned with command completion")
    return tuple(events)


def replay_episode(
    dataset_dir: str | Path,
    episode_index: int = 0,
    *,
    use_actions: bool = False,
    video_path: str | Path | None = None,
    camera_names: tuple[str, ...] | None = None,
    on_instruction: Callable[[DeliveredInstruction], None] | None = None,
) -> ReplayResult:
    """Replay an episode, using exact states by default.

    Args:
        dataset_dir: Local root of one task's LeRobot v3 dataset.
        episode_index: Zero-based episode number.
        use_actions: Step saved actions and measure successor-state divergence
            instead of setting every saved state directly.
        video_path: Optional MP4 output path.
        camera_names: Configured cameras to render. Defaults to every camera.
        on_instruction: Called after restoring the delivery state and before
            taking its aligned action.

    Returns:
        Replay summary, including maximum action-replay state error.
    """
    dataset_path = Path(dataset_dir)
    states = load_episode_states(dataset_path, episode_index)
    instruction_events = load_instruction_events(dataset_path, episode_index)
    if states.ndim != 2 or len(states) < 2:
        raise ValueError("Replay states must be a two-dimensional N+1 trace")
    episode_scene_path = _episode_dir(dataset_path, episode_index) / "scene.json"
    scene_data = _read_json(
        episode_scene_path
        if episode_scene_path.is_file()
        else dataset_path / "extras" / "scene.json"
    )
    episode_path = _episode_dir(dataset_path, episode_index) / "episode.json"
    episode_data = _read_json(episode_path) if episode_path.is_file() else {}
    if episode_scene_path.is_file() and scene_data["seed"] != episode_data.get("seed"):
        raise ValueError("Episode scene seed differs from recorded demonstration seed")
    recorded_mobile_scores = episode_data.get("metadata", {}).get("mobile_scores")
    task_data = (
        _read_json(dataset_path / "extras" / "task.json")
        if recorded_mobile_scores is not None
        else None
    )
    scene_config = SceneConfig.from_dict(scene_data)
    env = make_scene_env(scene_config, horizon=max(len(states) + 1, 2))
    if not isinstance(env, SceneGymEnv):
        raise TypeError("make_scene_env() did not return SceneGymEnv")

    configured_cameras = (
        scene_config.cameras.names if scene_config.cameras is not None else ()
    )
    selected_cameras = camera_names or configured_cameras
    unknown = sorted(set(selected_cameras) - set(configured_cameras))
    if unknown:
        env.close()
        raise ValueError(f"Unknown replay cameras: {', '.join(unknown)}")
    if video_path is not None and not selected_cameras:
        env.close()
        raise ValueError("Video replay requires at least one configured camera")

    actions = load_episode_actions(dataset_path, episode_index) if use_actions else None
    if actions is not None and len(actions) != len(states) - 1:
        env.close()
        raise ValueError("Episode actions do not align with the N+1 state trace")

    writer = None
    maximum_error = 0.0 if use_actions else None
    final_error: float | None = None
    replayed_mobile_scores: dict[str, Any] | None = (
        {"navigation": None, "manipulation": []}
        if recorded_mobile_scores is not None
        else None
    )
    try:
        restore_episode_model(env, dataset_path, episode_index)
        set_simulator_state(env, states[0])
        if video_path is not None:
            output_path = Path(video_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(output_path, fps=scene_config.control_freq)
            writer.append_data(_render_cameras(env, selected_cameras))

        next_instruction_index = 0
        for frame_index in range(len(states) - 1):
            if (
                next_instruction_index < len(instruction_events)
                and instruction_events[next_instruction_index].delivery_state_index
                == frame_index
            ):
                if on_instruction is not None:
                    on_instruction(instruction_events[next_instruction_index])
                next_instruction_index += 1
            if actions is None:
                set_simulator_state(env, states[frame_index + 1])
            else:
                env.step(np.asarray(actions[frame_index]))
                actual_state = np.asarray(env.sim.get_state().flatten())
                error = float(np.linalg.norm(actual_state - states[frame_index + 1]))
                maximum_error = max(maximum_error or 0.0, error)
                final_error = error
            state_index = frame_index + 1
            if replayed_mobile_scores is not None:
                navigation = recorded_mobile_scores["navigation"]
                if state_index == navigation["state_index"]:
                    replayed_mobile_scores["navigation"] = {
                        "state_index": state_index,
                        **score_navigation(env, navigation["fixture"]).to_dict(),
                    }
                for score in recorded_mobile_scores["manipulation"]:
                    if state_index == score["state_index"]:
                        assert task_data is not None
                        command = task_data["commands"][score["command_index"]]
                        replayed_mobile_scores["manipulation"].append(
                            {
                                "state_index": state_index,
                                "command_index": score["command_index"],
                                "success": bool(
                                    verify_relation(
                                        env,
                                        command["object"],
                                        command["relation"],
                                        command["target"],
                                        MotionConfig().relation_tolerance,
                                    )
                                ),
                            }
                        )
            if writer is not None:
                writer.append_data(_render_cameras(env, selected_cameras))
    finally:
        if writer is not None:
            writer.close()
        env.close()

    if replayed_mobile_scores is not None:
        navigation = replayed_mobile_scores["navigation"]
        if navigation is None or len(replayed_mobile_scores["manipulation"]) != len(
            recorded_mobile_scores["manipulation"]
        ):
            raise ValueError("Mobile replay scores are missing command boundaries")
        if not use_actions and (
            navigation["success"] != recorded_mobile_scores["navigation"]["success"]
            or any(
                observed["success"] != expected["success"]
                for observed, expected in zip(
                    replayed_mobile_scores["manipulation"],
                    recorded_mobile_scores["manipulation"],
                )
            )
        ):
            raise ValueError("Saved-state mobile scores differ from online scores")

    return ReplayResult(
        episode_index=episode_index,
        frame_count=len(states) - 1,
        mode="actions" if use_actions else "states",
        maximum_state_error=maximum_error,
        final_state_error=final_error,
        instruction_count=len(instruction_events),
        mobile_scores=replayed_mobile_scores,
    )


def restore_episode_model(
    env: SceneGymEnv, dataset_dir: Path, episode_index: int
) -> None:
    model_path = _episode_dir(dataset_dir, episode_index) / "model.xml.gz"
    with gzip.open(model_path, "rt", encoding="utf-8") as stream:
        model_xml = stream.read()
    raw_env = env.env
    raw_env.reset()
    edited_xml = raw_env.edit_model_xml(model_xml)
    raw_env.reset_from_xml_string(edited_xml)
    raw_env.sim.reset()


def set_simulator_state(env: SceneGymEnv, state: np.ndarray) -> None:
    env.sim.set_state_from_flattened(np.asarray(state))
    env.sim.forward()


def _render_cameras(env: SceneGymEnv, camera_names: tuple[str, ...]) -> np.ndarray:
    assert env.config.cameras is not None
    frames = [
        env.sim.render(
            camera_name=camera_name,
            height=env.config.cameras.height,
            width=env.config.cameras.width,
        )[::-1]
        for camera_name in camera_names
    ]
    return np.concatenate(frames, axis=1)


def _episode_dir(dataset_dir: str | Path, episode_index: int) -> Path:
    return Path(dataset_dir) / "extras" / f"episode_{episode_index:06d}"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)
