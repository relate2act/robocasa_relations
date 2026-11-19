"""Tests for deterministic task-dataset replay."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from robocasa_relations.data_collection import task_replay


class FakeSim:
    """Minimal simulator state interface used by replay."""

    def __init__(self) -> None:
        self.state = np.zeros(2)
        self.restored_states: list[np.ndarray] = []

    def reset(self) -> None:
        """Accept model reset."""

    def set_state_from_flattened(self, state: np.ndarray) -> None:
        self.state = np.asarray(state).copy()
        self.restored_states.append(self.state.copy())

    def forward(self) -> None:
        """Accept forward dynamics."""

    def get_state(self) -> SimpleNamespace:
        return SimpleNamespace(flatten=lambda: self.state.copy())


class FakeRawEnv:
    """Minimal XML restoration interface."""

    def __init__(self, sim: FakeSim) -> None:
        self.sim = sim
        self.loaded_xml: str | None = None

    def reset(self) -> None:
        """Accept environment reset."""

    def edit_model_xml(self, model_xml: str) -> str:
        return model_xml

    def reset_from_xml_string(self, model_xml: str) -> None:
        self.loaded_xml = model_xml


class FakeReplayEnv:
    """SceneGymEnv-shaped replay target."""

    last_instance: FakeReplayEnv | None = None

    def __init__(self, config: object) -> None:
        self.config = config
        self.sim = FakeSim()
        self.env = FakeRawEnv(self.sim)
        self.closed = False
        FakeReplayEnv.last_instance = self

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        self.sim.state = self.sim.state + np.asarray(action)
        return {}, 0.0, False, False, {}

    def close(self) -> None:
        self.closed = True


def _write_episode(dataset_dir: Path) -> np.ndarray:
    extras = dataset_dir / "extras"
    episode_dir = extras / "episode_000000"
    episode_dir.mkdir(parents=True)
    scene_path = (
        Path(__file__).parents[1]
        / "src"
        / "robocasa_relations"
        / "scene_configs"
        / "expanded_example_scene.yaml"
    )
    (extras / "scene.json").write_text(
        json.dumps(yaml.safe_load(scene_path.read_text())),
        encoding="utf-8",
    )
    states = np.asarray([[0.0, 0.0], [1.0, 2.0], [3.0, 5.0]])
    np.savez_compressed(episode_dir / "states.npz", states=states)
    with gzip.open(episode_dir / "model.xml.gz", "wt", encoding="utf-8") as stream:
        stream.write("<mujoco/>")
    return states


@pytest.mark.parametrize(
    "schema_version, expected_column", [(1, "action"), (4, "action_joint")]
)
def test_native_action_loader_reads_versioned_column(
    tmp_path: Path, schema_version: int, expected_column: str
) -> None:
    """Old and pose-action shards both replay their executed controls."""
    (tmp_path / "extras").mkdir()
    (tmp_path / "extras/schema.json").write_text(
        json.dumps({"schema_version": schema_version})
    )
    data_dir = tmp_path / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 0, 1],
                "frame_index": [1, 0, 0],
                "action": [[9.0], [8.0], [7.0]],
                "action_joint": [[2.0], [1.0], [3.0]],
            }
        ),
        data_dir / "file-000.parquet",
    )

    actions = task_replay.load_episode_actions(tmp_path, 0)

    expected = [1.0, 2.0] if expected_column == "action_joint" else [8.0, 9.0]
    np.testing.assert_array_equal(actions[:, 0], expected)


def test_state_replay_restores_every_saved_state(tmp_path: Path, monkeypatch) -> None:
    states = _write_episode(tmp_path)
    monkeypatch.setattr(task_replay, "SceneGymEnv", FakeReplayEnv)
    monkeypatch.setattr(
        task_replay,
        "make_scene_env",
        lambda config, horizon: FakeReplayEnv(config),
    )

    result = task_replay.replay_episode(tmp_path)

    env = FakeReplayEnv.last_instance
    assert env is not None
    np.testing.assert_array_equal(env.sim.restored_states, states)
    assert env.env.loaded_xml == "<mujoco/>"
    assert env.closed
    assert result.frame_count == 2
    assert result.mode == "states"
    assert result.instruction_count == 0


def test_replay_uses_episode_scene_seed(tmp_path: Path, monkeypatch) -> None:
    _write_episode(tmp_path)
    episode_scene = tmp_path / "extras" / "episode_000000" / "scene.json"
    scene = json.loads((tmp_path / "extras" / "scene.json").read_text())
    scene["seed"] = 23
    episode_scene.write_text(json.dumps(scene), encoding="utf-8")
    (episode_scene.parent / "episode.json").write_text(
        json.dumps({"seed": 23}), encoding="utf-8"
    )
    monkeypatch.setattr(task_replay, "SceneGymEnv", FakeReplayEnv)
    monkeypatch.setattr(
        task_replay,
        "make_scene_env",
        lambda config, horizon: FakeReplayEnv(config),
    )

    task_replay.replay_episode(tmp_path)

    assert FakeReplayEnv.last_instance is not None
    assert FakeReplayEnv.last_instance.config.seed == 23


def test_replay_rejects_mismatched_episode_scene_seed(tmp_path: Path) -> None:
    _write_episode(tmp_path)
    episode_scene = tmp_path / "extras" / "episode_000000" / "scene.json"
    scene = json.loads((tmp_path / "extras" / "scene.json").read_text())
    scene["seed"] = 23
    episode_scene.write_text(json.dumps(scene), encoding="utf-8")
    (episode_scene.parent / "episode.json").write_text(
        json.dumps({"seed": 24}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="scene seed differs"):
        task_replay.replay_episode(tmp_path)


def test_action_replay_reports_successor_state_error(
    tmp_path: Path, monkeypatch
) -> None:
    _write_episode(tmp_path)
    monkeypatch.setattr(task_replay, "SceneGymEnv", FakeReplayEnv)
    monkeypatch.setattr(
        task_replay,
        "make_scene_env",
        lambda config, horizon: FakeReplayEnv(config),
    )
    monkeypatch.setattr(
        task_replay,
        "load_episode_actions",
        lambda dataset_dir, episode_index: np.asarray([[1.0, 2.0], [2.0, 3.0]]),
    )

    result = task_replay.replay_episode(tmp_path, use_actions=True)

    assert result.mode == "actions"
    assert result.maximum_state_error == 0.0


def _write_timed_events(dataset_dir: Path) -> Path:
    """Add a two-utterance task and its aligned event sidecar."""
    declarations = [
        {"before_command": 0, "text": "First utterance."},
        {"before_command": 1, "text": "Later utterance."},
    ]
    extras = dataset_dir / "extras"
    (extras / "task.json").write_text(
        json.dumps({"commands": [{}, {}], "instructions": declarations}),
        encoding="utf-8",
    )
    (extras / "schema.json").write_text(
        json.dumps(
            {"schema_version": 2, "instruction_events": "episode_sidecar_jsonl"}
        ),
        encoding="utf-8",
    )
    path = extras / "episode_000000" / "events.jsonl"
    rows = [
        {
            "event_id": index,
            "event_type": "instruction",
            "before_command": index,
            "utterance_text": declaration["text"],
            "delivery_state_index": index,
            "delivery_action_index": index,
        }
        for index, declaration in enumerate(declarations)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    parquet_path = dataset_dir / "data/chunk-000/file-000.parquet"
    parquet_path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 0],
                "frame_index": [0, 1],
                "annotation.command_index": [0, 1],
                "next.reward": [1.0, 1.0],
            }
        ),
        parquet_path,
    )
    return path


@pytest.mark.parametrize("use_actions", [False, True])
def test_replay_delivers_instructions_before_aligned_action(
    tmp_path: Path, monkeypatch, use_actions: bool
) -> None:
    _write_episode(tmp_path)
    _write_timed_events(tmp_path)
    monkeypatch.setattr(task_replay, "SceneGymEnv", FakeReplayEnv)
    monkeypatch.setattr(
        task_replay,
        "make_scene_env",
        lambda config, horizon: FakeReplayEnv(config),
    )
    if use_actions:
        monkeypatch.setattr(
            task_replay,
            "load_episode_actions",
            lambda dataset_dir, episode_index: np.asarray([[1.0, 2.0], [2.0, 3.0]]),
        )
    delivered: list[tuple[int, str, list[float]]] = []

    def on_instruction(event) -> None:
        env = FakeReplayEnv.last_instance
        assert env is not None
        delivered.append(
            (event.delivery_state_index, event.text, env.sim.state.tolist())
        )

    result = task_replay.replay_episode(
        tmp_path, use_actions=use_actions, on_instruction=on_instruction
    )

    assert result.instruction_count == 2
    assert delivered == [
        (0, "First utterance.", [0.0, 0.0]),
        (1, "Later utterance.", [1.0, 2.0]),
    ]


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"utterance_text": ""}, "Invalid instruction"),
        ({"before_command": 2}, "Invalid instruction"),
        ({"utterance_text": "Changed."}, "do not match"),
        ({"delivery_action_index": 0}, "Invalid instruction"),
        (
            {"delivery_state_index": 0, "delivery_action_index": 0},
            "Invalid instruction",
        ),
    ],
)
def test_replay_rejects_malformed_instruction_sidecar(
    tmp_path: Path, update: dict[str, object], message: str
) -> None:
    _write_episode(tmp_path)
    path = _write_timed_events(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1].update(update)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    with pytest.raises(ValueError, match=message):
        task_replay.load_instruction_events(tmp_path, 0)


def test_replay_rejects_missing_timed_sidecar(tmp_path: Path) -> None:
    _write_episode(tmp_path)
    _write_timed_events(tmp_path).unlink()

    with pytest.raises(ValueError, match="missing"):
        task_replay.load_instruction_events(tmp_path, 0)


def test_replay_rejects_incomplete_instruction_sequence(tmp_path: Path) -> None:
    _write_episode(tmp_path)
    path = _write_timed_events(tmp_path)
    path.write_text(path.read_text().splitlines()[0] + "\n")

    with pytest.raises(ValueError, match="do not match"):
        task_replay.load_instruction_events(tmp_path, 0)


def test_replay_rejects_onset_before_command_completion(tmp_path: Path) -> None:
    _write_episode(tmp_path)
    _write_timed_events(tmp_path)
    parquet_path = tmp_path / "data/chunk-000/file-000.parquet"
    table = pq.read_table(parquet_path).to_pydict()
    table["next.reward"] = [0.0, 1.0]
    pq.write_table(pa.table(table), parquet_path)

    with pytest.raises(ValueError, match="not aligned"):
        task_replay.load_instruction_events(tmp_path, 0)
