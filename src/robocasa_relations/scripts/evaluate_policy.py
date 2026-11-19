"""Evaluate a fixed checkpoint from an authored scene/task YAML pair."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import yaml

from robocasa_relations.data_collection.policy_projection import (
    project_live_policy_observation,
)
from robocasa_relations.data_collection.task_dataset import get_robot_state_layout
from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles.pick_place import (
    MotionConfig,
    is_object_grasped,
    verify_relation,
)
from robocasa_relations.policy_evaluation import (
    GENERIC_SCORE_VERSION,
    GRIPPER_CHANNEL,
    CheckpointPolicy,
    CommandChecker,
    validate_action,
    validate_instruction_schedule,
)
from robocasa_relations.scene_config import resolve_scene_config
from robocasa_relations.scene_identity import scene_identifier
from robocasa_relations.task_config import (
    MoveCommand,
    TaskConfig,
    load_task_config,
    resolve_task_config,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_MAX_STEPS = 3200
POLICY_PREPROCESSING = {
    "rgb": "uint8_hwc",
    "depth": "uint16_millimeters_or_none",
    "proprio": "float32_flattened_declared_layout",
    "utterances": "causally_delivered_text_tuple",
    "action": "native_float32",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_policy(reference: str, checkpoint: Path) -> CheckpointPolicy:
    module_name, separator, class_name = reference.partition(":")
    if not separator or not module_name or not class_name:
        raise ValueError("--policy must be module:Class")
    policy_class = getattr(importlib.import_module(module_name), class_name)
    return policy_class.load_checkpoint(checkpoint)


def _validate_input_spec(
    spec: dict[str, Any],
    task_sha256: str,
    track: str,
    camera_names: tuple[str, ...],
    observation: dict[str, Any],
    layout: tuple[str, ...],
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> None:
    expected = {
        "task_scope": "single_task",
        "task_sha256": task_sha256,
        "track": track,
        "camera_names": list(camera_names),
        "camera_shapes": {
            name: list(observation["rgb"][name].shape) for name in camera_names
        },
        "depth_shapes": (
            {name: list(observation["depth"][name].shape) for name in camera_names}
            if track == "rgbd"
            else None
        ),
        "proprio_layout": list(layout),
        "proprio_size": int(observation["proprio"].size),
        "action_size": len(action_low),
        "action_low": action_low.tolist(),
        "action_high": action_high.tolist(),
        "preprocessing": POLICY_PREPROCESSING,
    }
    mismatches = [key for key, value in expected.items() if spec.get(key) != value]
    if mismatches:
        raise ValueError(f"Checkpoint input contract mismatch: {', '.join(mismatches)}")


def _relations(env: SceneGymEnv, commands: tuple[MoveCommand, ...]) -> tuple[bool, ...]:
    tolerance = MotionConfig().relation_tolerance
    return tuple(
        verify_relation(
            env, command.object, command.relation.value, command.target, tolerance
        )
        for command in commands
    )


def _rollout(
    task: TaskConfig,
    commands: tuple[MoveCommand, ...],
    policy: CheckpointPolicy,
    task_sha256: str,
    track: str,
    events: tuple[Any, ...],
    seed: int,
    max_steps: int,
    output: Path,
) -> dict[str, Any]:
    scene = replace(
        task.scene_config,
        seed=seed,
        controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
    )
    env: SceneGymEnv | None = None
    writer: Any = None
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    relation_trace: list[tuple[bool, ...]] = []
    scorer = CommandChecker(commands)
    held_trace: list[bool] = []
    status = "failed"
    failure: str | None = None
    layout: tuple[str, ...] = ()
    score: dict[str, Any] | None = None
    video_frame_count = 0
    action_low: list[float] | None = None
    action_high: list[float] | None = None
    try:
        created = make_scene_env(scene, horizon=max_steps)
        if not isinstance(created, SceneGymEnv):
            raise TypeError("Policy evaluation requires SceneGymEnv")
        env = created
        action_low = env.action_space.low.tolist()
        action_high = env.action_space.high.tolist()
        observation, _ = env.reset(seed=seed)
        if scene.cameras is None:
            raise ValueError("Checkpoint evaluation requires cameras")
        camera_names = scene.cameras.names
        layout = get_robot_state_layout(observation)
        projected = project_live_policy_observation(
            observation, camera_names, layout, events, 0, include_depth=track == "rgbd"
        )
        _validate_input_spec(
            policy.input_spec,
            task_sha256,
            track,
            camera_names,
            projected,
            layout,
            env.action_space.low,
            env.action_space.high,
        )
        policy.reset_episode()
        states.append(np.asarray(env.sim.get_state().flatten()).copy())
        relation_trace.append(_relations(env, commands))
        with gzip.open(output / "model.xml.gz", "wt", encoding="utf-8") as stream:
            stream.write(env.model.get_xml())
        writer = imageio.get_writer(output / "review.mp4", fps=scene.control_freq)
        writer.append_data(projected["rgb"][camera_names[0]])
        video_frame_count += 1
        for step in range(max_steps):
            projected = project_live_policy_observation(
                observation,
                camera_names,
                layout,
                events,
                step,
                include_depth=track == "rgbd",
            )
            action = validate_action(
                policy.act(projected), env.action_space.low, env.action_space.high
            )
            observation, _, terminated, truncated, _ = env.step(action)
            actions.append(action.copy())
            states.append(np.asarray(env.sim.get_state().flatten()).copy())
            relation_trace.append(_relations(env, commands))
            active = scorer.active_index
            held_trace.append(bool(is_object_grasped(env, commands[active].object)))
            scorer.observe(
                held_trace[-1],
                float(action[GRIPPER_CHANNEL]),
                relation_trace[-1][active],
                step + 1,
            )
            writer.append_data(observation[f"{camera_names[0]}_image"])
            video_frame_count += 1
            if scorer.is_complete or terminated or truncated:
                break
        score = scorer.result(relation_trace[-1])
        status = "complete"
    except Exception as error:
        LOGGER.exception("Policy evaluation failed for seed %d", seed)
        failure = f"{type(error).__name__}: {error}"
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
    np.savez_compressed(
        output / "trace.npz", states=np.asarray(states), actions=np.asarray(actions)
    )
    # A failed attempt never earns task success, even if its last relation is true.
    attempt = {
        "seed": seed,
        "status": status,
        "failure": failure,
        "action_count": len(actions),
        "state_count": len(states),
        "video_frame_count": video_frame_count,
        "robot_state_layout": list(layout),
        "action_low": action_low,
        "action_high": action_high,
        "instruction_events": [
            event.to_dict(index) for index, event in enumerate(events)
        ],
        "relation_trace": [list(row) for row in relation_trace],
        "held_trace": held_trace,
        "model_sha256": (
            _sha256(output / "model.xml.gz")
            if (output / "model.xml.gz").exists()
            else None
        ),
        "score": score,
    }
    _write_json(output / "result.json", attempt)
    return attempt


def evaluate(
    task_path: Path,
    checkpoint: Path,
    policy_reference: str,
    seeds_file: Path,
    max_steps: int,
    output: Path,
    track: str,
    schedule_file: Path | None,
) -> dict[str, Any]:
    """Run every fixed seed and save an auditable engineering evaluation bundle."""
    if max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    task_path = resolve_task_config(task_path)
    task = load_task_config(task_path)
    if not all(isinstance(command, MoveCommand) for command in task.commands):
        raise ValueError("The generic evaluator supports move commands only")
    commands = tuple(task.commands)
    seed_payload = json.loads(seeds_file.read_text(encoding="utf-8"))
    seeds = seed_payload["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("Frozen seeds must be a nonempty list of unique integers")
    schedule = (
        json.loads(schedule_file.read_text(encoding="utf-8"))["events"]
        if schedule_file is not None
        else None
    )
    events = validate_instruction_schedule(task, schedule, max_steps)
    task_hash = _sha256(task_path)
    checkpoint_hash = _sha256(checkpoint)
    policy = _load_policy(policy_reference, checkpoint)
    module_name = policy_reference.partition(":")[0]
    adapter_source = Path(inspect.getfile(importlib.import_module(module_name)))
    task_mapping = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    scene_reference = Path(task_mapping["scene_name"])
    if scene_reference.is_absolute():
        scene_path = scene_reference
    else:
        sibling = task_path.parent / scene_reference
        scene_path = (
            sibling
            if sibling.is_file()
            else resolve_scene_config(task_mapping["scene_name"])
        )
    scene_mapping = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
    scene_mapping["robot"]["controller"] = PANDAOMRON_JOINT_POSITION_CONTROLLER
    scene_id = scene_identifier(scene_mapping)
    output.mkdir(parents=True)
    shutil.copy2(task_path, output / "authored_task.yaml")
    shutil.copy2(scene_path, output / "scene.yaml")
    shutil.copy2(checkpoint, output / "checkpoint.bin")
    task_mapping["scene_name"] = "scene.yaml"
    (output / "task.yaml").write_text(
        yaml.safe_dump(task_mapping, sort_keys=False), encoding="utf-8"
    )
    shutil.copy2(seeds_file, output / "seeds.json")
    if schedule_file is not None:
        shutil.copy2(schedule_file, output / "instruction_schedule.json")
    _write_json(output / "execution_scene.json", scene_mapping)
    manifest = {
        "status": "evaluation",
        "task_sha256": task_hash,
        "bundle_task_sha256": _sha256(output / "task.yaml"),
        "scene_sha256": _sha256(scene_path),
        "scene_id": scene_id,
        "checkpoint_sha256": checkpoint_hash,
        "adapter_source_sha256": _sha256(adapter_source),
        "evaluator_source_sha256": _sha256(Path(__file__)),
        "projection_source_sha256": _sha256(
            Path(inspect.getfile(project_live_policy_observation))
        ),
        "scorer_source_sha256": _sha256(Path(inspect.getfile(CommandChecker))),
        "policy": policy_reference,
        "checkpoint_input_spec": policy.input_spec,
        "seeds": seeds,
        "max_steps": max_steps,
        "track": track,
        "instruction_events": [
            event.to_dict(index) for index, event in enumerate(events)
        ],
        "generic_score_version": GENERIC_SCORE_VERSION,
        "relation_tolerance_m": MotionConfig().relation_tolerance,
        "memory_score_version": None,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "robosuite_version": importlib.metadata.version("robosuite"),
        "mujoco_version": importlib.metadata.version("mujoco"),
        "controller": PANDAOMRON_JOINT_POSITION_CONTROLLER,
        "actual_action_low": None,
        "actual_action_high": None,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    _write_json(output / "manifest.json", manifest)
    results: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            episode_dir = output / f"seed_{seed}"
            episode_dir.mkdir()
            result = _rollout(
                task,
                commands,
                policy,
                task_hash,
                track,
                events,
                seed,
                max_steps,
                episode_dir,
            )
            results.append(result)
            with (output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, sort_keys=True) + "\n")
    finally:
        close = getattr(policy, "close", None)
        if close is not None:
            close()
    if _sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError("Checkpoint bytes changed during evaluation")
    observed_action_spaces = {
        (tuple(result["action_low"]), tuple(result["action_high"]))
        for result in results
        if result["action_low"] is not None
    }
    if len(observed_action_spaces) > 1:
        raise RuntimeError("Action space changed across frozen evaluation seeds")
    if observed_action_spaces:
        low, high = next(iter(observed_action_spaces))
        manifest["actual_action_low"] = list(low)
        manifest["actual_action_high"] = list(high)
        _write_json(output / "manifest.json", manifest)
    summary = {
        "planned": len(seeds),
        "attempted": len(results),
        "completed": sum(result["status"] == "complete" for result in results),
        "episode_success": sum(
            bool(result["score"] and result["score"]["episode_success"])
            for result in results
        ),
    }
    _write_json(output / "summary.json", summary)
    hashes = {
        str(path.relative_to(output)): _sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "integrity.json"
    }
    _write_json(output / "integrity.json", {"sha256": hashes})
    return summary


def main() -> None:
    """Parse the fixed-checkpoint evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--seeds-file", required=True, type=Path)
    parser.add_argument("--max-steps", default=DEFAULT_MAX_STEPS, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--track", choices=("rgb", "rgbd"), default="rgbd")
    parser.add_argument("--instruction-schedule", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = evaluate(
        args.task,
        args.checkpoint,
        args.policy,
        args.seeds_file,
        args.max_steps,
        args.output,
        args.track,
        args.instruction_schedule,
    )
    LOGGER.info("Policy evaluation summary: %s", result)


if __name__ == "__main__":
    main()
