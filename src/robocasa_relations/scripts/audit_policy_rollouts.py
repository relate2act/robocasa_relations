"""Independently recompute saved checkpoint-rollout scores from N+1 states."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import inspect
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from robocasa_relations.data_collection.policy_projection import (
    project_live_policy_observation,
)
from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles.pick_place import MotionConfig, verify_relation
from robocasa_relations.policy_evaluation import GRIPPER_CHANNEL, CommandChecker
from robocasa_relations.scene_identity import scene_identifier
from robocasa_relations.task_config import MoveCommand, load_task_config

LOGGER = logging.getLogger(__name__)


def audit_rollouts(run_dir: Path) -> dict[str, Any]:
    """Verify artifact hashes, trace lengths, and independently restored scores."""
    integrity = json.loads((run_dir / "integrity.json").read_text(encoding="utf-8"))
    for name, expected in integrity["sha256"].items():
        actual = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    authored_inputs = {
        "authored_task.yaml": "task_sha256",
        "task.yaml": "bundle_task_sha256",
        "scene.yaml": "scene_sha256",
    }
    for name, digest_key in authored_inputs.items():
        if (
            hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
            != manifest[digest_key]
        ):
            raise ValueError(f"Bundled YAML hash disagrees: {name}")
    if (
        hashlib.sha256((run_dir / "checkpoint.bin").read_bytes()).hexdigest()
        != manifest["checkpoint_sha256"]
    ):
        raise ValueError("Bundled checkpoint differs from frozen checkpoint hash")
    from robocasa.scripts import evaluate_policy as evaluator_module

    sources = {
        "evaluator_source_sha256": Path(evaluator_module.__file__),
        "projection_source_sha256": Path(
            inspect.getfile(project_live_policy_observation)
        ),
        "scorer_source_sha256": Path(inspect.getfile(CommandChecker)),
    }
    adapter_module = importlib.import_module(manifest["policy"].partition(":")[0])
    sources["adapter_source_sha256"] = Path(inspect.getfile(adapter_module))
    for name, path in sources.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Evaluator source differs from frozen {name}")
    scene_snapshot = json.loads(
        (run_dir / "execution_scene.json").read_text(encoding="utf-8")
    )
    if scene_identifier(scene_snapshot) != manifest["scene_id"]:
        raise ValueError("Execution-scene identity disagrees with manifest")
    task = load_task_config(run_dir / "task.yaml")
    if not all(isinstance(command, MoveCommand) for command in task.commands):
        raise ValueError("Generic audit supports move commands only")
    commands = tuple(task.commands)
    checked = 0
    failed_attempts = 0
    max_restore_residual = 0.0
    attempt_rows = (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    if len(attempt_rows) != len(manifest["seeds"]):
        raise ValueError("Attempt denominator does not match frozen seeds")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["planned"] != len(manifest["seeds"]) or summary["attempted"] != len(
        attempt_rows
    ):
        raise ValueError("Summary denominator does not match attempts")
    for seed in manifest["seeds"]:
        episode_dir = run_dir / f"seed_{seed}"
        result = json.loads((episode_dir / "result.json").read_text(encoding="utf-8"))
        if result["seed"] != seed:
            raise ValueError(f"Saved result seed disagrees for {seed}")
        if json.loads(attempt_rows[manifest["seeds"].index(seed)]) != result:
            raise ValueError(f"Attempt log disagrees with seed {seed} result")
        with np.load(episode_dir / "trace.npz") as archive:
            states = np.asarray(archive["states"])
            actions = np.asarray(archive["actions"])
        if (
            len(states) != result["state_count"]
            or len(actions) != result["action_count"]
        ):
            raise ValueError(f"Trace counts disagree for seed {seed}")
        if result["status"] != "complete":
            failed_attempts += 1
            continue
        if len(states) != len(actions) + 1:
            raise ValueError(f"N+1 action/state alignment failed for seed {seed}")
        with imageio.get_reader(episode_dir / "review.mp4") as reader:
            actual_video_frames = reader.count_frames()
        if result["video_frame_count"] != len(states) or actual_video_frames != len(
            states
        ):
            raise ValueError(f"Video/state alignment failed for seed {seed}")
        model_path = episode_dir / "model.xml.gz"
        if (
            hashlib.sha256(model_path.read_bytes()).hexdigest()
            != result["model_sha256"]
        ):
            raise ValueError(f"Model snapshot hash disagrees for seed {seed}")
        scene = replace(
            task.scene_config,
            seed=seed,
            controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
        )
        created = make_scene_env(scene, horizon=manifest["max_steps"])
        if not isinstance(created, SceneGymEnv):
            raise TypeError("Rollout audit requires SceneGymEnv")
        env = created
        try:
            with gzip.open(
                episode_dir / "model.xml.gz", "rt", encoding="utf-8"
            ) as stream:
                model_xml = stream.read()
            raw_env = env.env
            raw_env.reset()
            raw_env.reset_from_xml_string(raw_env.edit_model_xml(model_xml))
            raw_env.sim.reset()
            scorer = CommandChecker(commands)
            held_trace = result["held_trace"]
            final_relations: tuple[bool, ...] = ()
            restored_relations: list[list[bool]] = []
            for state_index, state in enumerate(states):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                residual = float(
                    np.max(np.abs(np.asarray(env.sim.get_state().flatten()) - state))
                )
                max_restore_residual = max(max_restore_residual, residual)
                if residual > 1e-9:
                    raise ValueError(f"Saved-state restore residual at seed {seed}")
                final_relations = tuple(
                    verify_relation(
                        env,
                        command.object,
                        command.relation.value,
                        command.target,
                        MotionConfig().relation_tolerance,
                    )
                    for command in commands
                )
                restored_relations.append(list(final_relations))
                if state_index > 0 and not scorer.is_complete:
                    scorer.observe(
                        held_trace[state_index - 1],
                        float(actions[state_index - 1][GRIPPER_CHANNEL]),
                        final_relations[scorer.active_index],
                        state_index,
                    )
            if restored_relations != result["relation_trace"]:
                raise ValueError(f"Physical relation trace disagrees for seed {seed}")
            if scorer.result(final_relations) != result["score"]:
                raise ValueError(f"Restored-state score disagrees for seed {seed}")
            checked += 1
        finally:
            env.close()
    report = {
        "planned": len(manifest["seeds"]),
        "score_audited": checked,
        "failed_attempts": failed_attempts,
        "hashes_match": True,
        "state_action_alignment": True,
        "scores_match": True,
        "relation_traces_match": True,
        "scene_identity_match": True,
        "attempt_denominator_match": True,
        "maximum_restore_residual": max_restore_residual,
    }
    (run_dir / "independent_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    """Audit one fixed checkpoint evaluation bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Independent rollout audit: %s", audit_rollouts(args.run))


if __name__ == "__main__":
    main()
