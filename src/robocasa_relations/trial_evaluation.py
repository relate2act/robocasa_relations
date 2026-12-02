"""Run a policy on the published evaluation trials of RoboCasa-Relations and score it.

Each row of ``<root>/trials/<split>.jsonl`` is one trial. Its scene is the published
initial state of its episode (``model.xml.gz`` and row 0 of ``states.npz``), loaded into
the benchmark's environment. The policy acts with native joint-position actions (the
``action_joint`` layout of the frame table) until every command has been completed in
order or ``MAX_STEPS`` steps have passed. A command is completed by a grasp of its
source, then a release after an opening gripper command, then its relation
(``CommandChecker``). The policy's sampling is seeded with the trial's ``seed`` plus the
user's inference seed.

A policy is any class with this interface (``TrialPolicy``), named as ``module:Class``:

    class MyPolicy:
        def __init__(self, checkpoint: str | None) -> None: ...
        def reset(self, trial: dict, seed: int) -> None: ...   # before each trial
        def act(self, observation: dict[str, np.ndarray]) -> np.ndarray: ...  # (13,)

``observation`` holds the robot state (``robot0_*``) and the pose of every scene object
(``<object>_pos``, ``<object>_quat``) after the last step. ``ReplayPolicy`` replays the
recorded actions of the trial's episode.

    python -m robocasa_relations.trial_evaluation --root <dataset root> \\
        --split test_id --policy my_package.my_module:MyPolicy \\
        --checkpoint model.pt --output results/ \\
        --asset-root auto

Per-trial results go to ``<output>/<split>/<trial>.json`` (an existing one is skipped,
so a rerun resumes) and the rates to ``<output>/<split>/summary.json``.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import logging
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from robocasa_relations.example_env import _base_yaw, make_scene_env
from robocasa_relations.oracles.pick_place import (
    MotionConfig,
    is_object_grasped,
    verify_relation,
)
from robocasa_relations.policy_evaluation import GRIPPER_CHANNEL, CommandChecker
from robocasa_relations.scene_config import SceneConfig
from robocasa_relations.task_config import MoveCommand, TaskRelation

LOGGER = logging.getLogger(__name__)
MAX_STEPS = 3200
ACTION_SIZE = 13
SPLITS = ("test_id", "test_style", "test_layout", "test_both", "order", "composition")
# Packages whose assets the model xml files name as
# ``$PKG_ROOT/<package>/models/assets/...`` (published scenes; ``$PKG_ROOT`` stands for
# the directory that contains the package) or by their recorded absolute path.
ASSET_PACKAGES = ("robosuite", "robocasa")
AUTO_ASSET_ROOT = "auto"


class TrialPolicy(Protocol):
    """The policy interface of the trial evaluator."""

    def reset(self, trial: dict[str, Any], seed: int) -> None:
        """Prepare for a trial (a trial table row); seed any sampling with ``seed``."""

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Return one native joint-position action of shape ``(13,)``."""


def read_trials(root: Path, split: str) -> list[dict[str, Any]]:
    """Read the trial table of a split."""
    path = root / "trials" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def episode_directory(root: Path, trial: dict[str, Any]) -> Path:
    """The ``extras`` directory of a trial's episode."""
    return root / trial["group"] / "extras" / f"episode_{trial['episode_index']:06d}"


def parse_asset_roots(values: list[str]) -> dict[str, str]:
    """Local package directories for the model's asset paths (``auto``, ``PKG=DIR``)."""
    roots: dict[str, str] = {}
    for value in values:
        if value == AUTO_ASSET_ROOT:
            for package in ASSET_PACKAGES:
                module = importlib.import_module(package)
                roots[package] = str(Path(module.__file__).parent)
            continue
        package, separator, directory = value.partition("=")
        if not separator or package not in ASSET_PACKAGES:
            raise ValueError(f"--asset-root expects auto or PACKAGE=DIR: {value!r}")
        roots[package] = str(Path(directory).expanduser().absolute())
    return roots


def remap_asset_paths(model_xml: str, roots: dict[str, str]) -> str:
    """Point the asset paths of a model xml at local package directories.

    Any prefix before ``<package>/models/assets/`` is replaced by the package's
    directory: the placeholder ``$PKG_ROOT`` of the published scenes or a recorded
    absolute path.
    """
    for package, directory in roots.items():
        replacement = f'"{directory}/models/assets/'
        model_xml = re.sub(
            rf'"[^"]*/{package}/models/assets/',
            lambda _match, text=replacement: text,
            model_xml,
        )
    return model_xml


def build_trial_env(
    episode_dir: Path, asset_roots: dict[str, str], horizon: int
) -> tuple[Any, dict[str, np.ndarray]]:
    """Build the environment of an episode and restore its stored initial state."""
    scene_mapping = json.loads((episode_dir / "scene.json").read_text())
    scene = replace(SceneConfig.from_dict(scene_mapping), cameras=None)
    env = make_scene_env(scene, horizon=horizon)
    with gzip.open(episode_dir / "model.xml.gz", "rt", encoding="utf-8") as stream:
        model_xml = remap_asset_paths(stream.read(), asset_roots)
    with np.load(episode_dir / "states.npz") as archive:
        initial_state = np.asarray(archive["states"][0])
    simulator = env.env
    simulator.reset()
    simulator.reset_from_xml_string(simulator.edit_model_xml(model_xml))
    simulator.sim.reset()
    simulator.sim.set_state_from_flattened(initial_state)
    simulator.sim.forward()
    observation = env._filter_observation(
        simulator._get_observations(force_update=True)
    )
    env.robot_yaw_at_start = _base_yaw(observation)
    return env, observation


def _move_commands(trial: dict[str, Any]) -> tuple[MoveCommand, ...]:
    return tuple(
        MoveCommand(
            object=command["object"],
            relation=TaskRelation(command["relation"]),
            target=command["target"],
        )
        for command in trial["commands"]
    )


def _relation_holds(env: Any, command: MoveCommand, tolerance: float) -> bool:
    return bool(
        verify_relation(
            env, command.object, command.relation.value, command.target, tolerance
        )
    )


def run_trial(
    root: Path,
    trial: dict[str, Any],
    policy: TrialPolicy,
    inference_seed: int,
    asset_roots: dict[str, str],
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Run one trial and return its record.

    Args:
        root: Dataset root.
        trial: A row of the trial table.
        policy: The policy.
        inference_seed: Added to the trial's seed.
        asset_roots: Local package directories for the recorded asset paths.
        max_steps: Step budget.

    Returns:
        The trial's identity, ``success``, ``subtask_fraction``, the grasp, release and
        completion step of every command, the final relations and the step count.
    """
    started = time.monotonic()
    seed = trial["seed"] + inference_seed
    np.random.seed(seed % 2**32)
    commands = _move_commands(trial)
    tolerance = MotionConfig().relation_tolerance
    env, observation = build_trial_env(
        episode_directory(root, trial), asset_roots, max_steps + 10
    )
    try:
        policy.reset(trial, seed)
        checker = CommandChecker(commands)
        steps = 0
        while steps < max_steps and not checker.is_complete:
            action = np.asarray(policy.act(observation), dtype=np.float64)
            if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
                raise ValueError(
                    f"Policy action must be finite with shape (13,): {action}"
                )
            observation, _, _, _, _ = env.step(action)
            steps += 1
            active = commands[checker.active_index]
            checker.observe(
                held=bool(is_object_grasped(env, active.object)),
                gripper_command=float(action[GRIPPER_CHANNEL]),
                relation_holds=_relation_holds(env, active, tolerance),
                tick=steps,
            )
        final = tuple(_relation_holds(env, command, tolerance) for command in commands)
        score = checker.result(final)
    finally:
        env.close()
    return {
        "split": trial["split"],
        "trial": trial["trial"],
        "task": trial["task"],
        "commands": trial["commands"],
        "seed": seed,
        "success": score["episode_success"],
        "subtask_fraction": score["subtask_fraction"],
        "grasp_steps": score["grasp_ticks"],
        "release_steps": score["release_ticks"],
        "completion_steps": score["completion_ticks"],
        "final_relations": score["final_relations"],
        "steps": steps,
        "wall_seconds": time.monotonic() - started,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Success rate and mean subtask success, overall and per command count."""

    def rates(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "trials": len(group),
            "successes": sum(record["success"] for record in group),
            "success_rate": float(np.mean([record["success"] for record in group])),
            "subtask_success": float(
                np.mean([record["subtask_fraction"] for record in group])
            ),
        }

    counts = sorted({len(record["commands"]) for record in records})
    return {
        "all": rates(records),
        "by_command_count": {
            str(count): rates([r for r in records if len(r["commands"]) == count])
            for count in counts
        },
    }


class ReplayPolicy:
    """Replays the recorded ``action_joint`` of the episode, then repeats the last."""

    def __init__(self, checkpoint: str | None = None, root: Path | None = None) -> None:
        """``root`` is the dataset root; ``checkpoint`` is unused."""
        self.root = root
        self.actions = np.zeros((0, ACTION_SIZE))
        self.step = 0

    def reset(self, trial: dict[str, Any], seed: int) -> None:
        """Load the recorded actions of the trial's episode."""
        group = self.root / trial["group"]
        for path in sorted((group / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(
                path,
                columns=["episode_index", "action_joint"],
                filters=[("episode_index", "=", trial["episode_index"])],
            )
            if table.num_rows:
                self.actions = np.asarray(table["action_joint"].to_pylist(), np.float64)
                break
        self.step = 0

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """The next recorded action; the last one once they run out."""
        action = self.actions[min(self.step, len(self.actions) - 1)]
        self.step += 1
        return action


def load_policy(reference: str, checkpoint: str | None, root: Path) -> TrialPolicy:
    """Instantiate ``module:Class`` with the checkpoint (and the root for replay)."""
    module_name, _, class_name = reference.partition(":")
    policy_class = getattr(importlib.import_module(module_name), class_name)
    if policy_class is ReplayPolicy:
        return ReplayPolicy(checkpoint, root)
    return policy_class(checkpoint)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=1))
    os.replace(temporary, path)


def evaluate_split(
    root: Path,
    split: str,
    policy: TrialPolicy,
    output: Path,
    inference_seed: int = 0,
    asset_roots: dict[str, str] | None = None,
    trial_names: list[str] | None = None,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Run the trials of a split that have no result yet and write the summary.

    Args:
        root: Dataset root.
        split: One of ``SPLITS``.
        policy: The policy.
        output: Results directory; trials go to ``<output>/<split>/<trial>.json``.
        inference_seed: Added to every trial's seed.
        asset_roots: Local package directories for the recorded asset paths.
        trial_names: Only these trials (smoke tests); all by default.
        max_steps: Step budget per trial.

    Returns:
        The summary of every trial result of the split in ``output``.
    """
    directory = output / split
    directory.mkdir(parents=True, exist_ok=True)
    trials = read_trials(root, split)
    if trial_names:
        trials = [trial for trial in trials if trial["trial"] in trial_names]
    LOGGER.info("%s: %d trials", split, len(trials))
    records = []
    for trial in tqdm(trials, desc=split):
        path = directory / f"{trial['trial']}.json"
        if not path.exists():
            record = run_trial(
                root, trial, policy, inference_seed, asset_roots or {}, max_steps
            )
            _write_json(path, record)
            LOGGER.info("%s success=%s", trial["trial"], record["success"])
        records.append(json.loads(path.read_text()))
    summary = {"split": split, "inference_seed": inference_seed, **summarize(records)}
    _write_json(directory / "summary.json", summary)
    LOGGER.info("%s: success rate %.3f", split, summary["all"]["success_rate"])
    return summary


def main() -> None:
    """Evaluate a policy on one split of the published trials."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="Dataset root")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--policy", required=True, help="module:Class")
    parser.add_argument("--checkpoint", help="Passed to the policy's constructor")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inference-seed", type=int, default=0)
    parser.add_argument(
        "--asset-root",
        action="append",
        default=[],
        help="auto, or PACKAGE=DIR (robosuite, robocasa); repeatable; resolves the "
        "$PKG_ROOT asset paths of the published scenes",
    )
    parser.add_argument("--trials", nargs="+", help="Only these trial names")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    arguments = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    policy = load_policy(arguments.policy, arguments.checkpoint, arguments.root)
    evaluate_split(
        arguments.root,
        arguments.split,
        policy,
        arguments.output,
        arguments.inference_seed,
        parse_asset_roots(arguments.asset_root),
        arguments.trials,
        arguments.max_steps,
    )


if __name__ == "__main__":
    # Run the imported module's main, so ``module:Class`` references to this module's
    # classes (``ReplayPolicy``) name the same objects.
    from robocasa_relations import trial_evaluation

    trial_evaluation.main()
