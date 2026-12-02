"""Execute an ordered YAML task with the public pick-and-place skill."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles import (
    MotionConfig,
    NavigationExecutionError,
    NavigationSkill,
    PickPlaceSkill,
)
from robocasa_relations.task_config import NavigateCommand, load_task_config

LOGGER = logging.getLogger(__name__)


def run_pick_place_plan(task_reference: str | Path, seed: int) -> dict[str, Any]:
    """Run one YAML task and return results for each requested step."""
    task = load_task_config(task_reference)
    config = replace(
        task.scene_config,
        seed=seed,
        controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
    )
    motion_config = MotionConfig()
    horizon = len(task.commands) * (
        6 * motion_config.max_waypoint_steps + 2 * motion_config.gripper_max_steps
    ) + (410 if isinstance(task.commands[0], NavigateCommand) else 100)
    env = make_scene_env(config, horizon=horizon)
    if not isinstance(env, SceneGymEnv):
        raise TypeError("make_scene_env() did not return SceneGymEnv")
    results: list[dict[str, Any]] = []
    try:
        observation, _ = env.reset(seed=seed)
        skill = PickPlaceSkill(env, observation, seed=seed)
        navigation = NavigationSkill(env)
        for command in task.commands:
            if isinstance(command, NavigateCommand):
                try:
                    observation, navigation_outcome = navigation.navigate(
                        observation, command, len(results)
                    )
                except NavigationExecutionError as error:
                    navigation_outcome = error.outcome
                skill.observation = observation
                result = {
                    "command": str(command),
                    "success": navigation_outcome.score.success,
                    "executed_steps": navigation_outcome.executed_steps,
                    "navigation_score": navigation_outcome.score.to_dict(),
                    "base_xy_translation_m": (navigation_outcome.base_xy_translation_m),
                    "failure": None
                    if navigation_outcome.score.success
                    else "navigation pose outside target tolerance",
                }
            else:
                _, outcome = skill.pick_and_place(
                    command.object, command.relation, command.target
                )
                result = {
                    "command": str(command),
                    "success": outcome.success,
                    "executed_steps": outcome.executed_steps,
                    "failure": (
                        {
                            "stage": outcome.failure.stage.value,
                            "reason": outcome.failure.reason,
                        }
                        if outcome.failure is not None
                        else None
                    ),
                }
            results.append(result)
            LOGGER.info("%s: %s", command, "passed" if result["success"] else "failed")
            if not result["success"]:
                break
        return {
            "task": task.name,
            "scene": task.scene_name,
            "seed": seed,
            "success": len(results) == len(task.commands)
            and all(result["success"] for result in results),
            "steps": results,
            "motion_metrics": skill.motion.metrics.to_dict(config.control_freq),
        }
    finally:
        env.close()


def main() -> None:
    """Parse a YAML task, run the skill, and optionally save the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = run_pick_place_plan(args.task, args.seed)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Task %s: %s", result["task"], "passed" if result["success"] else "failed"
    )
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
