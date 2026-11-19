"""Preflight and evaluate a frozen task suite with the planned oracle."""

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
    GroundTruthObjectDetector,
    get_object_contact_pairs,
)
from robocasa_relations.scripts.evaluate_motion_planner import evaluate_motion_planner
from robocasa_relations.task_config import TaskConfig
from robocasa_relations.task_suite import TaskTier, load_task_suite

LOGGER = logging.getLogger(__name__)


def evaluate_task_suite(
    suite_reference: str | Path,
    output_dir: str | Path,
    seeds: tuple[int, ...],
    *,
    tier: TaskTier | None = None,
    camera_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Preflight unique scenes and run every selected task over fixed seeds."""
    if not seeds:
        raise ValueError("At least one seed is required")
    suite = load_task_suite(suite_reference)
    entries = suite.select(tier)
    if not entries:
        tier_name = tier.value if tier is not None else "all"
        raise ValueError(
            f"Task suite '{suite.name}' has no tasks in tier '{tier_name}'"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "summary.json"
    summary: dict[str, Any] = {
        "suite": suite.name,
        "tier": tier.value if tier is not None else "all",
        "seeds": list(seeds),
        "preflight": [],
        "tasks": [],
        "aggregate": {},
    }

    scenes: dict[str, TaskConfig] = {}
    for entry in entries:
        scenes.setdefault(entry.task_config.scene_name, entry.task_config)
    for scene_name, task_config in scenes.items():
        LOGGER.info("Preflighting scene %s", scene_name)
        summary["preflight"].append(
            {
                "scene": scene_name,
                "seeds": _preflight_scene(task_config, seeds),
            }
        )
        _update_summary(summary, summary_path, len(entries), len(seeds))

    for entry in entries:
        LOGGER.info("Evaluating task %s (%s)", entry.task, entry.tier.value)
        task_record: dict[str, Any] = {
            "task": entry.task,
            "tier": entry.tier.value,
            "scene": entry.task_config.scene_name,
            "results": [],
        }
        try:
            task_record["results"] = evaluate_motion_planner(
                entry.task,
                output_path / entry.task,
                seeds,
                camera_names,
            )
        except Exception as error:
            LOGGER.exception("Task evaluation aborted for %s", entry.task)
            task_record["error"] = (
                error.to_dict() if hasattr(error, "to_dict") else str(error)
            )
        summary["tasks"].append(task_record)
        _update_summary(summary, summary_path, len(entries), len(seeds))
    return summary


def _preflight_scene(
    task_config: TaskConfig, seeds: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Check construction, contacts, and oracle-camera visibility for one scene."""
    results: list[dict[str, Any]] = []
    for seed in seeds:
        env: SceneGymEnv | None = None
        try:
            scene_config = replace(
                task_config.scene_config,
                seed=seed,
                controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
            )
            created_env = make_scene_env(scene_config, horizon=10)
            if not isinstance(created_env, SceneGymEnv):
                raise TypeError("make_scene_env() did not return SceneGymEnv")
            env = created_env
            observation, _ = env.reset(seed=seed)
            contacts = get_object_contact_pairs(env)
            camera_group = scene_config.cameras
            if camera_group is None or not camera_group.depth:
                raise ValueError("Scene preflight requires configured RGB-D cameras")
            detection_cameras = camera_group.names[:2]
            detector = GroundTruthObjectDetector(env)
            visible_cameras: dict[str, list[str]] = {}
            for object_config in scene_config.objects:
                visible_cameras[object_config.name] = []
                for camera_name in detection_cameras:
                    try:
                        detector.detect(
                            observation[f"{camera_name}_image"],
                            camera_name,
                            object_config.name,
                        )
                    except RuntimeError:
                        continue
                    visible_cameras[object_config.name].append(camera_name)
            invisible = sorted(
                name for name, cameras in visible_cameras.items() if not cameras
            )
            results.append(
                {
                    "seed": seed,
                    "success": not contacts and not invisible,
                    "contacts": [list(pair) for pair in contacts],
                    "invisible_objects": invisible,
                    "visible_cameras": visible_cameras,
                }
            )
        except Exception as error:
            LOGGER.exception(
                "Scene preflight failed for %s seed %d",
                task_config.scene_name,
                seed,
            )
            results.append(
                {
                    "seed": seed,
                    "success": False,
                    "error": (
                        error.to_dict() if hasattr(error, "to_dict") else str(error)
                    ),
                }
            )
        finally:
            if env is not None:
                env.close()
    return results


def _update_summary(
    summary: dict[str, Any],
    summary_path: Path,
    task_count: int,
    seed_count: int,
) -> None:
    results = [
        result for task in summary["tasks"] for result in task.get("results", [])
    ]
    preflight_results = [
        result for scene in summary["preflight"] for result in scene.get("seeds", [])
    ]
    summary["aggregate"] = {
        "expected_tasks": task_count,
        "completed_tasks": len(summary["tasks"]),
        "expected_rollouts": task_count * seed_count,
        "completed_rollouts": len(results),
        "successful_rollouts": sum(bool(result.get("success")) for result in results),
        "preflight_checks": len(preflight_results),
        "successful_preflight_checks": sum(
            bool(result.get("success")) for result in preflight_results
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_video_index(summary, summary_path.with_name("videos.md"))


def _write_video_index(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        f"# {summary['suite']} rollout videos",
        "",
        "| Task | Tier | Seed | Result | Video |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for task in summary["tasks"]:
        for result in task.get("results", []):
            video = result.get("video")
            video_link = "-"
            if video:
                relative_path = Path(task["task"]) / str(video)
                video_link = f"[open]({relative_path.as_posix()})"
            status = "pass" if result.get("success") else "fail"
            lines.append(
                f"| {task['task']} | {task['tier']} | {result['seed']} | "
                f"{status} | {video_link} |"
            )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Parse command-line arguments and evaluate the selected task-suite tier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Suite manifest path or name")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--tier", choices=("all", "core", "stretch"), default="all")
    parser.add_argument("--cameras", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    tier = None if args.tier == "all" else TaskTier(args.tier)
    summary = evaluate_task_suite(
        args.suite,
        args.output,
        tuple(args.seeds),
        tier=tier,
        camera_names=tuple(args.cameras) if args.cameras else None,
    )
    aggregate = summary["aggregate"]
    LOGGER.info(
        "Successful rollouts: %d/%d",
        aggregate["successful_rollouts"],
        aggregate["expected_rollouts"],
    )
    preflight_passed = (
        aggregate["successful_preflight_checks"] == aggregate["preflight_checks"]
    )
    rollouts_passed = aggregate["successful_rollouts"] == aggregate["expected_rollouts"]
    if not preflight_passed or not rollouts_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
