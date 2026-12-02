"""Validate, preview, and collect an authored scene/task YAML pair."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES

from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles import (
    GroundTruthObjectDetector,
    get_object_contact_pairs,
)
from robocasa_relations.scene_config import SceneConfigError, resolve_scene_config
from robocasa_relations.scripts.collect_task_demos import collect_task_demos
from robocasa_relations.scripts.run_pick_place_plan import run_pick_place_plan
from robocasa_relations.task_config import (
    NavigateCommand,
    TaskConfig,
    TaskConfigError,
    TaskRelation,
    load_task_config,
    resolve_task_config,
)

LOGGER = logging.getLogger(__name__)
COMMAND_INDEX = re.compile(r"(?:[Cc]ommand at index|command index) (\d+)")
OBJECT_NAME = re.compile(r"[Oo]bject '([^']+)'")
FIELD_NAME = re.compile(r"field '([^']+)'")
UNKNOWN_FIELDS = re.compile(r"Unknown field\(s\) in [^:]+: ([^,]+)")


def _diagnostic(kind: str, field: str, message: str, source: Path) -> dict[str, str]:
    return {"kind": kind, "file": str(source), "field": field, "message": message}


def _error_field(message: str) -> str:
    command = COMMAND_INDEX.search(message)
    obj = OBJECT_NAME.search(message)
    named_field = FIELD_NAME.search(message)
    unknown_field = UNKNOWN_FIELDS.search(message)
    suffix = (
        named_field.group(1)
        if named_field
        else unknown_field.group(1)
        if unknown_field
        else None
    )
    if command:
        base = f"commands[{command.group(1)}]"
        return f"{base}.{suffix}" if suffix else base
    if obj:
        return f"objects.{obj.group(1)}"
    if suffix:
        return suffix
    if "commands" in message.lower() or "command" in message.lower():
        return "commands"
    for section in ("workspace", "cameras", "objects", "robot", "scene"):
        if section in message.lower():
            return section
    return "scene/task YAML"


def _scene_path(task_path: Path, scene_reference: str) -> Path:
    candidate = Path(scene_reference).expanduser()
    if not candidate.is_absolute():
        local = task_path.parent / candidate
        candidate = local if local.is_file() else resolve_scene_config(scene_reference)
    return candidate


def _static_checks(task: TaskConfig, task_path: Path) -> list[dict[str, str]]:
    """Check declared relation types that have an unambiguous category constraint."""
    issues: list[dict[str, str]] = []
    objects = {obj.name: obj for obj in task.scene_config.objects}
    for index, command in enumerate(task.commands):
        if isinstance(command, NavigateCommand):
            continue
        if command.relation is not TaskRelation.IN:
            continue
        target = objects[command.target]
        registries = OBJ_CATEGORIES[target.object_type].values()
        if not any("receptacle" in registry.types for registry in registries):
            issues.append(
                _diagnostic(
                    "relation_incompatibility",
                    f"commands[{index}].target",
                    f"'{command.target}' has category '{target.object_type}', "
                    "which is not a receptacle for relation 'in'",
                    task_path,
                )
            )
    return issues


def _preflight(
    task: TaskConfig, seed: int, preview_path: Path | None
) -> dict[str, Any]:
    """Construct one sampled scene and check contacts and configured camera views."""
    scene = replace(
        task.scene_config,
        seed=seed,
        controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
    )
    env: SceneGymEnv | None = None
    try:
        created = make_scene_env(scene, horizon=10)
        if not isinstance(created, SceneGymEnv):
            raise TypeError("make_scene_env() did not return SceneGymEnv")
        env = created
        observation, _ = env.reset(seed=seed)
        cameras = scene.cameras
        if cameras is None or not cameras.depth:
            raise ValueError("Scene requires RGB-D cameras for skill localization")
        preview_seconds: float | None = None
        if preview_path is not None:
            preview_started = time.monotonic()
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(observation[f"{cameras.names[0]}_image"]).save(preview_path)
            preview_seconds = time.monotonic() - preview_started
        detector = GroundTruthObjectDetector(env)
        visible: dict[str, list[str]] = {}
        for obj in scene.objects:
            visible[obj.name] = []
            for camera in cameras.names[:2]:
                try:
                    detector.detect(observation[f"{camera}_image"], camera, obj.name)
                except RuntimeError:
                    continue
                visible[obj.name].append(camera)
        contacts = [list(pair) for pair in get_object_contact_pairs(env)]
        invisible = sorted(name for name, views in visible.items() if not views)
        return {
            "success": not contacts and not invisible,
            "seed": seed,
            "contacts": contacts,
            "invisible_objects": invisible,
            "visible_cameras": visible,
            "preview_seconds": preview_seconds,
        }
    except Exception as error:
        LOGGER.exception("Scene preflight failed at seed %d", seed)
        return {"success": False, "seed": seed, "error": str(error)}
    finally:
        if env is not None:
            env.close()


def validate_task(
    task_reference: str | Path,
    seed: int,
    *,
    preview_path: Path | None = None,
    probe: bool = False,
) -> dict[str, Any]:
    """Return separate schema, physical preflight, and optional oracle results."""
    started = time.monotonic()
    try:
        task_path = resolve_task_config(task_reference)
    except TaskConfigError as error:
        return {
            "task_file": str(task_reference),
            "seed": seed,
            "diagnostics": [
                _diagnostic("schema", "task", str(error), Path(task_reference))
            ],
            "preflight": None,
            "oracle_probe": None,
            "timings_seconds": {"total": time.monotonic() - started},
            "success": False,
        }
    report: dict[str, Any] = {
        "task_file": str(task_path),
        "seed": seed,
        "diagnostics": [],
        "preflight": None,
        "oracle_probe": None,
        "timings_seconds": {},
    }
    try:
        task = load_task_config(task_path)
    except (TaskConfigError, SceneConfigError, ValueError) as error:
        message = str(error)
        field = _error_field(message)
        source = task_path
        if "references an invalid scene" in message:
            try:
                task_mapping = yaml.safe_load(task_path.read_text(encoding="utf-8"))
                source = _scene_path(task_path, task_mapping["scene_name"])
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                pass
        report["diagnostics"].append(_diagnostic("schema", field, message, source))
        report["success"] = False
        report["timings_seconds"]["total"] = time.monotonic() - started
        return report
    report["diagnostics"].extend(_static_checks(task, task_path))
    report["timings_seconds"]["static"] = time.monotonic() - started
    if report["diagnostics"]:
        report["success"] = False
        report["timings_seconds"]["total"] = time.monotonic() - started
        return report

    preflight_started = time.monotonic()
    report["preflight"] = _preflight(task, seed, preview_path)
    report["timings_seconds"]["preflight"] = time.monotonic() - preflight_started
    if report["preflight"].get("preview_seconds") is not None:
        report["timings_seconds"]["preview_write"] = report["preflight"][
            "preview_seconds"
        ]
    if not report["preflight"]["success"]:
        scene_path = _scene_path(task_path, task.scene_name)
        preflight = report["preflight"]
        if preflight.get("contacts"):
            report["diagnostics"].append(
                _diagnostic(
                    "workspace",
                    "objects",
                    f"Initial contacts: {preflight['contacts']}",
                    scene_path,
                )
            )
        if preflight.get("invisible_objects"):
            report["diagnostics"].append(
                _diagnostic(
                    "visibility",
                    "cameras",
                    "Objects invisible in the first two cameras: "
                    f"{preflight['invisible_objects']}",
                    scene_path,
                )
            )
        if preflight.get("error"):
            kind = (
                "workspace"
                if "workspace" in preflight["error"].lower()
                or "placement" in preflight["error"].lower()
                else "scene_preflight"
            )
            report["diagnostics"].append(
                _diagnostic(kind, "scene", preflight["error"], scene_path)
            )
    if probe and report["preflight"]["success"]:
        probe_started = time.monotonic()
        try:
            report["oracle_probe"] = run_pick_place_plan(task_path, seed)
        except Exception as error:
            LOGGER.exception("Oracle probe failed at seed %d", seed)
            report["oracle_probe"] = {
                "success": False,
                "seed": seed,
                "error": str(error),
            }
        report["timings_seconds"]["oracle_probe"] = time.monotonic() - probe_started
        if not report["oracle_probe"]["success"]:
            failed_steps = [
                step
                for step in report["oracle_probe"].get("steps", [])
                if not step["success"]
            ]
            detail = (
                failed_steps[0]["failure"]
                if failed_steps
                else report["oracle_probe"].get("error")
            )
            report["diagnostics"].append(
                _diagnostic("oracle_reachability", "commands", str(detail), task_path)
            )
    report["success"] = not report["diagnostics"]
    report["timings_seconds"]["total"] = time.monotonic() - started
    return report


def _copy_pair(task_reference: str | Path, bundle: Path) -> Path:
    task_path = resolve_task_config(task_reference)
    raw_task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    source_scene = _scene_path(task_path, raw_task["scene_name"])
    (bundle / "scene.yaml").write_text(
        source_scene.read_text(encoding="utf-8"), encoding="utf-8"
    )
    raw_task["scene_name"] = "scene.yaml"
    bundled_task = bundle / "task.yaml"
    bundled_task.write_text(yaml.safe_dump(raw_task, sort_keys=False), encoding="utf-8")
    return bundled_task


def run_workflow(
    task_reference: str | Path, bundle: Path, seed: int, num_demos: int
) -> dict[str, Any]:
    """Build one reproducible bundle from authoring through verified collection."""
    if bundle.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {bundle}")
    if num_demos <= 0:
        raise ValueError("num_demos must be positive")
    bundle.mkdir(parents=True)
    task_path = _copy_pair(task_reference, bundle)
    report = validate_task(
        task_path, seed, preview_path=bundle / "preview.png", probe=True
    )
    (bundle / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        "task": "task.yaml",
        "scene": "scene.yaml",
        "validation": "validation.json",
        "preview": "preview.png" if (bundle / "preview.png").is_file() else None,
        "base_seed": seed,
        "requested_demos": num_demos,
        "dataset": "dataset",
        "attempt_log": "attempts.jsonl",
        "replay_instructions": "REPLAY.md",
        "status": "validation_failed" if not report["success"] else "collecting",
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    if not report["success"]:
        return manifest
    collection_started = time.monotonic()
    try:
        collected = collect_task_demos(
            task_path,
            bundle / "dataset",
            num_demos,
            seed,
            oracle_mode="skill",
            attempt_log=bundle / "attempts.jsonl",
        )
        manifest["collected_demos"] = collected
        manifest["status"] = "complete"
    except Exception as error:
        LOGGER.exception("Collection failed for authored task")
        manifest["status"] = "collection_failed"
        manifest["error"] = str(error)
    manifest["collection_seconds"] = time.monotonic() - collection_started
    attempts_path = bundle / "attempts.jsonl"
    if attempts_path.is_file():
        attempts = [
            json.loads(line)
            for line in attempts_path.read_text(encoding="utf-8").splitlines()
        ]
        manifest["attempted_seeds"] = [item["seed"] for item in attempts]
        manifest["accepted_seeds"] = [
            item["seed"] for item in attempts if item["success"]
        ]
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    replay_command = (
        "python -m robocasa_relations.scripts.replay_task_demo "
        f"{bundle / 'dataset'} --episode 0 --video {bundle / 'replay.mp4'}"
    )
    (bundle / "REPLAY.md").write_text(
        "# Replay this authored task\n\n"
        "Run from the repository root with the `robosuite` conda environment:\n\n"
        f"`{replay_command}`\n\n"
        "Use `--actions` to measure action replay divergence. The dataset contains "
        "successful episodes only; see `attempts.jsonl` for failed seeds.\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """Run the authoring validation or complete collection workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser(
        "validate", help="Validate and optionally probe one seed"
    )
    validate.add_argument("--task", required=True)
    validate.add_argument("--seed", required=True, type=int)
    validate.add_argument("--output", required=True, type=Path)
    validate.add_argument("--preview", type=Path)
    validate.add_argument("--probe", action="store_true")
    run = subparsers.add_parser("run", help="Validate, preview, probe, and collect")
    run.add_argument("--task", required=True)
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--num-demos", required=True, type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "validate":
        result = validate_task(
            args.task, args.seed, preview_path=args.preview, probe=args.probe
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        result = run_workflow(args.task, args.output, args.seed, args.num_demos)
    LOGGER.info("Authoring result: %s", result)
    if not result.get("success", result.get("status") == "complete"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
