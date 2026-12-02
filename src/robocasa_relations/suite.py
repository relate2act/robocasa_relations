"""Per-demo scene and task configs for the suite, with a manifest per task.

Every demo of every base task gets its own stem ``<prefix><task>__d<NNN>``: a
scene yaml and a task yaml in ``config_dir``, so the collector runs one demo per stem.
The bundled scene is copied with the demo's layout, style and island fixture, and its
cameras are replaced by the island-anchored rig of :mod:`robocasa_relations.camera_rig`.
Layout and style are drawn from a generator seeded by ``(demo, DRAW_KEY_PREFIX+task)``;
the demo seed is ``SEED_BASE + 1000 * task_index + demo``, with the index from
``seed_indices``. The draw only generates new scenes: a published scene is defined by
its stored metadata (``layout`` and ``style`` of ``meta/manifest.jsonl`` and the trial
tables, ``scene.layout_id`` and ``scene.style_id`` of ``scene.json``), never by a key.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robocasa_relations.camera_rig import (
    ISLANDS,
    WORKSPACE_FORWARD_RANGE_M,
    WORKSPACE_LATERAL_HALF_M,
    SideLowSpec,
    build_camera_group,
)
from robocasa_relations.feasibility import exit_if_infeasible, find_infeasible_tasks
from robocasa_relations.manifest import (
    BASE_FAMILY,
    FAMILY_SPLIT_COUNTS,
    TEST_LAYOUT_SPLITS,
    TEST_LAYOUTS,
    TEST_STYLE_SPLITS,
    TEST_STYLES,
    TRAIN_LAYOUTS,
    TRAIN_STYLES,
    ManifestEntry,
    write_manifest,
)
from robocasa_relations.scene_config import SCENE_CONFIG_DIRECTORY
from robocasa_relations.seed_indices import TASK_SEED_INDICES
from robocasa_relations.start_poses import EDGE_DOWN_START_JOINTS, START_POSES
from robocasa_relations.task_config import TASK_CONFIG_DIRECTORY

LOGGER = logging.getLogger(__name__)
SEED_BASE = 2_000_000
SEED_STRIDE = 1000
BASE_TASK_PATTERN = "[1-4]step_*_scene.yaml"
DRAW_KEY_PREFIX = "draw_"


def list_base_tasks() -> list[str]:
    """Return the bundled base task names in a fixed order."""
    return sorted(
        re.sub(r"_scene$", "", path.stem)
        for path in SCENE_CONFIG_DIRECTORY.glob(BASE_TASK_PATTERN)
    )


def draw_layout_and_style(
    task: str, demo: int, split: str, key_prefix: str = DRAW_KEY_PREFIX
) -> tuple[int, int]:
    """Draw the layout and style of one new demo according to its split.

    Args:
        task: Task name.
        demo: Demo index within the task.
        split: Split of the demo, which picks the layout and style pools.
        key_prefix: Prefix of the task name in the generator's seed key.
    """
    generator = np.random.default_rng([0, demo, *(key_prefix + task).encode()])
    layouts = TEST_LAYOUTS if split in TEST_LAYOUT_SPLITS else TRAIN_LAYOUTS
    styles = TEST_STYLES if split in TEST_STYLE_SPLITS else TRAIN_STYLES
    return int(generator.choice(layouts)), int(generator.choice(styles))


def build_demo_configs(
    task: str,
    stem: str,
    layout: int,
    style: int,
    seed: int,
    *,
    start_joints: tuple[float, ...] | None = EDGE_DOWN_START_JOINTS,
    lateral_half_range: float | None = None,
    side_low_spec: SideLowSpec | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the scene and task mappings of one demo.

    Args:
        task: Bundled base task name.
        stem: Name of this demo's configs.
        layout: Layout id with an entry in the camera rig's island table.
        style: RoboCasa style id.
        seed: Demo seed.
        start_joints: Robot start joints (default edge_down), or None to keep the
            bundled scene's.
        lateral_half_range: Half of the workspace's lateral range in meters, or None
            for the camera rig's default. The forward range is always the rig's, so
            the cameras, the sampler and the oracle share one workspace.
        side_low_spec: Fit parameters of the ``side_low`` camera, or None for the
            rig default.
    """
    scene = yaml.safe_load((SCENE_CONFIG_DIRECTORY / f"{task}_scene.yaml").read_text())
    fixture = ISLANDS[layout].fixture
    scene["scene"]["layout_id"] = layout
    scene["scene"]["style_id"] = style
    scene["robot"]["base_fixture"] = fixture
    scene["workspace"]["fixture"] = fixture
    scene["robot"]["base_offset"] = ISLANDS[layout].base_offset_m
    if start_joints is not None:
        scene["robot"]["start_joints"] = list(start_joints)
    if lateral_half_range is None:
        lateral_half_range = WORKSPACE_LATERAL_HALF_M
    scene["workspace"]["forward_range"] = list(WORKSPACE_FORWARD_RANGE_M)
    scene["workspace"]["lateral_range"] = [-lateral_half_range, lateral_half_range]
    cameras = scene["cameras"]
    scene["cameras"] = build_camera_group(
        layout,
        width=cameras["width"],
        height=cameras["height"],
        depth=cameras["depth"],
        lateral_half_range=lateral_half_range,
        side_low_spec=side_low_spec,
    )
    scene["seed"] = seed
    task_config = yaml.safe_load((TASK_CONFIG_DIRECTORY / f"{task}.yaml").read_text())
    task_config["name"] = stem
    task_config["scene_name"] = f"{stem}_scene.yaml"
    task_config["seed"] = seed
    scene["placement_commands"] = placement_commands(task_config["commands"])
    return scene, task_config


def placement_commands(commands: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return the command fields the scene's placement sampler constrains on."""
    return [
        {key: command[key] for key in ("object", "relation", "target")}
        for command in commands
    ]


DemoBuilder = Callable[[str, int, int, int], tuple[dict[str, Any], dict[str, Any]]]


def generate_task(
    task: str,
    task_index: int,
    config_dir: Path,
    *,
    family: str = BASE_FAMILY,
    build: DemoBuilder | None = None,
    prefix: str = "",
    demos_per_split: dict[str, int] | None = None,
    force_layout: int | None = None,
    start_joints: tuple[float, ...] | None = EDGE_DOWN_START_JOINTS,
    lateral_half_range: float | None = None,
) -> list[ManifestEntry]:
    """Write the configs of every demo of one task and return its manifest entries.

    Args:
        task: Task name (the manifest key and the stem body).
        task_index: Index used in the demo seed.
        config_dir: Directory receiving the scene and task yamls.
        family: Task family, which fixes the splits and their sizes.
        build: ``(stem, layout, style, seed)`` to scene and task mappings; defaults to
            the bundled base task of the same name.
        prefix: Prefix of every stem (smoke stems).
        demos_per_split: Override of the family's split sizes.
        force_layout: Use this layout for every demo (smoke stems).
        start_joints: Robot start joints for every demo, or None for the scene's own.
        lateral_half_range: Workspace lateral half range in meters, or None for 0.5.
    """
    counts = demos_per_split or FAMILY_SPLIT_COUNTS[family]
    entries: list[ManifestEntry] = []
    demo = 0
    for split, count in counts.items():
        for _ in range(count):
            layout, style = draw_layout_and_style(task, demo, split)
            layout = force_layout if force_layout is not None else layout
            stem = f"{prefix}{task}__d{demo:03d}"
            seed = SEED_BASE + SEED_STRIDE * task_index + demo
            scene, task_config = (
                build(stem, layout, style, seed)
                if build is not None
                else build_demo_configs(
                    task,
                    stem,
                    layout,
                    style,
                    seed,
                    start_joints=start_joints,
                    lateral_half_range=lateral_half_range,
                )
            )
            (config_dir / f"{stem}_scene.yaml").write_text(
                yaml.safe_dump(scene, sort_keys=False)
            )
            (config_dir / f"{stem}.yaml").write_text(
                yaml.safe_dump(task_config, sort_keys=False)
            )
            entries.append(
                ManifestEntry(
                    task=task,
                    demo=demo,
                    family=family,
                    split=split,
                    layout=layout,
                    style=style,
                    seed=seed,
                    stem=stem,
                    island_fixture=ISLANDS[layout].fixture,
                )
            )
            demo += 1
    return entries


def main() -> None:
    """Write configs and manifests for the base family."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--force-layout", type=int, default=None)
    parser.add_argument(
        "--train-demos",
        type=int,
        default=None,
        help="Only this many train demos and no other split (smoke stems)",
    )
    parser.add_argument(
        "--start-pose",
        choices=tuple(START_POSES),
        default="edge_down",
        help="Robot start pose; 'configured' keeps the bundled scene's",
    )
    parser.add_argument(
        "--lateral-half-range",
        type=float,
        help="Workspace lateral half range in meters (unset keeps 0.5)",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tasks = arguments.tasks or list_base_tasks()
    counts = (
        {"train": arguments.train_demos} if arguments.train_demos is not None else None
    )
    exit_if_infeasible(
        find_infeasible_tasks(
            {
                task: build_demo_configs(task, "check", 12, 14, SEED_BASE)[0]
                for task in tasks
            }
        )
    )
    arguments.config_dir.mkdir(parents=True, exist_ok=True)
    arguments.manifest_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        entries = generate_task(
            task,
            TASK_SEED_INDICES[task],
            arguments.config_dir,
            prefix=arguments.prefix,
            demos_per_split=counts,
            force_layout=arguments.force_layout,
            start_joints=START_POSES.get(arguments.start_pose),
            lateral_half_range=arguments.lateral_half_range,
        )
        write_manifest(
            entries, arguments.manifest_dir / f"{arguments.prefix}manifest_{task}.json"
        )
        LOGGER.info("%s: %d demos", task, len(entries))


if __name__ == "__main__":
    main()
