"""Prepare and inspect the natural-oracle demonstration collection."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

from robocasa_relations.scripts.collect_task_suite_demos import discover_tasks

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "outputs/shards"
REVIEW_ROOT = REPO_ROOT / "outputs/09-23-natural-oracle-review-v1"
RUN_ROOT = REPO_ROOT / "outputs/09-23-natural-oracle-50x20"
TASK_DIRECTORY = REPO_ROOT / "robocasa_relations/task_configs"
TARGET_DEMOS = 50
REVIEWED_DEMOS = 3
EXPECTED_TASKS = 20


def get_tasks(node: str | None = None) -> list[str]:
    """Return the retained tasks, optionally assigned to one node."""
    tasks = [path.stem for path in discover_tasks(TASK_DIRECTORY)]
    if len(tasks) != EXPECTED_TASKS:
        raise RuntimeError(f"Expected {EXPECTED_TASKS} tasks, found {len(tasks)}")
    if node is None:
        return tasks
    if node == "first":
        return [task for index, task in enumerate(tasks) if index % 5 < 3]
    if node == "second":
        return [task for index, task in enumerate(tasks) if index % 5 >= 3]
    raise ValueError(f"Unknown collection node: {node}")


def read_shard(shard: Path) -> dict[str, object]:
    """Read a complete, successful one-episode shard for the manifest."""
    info = json.loads((shard / "meta/info.json").read_text(encoding="utf-8"))
    episode = json.loads(
        (shard / "extras/episode_000000/episode.json").read_text(encoding="utf-8")
    )
    if info.get("total_episodes") != 1:
        raise ValueError(f"Expected one finalized episode in {shard}")
    if not (shard / "extras/schema.json").is_file():
        raise ValueError(f"Missing schema in {shard}")
    if not (shard / "data/chunk-000/file-000.parquet").is_file():
        raise ValueError(f"Missing episode data in {shard}")
    video = shard / "review.mp4"
    if not video.is_file() or video.stat().st_size == 0:
        raise ValueError(f"Missing review video in {shard}")
    metrics = episode["metadata"]["motion_metrics"]
    if metrics["collision_count"] != 0:
        raise ValueError(f"Collision reported in {shard}")
    if metrics["maximum_orientation_deviation_degrees"] >= 20:
        raise ValueError(f"Orientation limit exceeded in {shard}")
    return {
        "task": shard.parent.name,
        "demo_index": (
            int(shard.name.removeprefix("demo_"))
            if shard.name.startswith("demo_")
            and shard.name.removeprefix("demo_").isdigit()
            else -1
        ),
        "path": str(shard.absolute()),
        "seed": int(episode["seed"]),
        "num_frames": int(episode["num_frames"]),
    }


def stage_reviewed_demos() -> None:
    """Copy the 60 reviewed shards without exposing incomplete copies."""
    for task in get_tasks():
        seeds: set[int] = set()
        for index in range(REVIEWED_DEMOS):
            name = f"demo_{index:03d}"
            source = REVIEW_ROOT / task / name
            try:
                source_entry = read_shard(source)
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as error:
                LOGGER.warning(
                    "Leaving incomplete reviewed shard for recollection: %s", error
                )
                continue
            seed = int(source_entry["seed"])
            if seed in seeds:
                raise ValueError(f"Duplicate reviewed seed for {task}: {seed}")
            seeds.add(seed)
            destination = DATA_ROOT / task / name
            if destination.exists():
                if read_shard(destination)["seed"] != seed:
                    raise ValueError(f"Existing destination differs: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(
                tempfile.mkdtemp(prefix=f".{name}-copy-", dir=destination.parent)
            )
            try:
                shutil.copytree(
                    source, temporary, copy_function=os.link, dirs_exist_ok=True
                )
                read_shard(temporary)
                os.replace(temporary, destination)
                LOGGER.info("Staged %s", destination)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
    write_manifest()


def scan_shards(
    task_directory: Path = TASK_DIRECTORY,
    data_root: Path = DATA_ROOT,
    target_demos: int = TARGET_DEMOS,
) -> tuple[list[dict[str, object]], list[str]]:
    """Return validated shards and paths needing recovery."""
    entries: list[dict[str, object]] = []
    invalid: list[str] = []
    for task_path in discover_tasks(task_directory):
        task = task_path.stem
        seeds: set[int] = set()
        for shard in sorted((data_root / task).glob("demo_*")):
            if not shard.name.removeprefix("demo_").isdigit():
                continue
            try:
                entry = read_shard(shard)
                if entry["demo_index"] >= target_demos:
                    raise ValueError("Demo index exceeds target")
                seed = int(entry["seed"])
                if seed in seeds:
                    raise ValueError("Duplicate seed")
                seeds.add(seed)
                entries.append(entry)
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as error:
                invalid.append(f"{shard}: {error}")
    return entries, invalid


def write_manifest(
    task_directory: Path = TASK_DIRECTORY,
    data_root: Path = DATA_ROOT,
    target_demos: int = TARGET_DEMOS,
    run_root: Path = RUN_ROOT,
) -> dict[str, int]:
    """Atomically publish all validated shards for training and monitoring."""
    entries, invalid = scan_shards(task_directory, data_root, target_demos)
    data_root.mkdir(parents=True, exist_ok=True)
    temporary = data_root / f".manifest.jsonl.{os.getpid()}.tmp"
    temporary.write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries),
        encoding="utf-8",
    )
    os.replace(temporary, data_root / "manifest.jsonl")
    tasks = tuple(path.stem for path in discover_tasks(task_directory))
    counts = {task: 0 for task in tasks}
    for entry in entries:
        counts[str(entry["task"])] += 1
    run_root.mkdir(parents=True, exist_ok=True)
    status = {"counts": counts, "total": len(entries), "invalid": invalid}
    status_path = run_root / "progress.json"
    temporary_status = run_root / f"progress.{os.getpid()}.json.tmp"
    temporary_status.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_status, status_path)
    LOGGER.info(
        "Validated %d/%d demos; %d invalid paths",
        len(entries),
        len(tasks) * target_demos,
        len(invalid),
    )
    if invalid:
        for path in invalid:
            LOGGER.warning("Incomplete shard: %s", path)
    return counts


def quarantine_incomplete_shards(node: str) -> None:
    """Preserve interrupted shards after collection processes have stopped."""
    for cmdline_path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = cmdline_path.read_bytes().replace(b"\0", b" ").decode()
        except (OSError, UnicodeDecodeError):
            continue
        if (
            str(DATA_ROOT) in command
            and "robocasa_relations.scripts.collect_task_demos" in command
        ) or (
            str(DATA_ROOT) in command
            and "robocasa_relations.scripts.collect_task_suite_demos" in command
        ):
            raise RuntimeError("Stop collection processes on this node before recovery")
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    for task in get_tasks(node):
        for shard in sorted((DATA_ROOT / task).glob("demo_[0-9][0-9][0-9]")):
            try:
                read_shard(shard)
            except (KeyError, ValueError, OSError, json.JSONDecodeError):
                quarantine = RUN_ROOT / "quarantine" / node / task
                quarantine.mkdir(parents=True, exist_ok=True)
                destination = quarantine / f"{shard.name}-{timestamp}-{os.getpid()}"
                os.replace(shard, destination)
                LOGGER.warning("Preserved incomplete shard at %s", destination)
    write_manifest()


def main() -> None:
    """Provide preparation, task assignment, and status commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("stage", "tasks", "status", "check", "recover")
    )
    parser.add_argument("--node", choices=("first", "second"))
    parser.add_argument("--shard", type=Path)
    parser.add_argument("--task-directory", type=Path, default=TASK_DIRECTORY)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--target-demos", type=int, default=TARGET_DEMOS)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.command == "stage":
        stage_reviewed_demos()
    elif args.command == "tasks":
        for task in get_tasks(args.node):
            print(task)
    elif args.command == "status":
        counts = write_manifest(
            args.task_directory, args.data_root, args.target_demos, args.run_root
        )
        for task, count in counts.items():
            print(f"{task}: {count}/{args.target_demos}")
    elif args.command == "check":
        if args.shard is None:
            parser.error("--check requires --shard")
        print(json.dumps(read_shard(args.shard), indent=2))
    elif args.command == "recover":
        if args.node is None:
            parser.error("recover requires --node")
        quarantine_incomplete_shards(args.node)


if __name__ == "__main__":
    main()
