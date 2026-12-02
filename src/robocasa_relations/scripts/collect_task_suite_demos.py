"""Collect every bundled task dataset with bounded process parallelism."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT_ROOT = Path("outputs/robocasa_relations")
DEFAULT_TASK_DIRECTORY = Path(__file__).parents[1] / "task_configs"
MINIMUM_FREE_GIB = 40


@dataclass(frozen=True)
class CollectionResult:
    """Outcome of one task-level collection subprocess."""

    task: str
    demo_index: int | None
    return_code: int
    elapsed_seconds: float
    output_dir: str
    log_path: str


def discover_tasks(task_directory: Path) -> tuple[Path, ...]:
    """Return all task YAML files in stable name order."""
    tasks = tuple(sorted(task_directory.glob("*.yaml")))
    if not tasks:
        raise ValueError(f"No task YAML files found in {task_directory}")
    return tasks


def collect_task_suite_demos(
    task_directory: Path,
    output_root: Path,
    *,
    num_demos: int,
    workers: int,
    base_seed: int,
    max_attempts: int,
    review_video_fps: int,
    minimum_free_gib: int = MINIMUM_FREE_GIB,
    task_names: tuple[str, ...] | None = None,
    shard_by_demo: bool = True,
    status_path: Path | None = None,
    serialize_writes: bool = True,
    logs_dir: Path | None = None,
    writer_lock_file: Path | None = None,
    stop_before_epoch: float | None = None,
    demo_start_index: int = 0,
    demo_end_index: int | None = None,
) -> list[CollectionResult]:
    """Run one single-task collector per worker and record a status manifest."""
    if num_demos <= 0 or workers <= 0 or max_attempts <= 0:
        raise ValueError("Expected positive demo, worker, and attempt counts")
    if not shard_by_demo:
        raise ValueError("Per-demo sharding is required for task-suite collection")
    if not 0 <= demo_start_index < num_demos:
        raise ValueError("demo_start_index must be within the requested demos")
    if demo_start_index and not shard_by_demo:
        raise ValueError("demo_start_index requires shard_by_demo")
    if demo_end_index is not None:
        if not shard_by_demo or not demo_start_index < demo_end_index <= num_demos:
            raise ValueError("demo_end_index requires a valid sharded demo range")
    tasks = discover_tasks(task_directory)
    if task_names is not None:
        tasks_by_name = {task.stem: task for task in tasks}
        unknown_tasks = sorted(set(task_names) - set(tasks_by_name))
        if unknown_tasks:
            raise ValueError("Unknown tasks: " + ", ".join(unknown_tasks))
        tasks = tuple(tasks_by_name[name] for name in task_names)
    output_root.mkdir(parents=True, exist_ok=True)
    logs_dir = logs_dir or output_root / "logs"
    logs_dir.mkdir(exist_ok=True)
    status_path = status_path or output_root / "collection_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_lock = threading.Lock()
    results: list[CollectionResult] = []
    skipped_tasks: set[str] = set()

    def run_task(task_path: Path, demo_index: int | None) -> CollectionResult:
        task_name = task_path.stem
        if demo_index is None:
            output_dir = output_root / task_name
            log_path = logs_dir / f"{task_name}.log"
            expected_demos = num_demos
            attempt_indices = (0,)
        else:
            output_dir = output_root / task_name / f"demo_{demo_index:03d}"
            log_path = _get_attempt_log_path(logs_dir, task_name, demo_index, 0)
            expected_demos = 1
            attempt_indices = range(max_attempts)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _require_new_or_complete_output(output_dir, expected_demos)
        if _is_complete(output_dir, expected_demos):
            LOGGER.info("Skipping complete output %s", output_dir)
            return CollectionResult(
                task_name, demo_index, 0, 0.0, str(output_dir), str(log_path)
            )
        environment = os.environ.copy()
        environment.update(
            {
                "MUJOCO_GL": "egl",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        start_time = time.monotonic()
        LOGGER.info("Starting %s -> %s", task_name, output_dir)
        return_code = 1
        for attempt_index in attempt_indices:
            if stop_before_epoch is not None and time.time() >= stop_before_epoch:
                LOGGER.info("Stopping %s before the allocation deadline", task_name)
                return CollectionResult(
                    task_name,
                    demo_index,
                    75,
                    time.monotonic() - start_time,
                    str(output_dir),
                    str(log_path),
                )
            free_gib = shutil.disk_usage(output_root).free / 1024**3
            if free_gib < minimum_free_gib:
                raise RuntimeError(
                    f"Only {free_gib:.1f} GiB remain; refusing to start {task_name} "
                    f"below the {minimum_free_gib} GiB safety reserve"
                )
            seed = (
                base_seed
                if demo_index is None
                else _get_attempt_seed(
                    base_seed, demo_index, max_attempts, attempt_index
                )
            )
            child_max_attempts = max_attempts if demo_index is None else 1
            if demo_index is not None:
                log_path = _get_attempt_log_path(
                    logs_dir, task_name, demo_index, attempt_index
                )
            command = [
                sys.executable,
                "-m",
                "robocasa_relations.scripts.collect_task_demos",
                "--task",
                str(task_path),
                "--output",
                str(output_dir),
                "--num-demos",
                str(expected_demos),
                "--seed",
                str(seed),
                "--max-attempts",
                str(child_max_attempts),
                "--motion-executor",
                "planned",
                "--review-video-fps",
                str(review_video_fps),
            ]
            if serialize_writes:
                lock_file = writer_lock_file or output_root / ".writer.lock"
                command.extend(["--writer-lock-file", str(lock_file)])
            LOGGER.info(
                "Trying %s demo %s attempt %d/%d with seed %d",
                task_name,
                demo_index if demo_index is not None else "all",
                attempt_index + 1,
                len(attempt_indices),
                seed,
            )
            with log_path.open("w", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    command,
                    cwd=Path(__file__).parents[2],
                    env=environment,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            return_code = completed.returncode
            if return_code == 0:
                break
            if output_dir.exists():
                LOGGER.error(
                    "Attempt left partial output at %s; refusing to overwrite it",
                    output_dir,
                )
                break
        result = CollectionResult(
            task_name,
            demo_index,
            return_code,
            time.monotonic() - start_time,
            str(output_dir),
            str(log_path),
        )
        LOGGER.info(
            "Finished %s with return code %d in %.1f minutes",
            task_name,
            result.return_code,
            result.elapsed_seconds / 60.0,
        )
        return result

    def record_result(result: CollectionResult) -> None:
        with status_lock:
            results.append(result)
            payload = {
                "requested_demos_per_task": num_demos,
                "workers": workers,
                "shard_by_demo": shard_by_demo,
                "demo_start_index": demo_start_index,
                "demo_end_index": demo_end_index,
                "skipped_tasks": sorted(skipped_tasks),
                "successful_demos_by_task": {
                    task.stem: sum(
                        item.task == task.stem and item.return_code == 0
                        for item in results
                    )
                    for task in tasks
                },
                "results": [
                    asdict(item)
                    for item in sorted(
                        results,
                        key=lambda item: (
                            item.task,
                            item.demo_index if item.demo_index is not None else -1,
                        ),
                    )
                ],
            }
            temporary_path = status_path.with_name(
                f".{status_path.name}.{os.getpid()}.tmp"
            )
            temporary_path.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            temporary_path.replace(status_path)

    def run_task_sequence(task_path: Path) -> None:
        """Collect one task sequentially and stop it after a failed demo."""
        demo_indices: tuple[int | None, ...] | range
        demo_indices = (
            range(demo_start_index, demo_end_index or num_demos)
            if shard_by_demo
            else (None,)
        )
        for demo_index in demo_indices:
            try:
                result = run_task(task_path, demo_index)
            except Exception:
                LOGGER.exception("Collection worker failed for %s", task_path.stem)
                output_dir = output_root / task_path.stem
                log_path = logs_dir / f"{task_path.stem}.log"
                if demo_index is not None:
                    output_dir = output_dir / f"demo_{demo_index:03d}"
                    log_path = _get_attempt_log_path(
                        logs_dir, task_path.stem, demo_index, 0
                    )
                result = CollectionResult(
                    task_path.stem,
                    demo_index,
                    1,
                    0.0,
                    str(output_dir),
                    str(log_path),
                )
            if result.return_code not in (0, 75):
                with status_lock:
                    skipped_tasks.add(task_path.stem)
                LOGGER.warning(
                    "Skipping remaining demos for %s after demo %s failed",
                    task_path.stem,
                    demo_index,
                )
            elif result.return_code == 75:
                LOGGER.info("Stopped %s at the allocation deadline", task_path.stem)
            record_result(result)
            if result.return_code != 0:
                break

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_task = {
            executor.submit(run_task_sequence, task_path): task_path
            for task_path in tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            task_path = future_to_task[future]
            try:
                future.result()
            except Exception:
                LOGGER.exception(
                    "Task sequence failed unexpectedly for %s", task_path.stem
                )
    return sorted(
        results,
        key=lambda result: (
            result.task,
            result.demo_index if result.demo_index is not None else -1,
        ),
    )


def _is_complete(output_dir: Path, expected_demos: int) -> bool:
    """Return whether a finalized LeRobot dataset has the requested episodes."""
    info_path = output_dir / "meta" / "info.json"
    if not info_path.is_file():
        return False
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if int(info.get("total_episodes", -1)) != expected_demos:
        return False
    if expected_demos == 1:
        return all(
            (output_dir / relative_path).is_file()
            for relative_path in (
                "data/chunk-000/file-000.parquet",
                "extras/schema.json",
                "extras/episode_000000/episode.json",
                "review.mp4",
            )
        )
    return True


def _get_attempt_seed(
    base_seed: int, demo_index: int, max_attempts: int, attempt_index: int
) -> int:
    """Return a unique deterministic seed for one sharded rollout attempt."""
    return base_seed + demo_index * max_attempts + attempt_index


def _get_attempt_log_path(
    logs_dir: Path, task_name: str, demo_index: int, attempt_index: int
) -> Path:
    """Return the log path for one isolated sharded rollout attempt."""
    return (
        logs_dir / task_name / f"demo_{demo_index:03d}_attempt_{attempt_index:03d}.log"
    )


def _require_new_or_complete_output(output_dir: Path, expected_demos: int) -> None:
    """Reject partial datasets because the underlying writer is non-resumable."""
    if output_dir.exists() and not _is_complete(output_dir, expected_demos):
        raise FileExistsError(
            f"Partial output already exists and cannot be resumed: {output_dir}"
        )


def main() -> None:
    """Parse CLI arguments and collect the bundled task configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-directory", type=Path, default=DEFAULT_TASK_DIRECTORY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--num-demos", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=500)
    parser.add_argument("--review-video-fps", type=int, default=60)
    parser.add_argument("--minimum-free-gib", type=int, default=MINIMUM_FREE_GIB)
    parser.add_argument(
        "--tasks",
        nargs="+",
        help="Optional task stems to collect instead of every YAML in the directory",
    )
    parser.add_argument(
        "--shard-by-demo",
        action="store_true",
        default=True,
        help=(
            "Create one finalized dataset directory per successful demo "
            "(default and required)"
        ),
    )
    parser.add_argument(
        "--status-path",
        type=Path,
        help="Status JSON path (defaults to OUTPUT_ROOT/collection_status.json)",
    )
    parser.add_argument("--logs-dir", type=Path)
    parser.add_argument("--writer-lock-file", type=Path)
    parser.add_argument("--stop-before-epoch", type=float)
    parser.add_argument("--demo-start-index", type=int, default=0)
    parser.add_argument("--demo-end-index", type=int)
    parser.add_argument(
        "--no-writer-lock",
        action="store_true",
        help="Do not serialize dataset finalization across suite workers",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    results = collect_task_suite_demos(
        args.task_directory,
        args.output_root,
        num_demos=args.num_demos,
        workers=args.workers,
        base_seed=args.seed,
        max_attempts=args.max_attempts,
        review_video_fps=args.review_video_fps,
        minimum_free_gib=args.minimum_free_gib,
        task_names=tuple(args.tasks) if args.tasks else None,
        shard_by_demo=args.shard_by_demo,
        status_path=args.status_path,
        serialize_writes=not args.no_writer_lock,
        logs_dir=args.logs_dir,
        writer_lock_file=args.writer_lock_file,
        stop_before_epoch=args.stop_before_epoch,
        demo_start_index=args.demo_start_index,
        demo_end_index=args.demo_end_index,
    )
    failures = [result for result in results if result.return_code not in (0, 75)]
    LOGGER.info(
        "Successful task datasets: %d/%d",
        len(results) - len(failures),
        len(results),
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
