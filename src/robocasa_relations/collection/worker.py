"""Collection worker: slots lease stems from the shared queue and run the oracle.

Each attempt is one ``collect_task_demos`` subprocess for one seed. A successful
attempt's output directory is renamed to ``<raw_root>/<stem>`` (a killed worker never
leaves a partial shard there); stems whose shard already exists are completed without
rerunning.
Attempt ``k`` of a stem uses seed ``stem_seed + k * ATTEMPT_SEED_STRIDE``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from robocasa_relations.collection.work_queue import FileQueue, QueueItem

LOGGER = logging.getLogger(__name__)
ATTEMPT_SEED_STRIDE = 1_000_000
ATTEMPT_TIMEOUT_SECONDS = 1200.0
HEARTBEAT_SECONDS = 60.0
SLOT_STAGGER_SECONDS = 5.0
INVALID_DEPTH_RELEASE_ATTEMPTS = 3
INVALID_DEPTH_TEXT = "Invalid raw depth"
FREE_SPACE_POLL_SECONDS = 60.0
VIDEO_CAMERAS = ("robot_and_counter", "side_low", "robot0_eye_in_hand")
# The oracle detects objects through three cameras, not the side and wrist ones.
DETECTION_CAMERAS = ("robot_left", "robot_right", "robot_and_counter")


@dataclass(frozen=True)
class AttemptResult:
    """Outcome of one oracle attempt."""

    success: bool
    wall_seconds: float
    return_code: int | None
    timed_out: bool = False
    invalid_depth: bool = False


class AttemptRunner(Protocol):
    """Runs one attempt and leaves a shard at ``output`` on success."""

    def run(
        self, item: QueueItem, seed: int, output: Path, gpu: str, log: Path
    ) -> AttemptResult:
        """Run the attempt on the given GPU, appending output to ``log``."""


class SubprocessRunner:
    """Run ``collect_task_demos`` as a subprocess with EGL on one GPU.

    The recorder writes per-attempt temporary files with ``tempfile``; ``tmp_root``
    points them at node-local scratch because ``/tmp`` can be tiny (1 GB on some hosts).
    """

    def __init__(self, tmp_root: Path | None = None):
        """Use ``tmp_root`` (created if needed) as ``TMPDIR`` of every attempt."""
        self.tmp_root = tmp_root

    def run(
        self, item: QueueItem, seed: int, output: Path, gpu: str, log: Path
    ) -> AttemptResult:
        """Run one attempt; a timeout kills the subprocess (planner hangs)."""
        command = [
            sys.executable,
            "-m",
            "robocasa_relations.scripts.collect_task_demos",
            "--task",
            item.task_yaml,
            "--output",
            str(output),
            "--num-demos",
            "1",
            "--seed",
            str(seed),
            "--max-attempts",
            "1",
            "--motion-executor",
            "planned",
            "--no-store-depth",
            "--detection-cameras",
            *DETECTION_CAMERAS,
            "--video-cameras",
            *VIDEO_CAMERAS,
            "--review-video-fps",
            "60",
        ]
        environment = {
            **os.environ,
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "MUJOCO_EGL_DEVICE_ID": gpu,
            "CUDA_VISIBLE_DEVICES": gpu,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if self.tmp_root is not None:
            self.tmp_root.mkdir(parents=True, exist_ok=True)
            environment["TMPDIR"] = str(self.tmp_root)
        started = time.monotonic()
        log_start = log.stat().st_size if log.exists() else 0
        with log.open("a", encoding="utf-8") as stream:
            try:
                completed = subprocess.run(
                    command,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=ATTEMPT_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return AttemptResult(False, time.monotonic() - started, None, True)
        with log.open("rb") as stream:
            stream.seek(log_start)
            invalid_depth = INVALID_DEPTH_TEXT in stream.read().decode(errors="replace")
        return AttemptResult(
            completed.returncode == 0 and output.is_dir(),
            time.monotonic() - started,
            completed.returncode,
            invalid_depth=invalid_depth,
        )


@dataclass(frozen=True)
class WorkerPaths:
    """Directories shared by the workers of one collection run."""

    queue: Path
    raw: Path
    events: Path
    logs: Path


def free_gigabytes(path: Path) -> float:
    """Free space of the filesystem holding ``path``."""
    stats = os.statvfs(path)
    return stats.f_bavail * stats.f_frsize / 2**30


def process_item(
    item: QueueItem,
    runner: AttemptRunner,
    paths: WorkerPaths,
    worker: str,
    slot: int,
    gpu: str,
    start_attempt: int = 0,
) -> dict[str, object]:
    """Run attempts for one stem until one is accepted or the budget is spent.

    Attempts start at ``start_attempt`` (earlier claims used the ones before). After
    ``INVALID_DEPTH_RELEASE_ATTEMPTS`` consecutive invalid-depth attempts the stem is
    given back (``released``) so another slot can try it.

    Returns:
        The result record: ``accepted``, the attempt count and the accepted seed.
    """
    shard = paths.raw / item.stem
    if shard.is_dir():
        return {"accepted": True, "attempts": 0, "seed": None, "resumed": True}
    temporary_root = paths.raw / ".tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    log = paths.logs / f"{worker}_slot{slot}.log"
    invalid_in_a_row = 0
    for attempt in range(start_attempt, item.max_attempts):
        seed = item.seed + attempt * ATTEMPT_SEED_STRIDE
        output = temporary_root / f"{item.stem}_{attempt}"
        shutil.rmtree(output, ignore_errors=True)
        result = runner.run(item, seed, output, gpu, log)
        _append_event(paths, worker, slot, gpu, item, attempt, seed, result)
        if result.success:
            os.rename(output, shard)
            return {"accepted": True, "attempts": attempt + 1, "seed": seed}
        shutil.rmtree(output, ignore_errors=True)
        invalid_in_a_row = invalid_in_a_row + 1 if result.invalid_depth else 0
        if invalid_in_a_row >= INVALID_DEPTH_RELEASE_ATTEMPTS:
            return {"accepted": False, "released": True, "attempts": attempt + 1}
    return {"accepted": False, "attempts": item.max_attempts, "seed": None}


def run_slot(
    queue: FileQueue,
    runner: AttemptRunner,
    paths: WorkerPaths,
    worker: str,
    slot: int,
    gpu: str,
    stop: threading.Event,
    min_free_gigabytes: float = 0.0,
) -> int:
    """Claim and process stems until nothing is claimable; returns the count."""
    processed = 0
    released: set[str] = set()
    while not stop.is_set():
        while free_gigabytes(paths.raw) < min_free_gigabytes and not stop.wait(
            FREE_SPACE_POLL_SECONDS
        ):
            LOGGER.warning("%s slot %d paused: low free space", worker, slot)
        item = queue.claim(f"{worker}/slot{slot}", released)
        if item is None:
            return processed
        beating = threading.Event()
        heartbeat = threading.Thread(
            target=_beat,
            args=(queue, item.stem, beating, HEARTBEAT_SECONDS),
            daemon=True,
        )
        heartbeat.start()
        try:
            result = process_item(
                item, runner, paths, worker, slot, gpu, queue.attempts_made(item.stem)
            )
        except BaseException:
            beating.set()
            queue.release(item.stem)
            raise
        beating.set()
        if result.get("released"):
            queue.record_attempts(item.stem, int(result["attempts"]))
            queue.release(item.stem)
            released.add(item.stem)
            continue
        if result["accepted"]:
            queue.complete(item.stem, result)
        else:
            queue.fail(item.stem, result)
        processed += 1
    return processed


def run_worker(
    queue_root: Path,
    run_root: Path,
    gpus: list[str],
    slots: int,
    min_free_gigabytes: float,
    runner: AttemptRunner | None = None,
    tmp_root: Path | None = None,
    slot_stagger_seconds: float = SLOT_STAGGER_SECONDS,
) -> int:
    """Run ``slots`` slot threads, slot ``i`` on ``gpus[i % len(gpus)]``.

    Slots start ``slot_stagger_seconds`` apart so their EGL contexts do not initialise
    together (corrupt raw depth was seen when several started at once).
    """
    worker = f"{socket.gethostname()}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    paths = WorkerPaths(
        queue=queue_root,
        raw=run_root / "raw",
        events=run_root / "events",
        logs=run_root / "logs",
    )
    for directory in (paths.raw, paths.events, paths.logs):
        directory.mkdir(parents=True, exist_ok=True)
    queue = FileQueue(queue_root)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    selected = runner or SubprocessRunner(tmp_root)
    totals = [0] * slots

    def target(slot: int) -> None:
        totals[slot] = run_slot(
            queue,
            selected,
            paths,
            worker,
            slot,
            gpus[slot % len(gpus)],
            stop,
            min_free_gigabytes,
        )

    threads = [threading.Thread(target=target, args=(slot,)) for slot in range(slots)]
    for thread in threads:
        thread.start()
        stop.wait(slot_stagger_seconds)
    for thread in threads:
        thread.join()
    LOGGER.info("%s processed %d stems", worker, sum(totals))
    return sum(totals)


def _beat(
    queue: FileQueue, stem: str, finished: threading.Event, period: float
) -> None:
    while not finished.wait(period):
        try:
            queue.heartbeat(stem)
        except FileNotFoundError:
            return


def _append_event(
    paths: WorkerPaths,
    worker: str,
    slot: int,
    gpu: str,
    item: QueueItem,
    attempt: int,
    seed: int,
    result: AttemptResult,
) -> None:
    event = {
        "ts": time.time(),
        "worker": worker,
        "host": socket.gethostname(),
        "slot": slot,
        "gpu": gpu,
        "stem": item.stem,
        "task": item.task,
        "attempt": attempt,
        "seed": seed,
        "success": result.success,
        "wall_seconds": result.wall_seconds,
        "return_code": result.return_code,
        "timed_out": result.timed_out,
    }
    with (paths.events / f"{worker}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def main() -> None:
    """Run a worker against a queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU ids")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--min-free-gb", type=float, default=50.0)
    parser.add_argument(
        "--tmp-root",
        type=Path,
        help="Node-local directory for attempt temp files",
    )
    parser.add_argument(
        "--slot-stagger-seconds",
        type=float,
        default=SLOT_STAGGER_SECONDS,
        help="Delay between slot starts so EGL contexts do not initialise together",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_worker(
        arguments.queue,
        arguments.run_root,
        arguments.gpus.split(","),
        arguments.slots,
        arguments.min_free_gb,
        tmp_root=arguments.tmp_root,
        slot_stagger_seconds=arguments.slot_stagger_seconds,
    )


if __name__ == "__main__":
    main()
