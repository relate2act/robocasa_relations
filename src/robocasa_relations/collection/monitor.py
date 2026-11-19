"""Detached collection monitor: status file plus one line per new fault.

Every ``--interval`` seconds it checks slurm job states, scans worker logs for new
fault patterns, counts attempts and accepted demos per task and per host from the event
files, detects workers that made no attempt for ``--stall-minutes``, and checks free
space on the data root. It writes ``status.json`` and ``status.md`` and prints
``FAULT: ...`` lines (also appended to ``faults.jsonl``); tail its stdout to relay them.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robocasa_relations.collection.failures import (
    FAILURE_CLASSES,
    OTHER,
    attempt_records,
)
from robocasa_relations.collection.work_queue import FileQueue
from robocasa_relations.collection.worker import free_gigabytes

LOGGER = logging.getLogger(__name__)
FAULT_PATTERNS = {
    "quota": re.compile(r"Errno 122|No space left on device"),
    "gl": re.compile(r"EGL|GLX|OpenGL|GL error|MuJoCo.*render", re.IGNORECASE),
    "cuda_oom": re.compile(r"CUDA out of memory"),
}
BAD_JOB_STATES = {"FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL"}
INTERVAL_SECONDS = 600.0
STALL_MINUTES = 20.0
MIN_FREE_GIGABYTES = 100.0
LOG_TAIL_BYTES = 200_000


@dataclass
class MonitorState:
    """Carried between checks: log read offsets and faults already reported."""

    offsets: dict[str, int] = field(default_factory=dict)
    reported: set[str] = field(default_factory=set)


def read_squeue() -> list[dict[str, str]]:
    """Return the user's jobs from ``squeue`` as dicts."""
    output = subprocess.run(
        ["squeue", "--me", "-h", "-o", "%i|%T|%j|%R"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    jobs = []
    for line in output.splitlines():
        job_id, state, name, reason = line.split("|", 3)
        jobs.append({"id": job_id, "state": state, "name": name, "reason": reason})
    return jobs


def read_events(events_dir: Path) -> list[dict[str, Any]]:
    """Return every attempt event of every worker."""
    events = []
    for path in sorted(events_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line:
                events.append(json.loads(line))
    return events


def scan_logs(logs_dir: Path, state: MonitorState) -> list[str]:
    """Return fault descriptions for log lines written since the last scan."""
    faults = []
    for path in sorted(logs_dir.glob("*.log")):
        size = path.stat().st_size
        offset = min(state.offsets.get(str(path), 0), size)
        with path.open("rb") as stream:
            stream.seek(max(offset, size - LOG_TAIL_BYTES))
            text = stream.read().decode("utf-8", errors="replace")
        state.offsets[str(path)] = size
        for name, pattern in FAULT_PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                faults.append(f"{path.name}: {len(matches)} x {name}")
    return faults


def find_stalled_workers(
    events: list[dict[str, Any]],
    now: float,
    stall_minutes: float,
    active_workers: set[str],
) -> list[str]:
    """Workers holding a claim whose last attempt is older than ``stall_minutes``."""
    last: dict[str, float] = {}
    for event in events:
        last[event["worker"]] = max(last.get(event["worker"], 0.0), event["ts"])
    return [
        worker
        for worker, timestamp in sorted(last.items())
        if worker in active_workers and now - timestamp > stall_minutes * 60
    ]


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Attempt and accepted counts per task and per host."""
    attempts_by_task = Counter(event["task"] for event in events)
    accepted_by_task = Counter(event["task"] for event in events if event["success"])
    attempts_by_host = Counter(event["host"] for event in events)
    accepted_by_host = Counter(event["host"] for event in events if event["success"])
    return {
        "attempts_by_task": dict(attempts_by_task),
        "accepted_by_task": dict(accepted_by_task),
        "attempts_by_host": dict(attempts_by_host),
        "accepted_by_host": dict(accepted_by_host),
    }


def summarize_failures(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Failed-attempt counts per class, overall and per task."""
    failed = [record for record in records if record["failure_class"]]
    by_task: dict[str, Counter] = {}
    for record in failed:
        by_task.setdefault(record["task"], Counter())[record["failure_class"]] += 1
    return {
        "failure_classes": dict(Counter(record["failure_class"] for record in failed)),
        "failure_classes_by_task": {
            task: dict(counter) for task, counter in sorted(by_task.items())
        },
    }


def check_once(
    run_root: Path,
    queue_root: Path,
    state: MonitorState,
    *,
    now: float,
    stall_minutes: float = STALL_MINUTES,
    min_free_gigabytes: float = MIN_FREE_GIGABYTES,
    squeue: Callable[[], list[dict[str, str]]] = read_squeue,
) -> tuple[dict[str, Any], list[str]]:
    """Run all checks once; returns the status and the new fault lines."""
    jobs = squeue()
    queue = FileQueue(queue_root)
    events = read_events(run_root / "events")
    faults = [
        f"slurm job {job['id']} {job['name']} is {job['state']}"
        for job in jobs
        if job["state"] in BAD_JOB_STATES
    ]
    faults += scan_logs(run_root / "logs", state)
    records = attempt_records(run_root)
    faults += [
        f"unknown failure text: {record['error'][:140]}"
        for record in records
        if record["failure_class"] == OTHER
    ]
    faults += [
        f"worker {worker} made no attempt for {stall_minutes:.0f} min"
        for worker in find_stalled_workers(
            events, now, stall_minutes, queue.claim_holders()
        )
    ]
    free = free_gigabytes(run_root)
    if free < min_free_gigabytes:
        faults.append(f"only {free:.0f} GB free on {run_root}")
    status = {
        "time": now,
        "queue": queue.counts(),
        "jobs": dict(Counter(job["state"] for job in jobs)),
        "free_gigabytes": free,
        **summarize(events),
        **summarize_failures(records),
    }
    new_faults = [fault for fault in faults if fault not in state.reported]
    state.reported.update(new_faults)
    return status, new_faults


def write_status(run_root: Path, status: dict[str, Any], faults: list[str]) -> None:
    """Write ``status.json`` and ``status.md`` and append new faults."""
    (run_root / "status.json").write_text(json.dumps(status, indent=1))
    queue = status["queue"]
    lines = [
        f"queue: {queue['done']} done, {queue['failed']} failed, "
        f"{queue['claimed']} claimed, {queue['pending']} pending of {queue['total']}",
        f"slurm jobs: {status['jobs']}",
        f"free space: {status['free_gigabytes']:.0f} GB",
        "accepted / attempts by host: "
        + ", ".join(
            f"{host} {status['accepted_by_host'].get(host, 0)}/{count}"
            for host, count in sorted(status["attempts_by_host"].items())
        ),
    ]
    attempts = sum(status["attempts_by_task"].values())
    classes = status["failure_classes"]
    lines.append(
        "failed attempts by class: "
        + ", ".join(
            f"{name} {classes.get(name, 0)} "
            f"({classes.get(name, 0) / max(attempts, 1):.0%})"
            for name in FAILURE_CLASSES
        )
    )
    for task, counter in status["failure_classes_by_task"].items():
        lines.append(
            f"  {task}: {status['accepted_by_task'].get(task, 0)} accepted / "
            f"{status['attempts_by_task'].get(task, 0)} attempts; "
            + ", ".join(f"{name} {count}" for name, count in sorted(counter.items()))
        )
    (run_root / "status.md").write_text("\n".join(lines) + "\n")
    with (run_root / "faults.jsonl").open("a", encoding="utf-8") as stream:
        for fault in faults:
            stream.write(json.dumps({"time": status["time"], "fault": fault}) + "\n")


def main() -> None:
    """Loop forever, printing new faults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=INTERVAL_SECONDS)
    parser.add_argument("--stall-minutes", type=float, default=STALL_MINUTES)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GIGABYTES)
    arguments = parser.parse_args()
    state = MonitorState()
    while True:
        status, faults = check_once(
            arguments.run_root,
            arguments.queue,
            state,
            now=time.time(),
            stall_minutes=arguments.stall_minutes,
            min_free_gigabytes=arguments.min_free_gb,
        )
        write_status(arguments.run_root, status, faults)
        for fault in faults:
            print(f"FAULT: {fault}", flush=True)
        time.sleep(arguments.interval)


if __name__ == "__main__":
    main()
