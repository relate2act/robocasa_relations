"""Consume leased natural-oracle demos, one fresh subprocess per attempt."""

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
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from robocasa_relations.scripts.natural_oracle_collection import read_shard
from robocasa_relations.scripts.oracle_queue import DEFAULT_RUN_ROOT, LEASE_SECONDS

LOGGER = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 20
MAX_ATTEMPT_SECONDS = 900
MINIMUM_FREE_GIB = 20
DEFAULT_SPOOL_ROOT = Path("/tmp/robocasa-oracle-spool")


def _attempt_environment(slot: str) -> dict[str, str]:
    """Build a single-threaded subprocess environment for a CPU or GPU slot."""
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if slot.startswith("cpu"):
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment.pop("MUJOCO_EGL_DEVICE_ID", None)
        environment["MUJOCO_GL"] = "egl"
    else:
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": slot,
                "MUJOCO_EGL_DEVICE_ID": slot,
                "MUJOCO_GL": "egl",
            }
        )
    environment["PYOPENGL_PLATFORM"] = "egl"
    return environment


def request_json(url: str, route: str, body: dict[str, Any] | None = None) -> Any:
    """Send one coordinator request and return its result."""
    request = Request(
        url.rstrip("/") + route,
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload["result"]


def read_status(url: str) -> dict[str, Any]:
    """Read queue status to distinguish backoff from completed work."""
    with urlopen(url.rstrip("/") + "/status", timeout=30) as response:
        return json.load(response)


def collect_attempt(
    url: str,
    claim: dict[str, Any],
    task_directory: Path,
    run_root: Path,
    slot: str,
    scratch_root: Path | None,
    spool_root: Path,
    writer_lock_file: Path | None,
    deadline_epoch: float | None,
    stop_event: threading.Event,
) -> None:
    """Run, heartbeat, validate, and report one leased pair."""
    task = claim["task"]
    index = int(claim["demo_index"])
    token = claim["token"]
    stage = Path(claim["stage_path"])
    log_path = (
        run_root
        / "attempts"
        / socket.gethostname().split(".")[0]
        / task
        / (f"demo_{index:03d}_{token}.log")
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output = stage
    local_directory: Path | None = None
    spool_root.mkdir(parents=True, exist_ok=True)
    spool_directory = Path(tempfile.mkdtemp(prefix="attempt-", dir=spool_root))
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
        local_directory = Path(
            tempfile.mkdtemp(prefix=f"oracle-{token}-", dir=scratch_root)
        )
        output = local_directory / "dataset"
    stage.parent.mkdir(parents=True, exist_ok=True)
    environment = _attempt_environment(slot)
    environment["TMPDIR"] = str(spool_directory)
    command = [
        sys.executable,
        "-m",
        "robocasa_relations.scripts.collect_task_demos",
        "--task",
        str(task_directory / f"{task}.yaml"),
        "--output",
        str(output),
        "--num-demos",
        "1",
        "--seed",
        str(claim["seed"]),
        "--max-attempts",
        "1",
        "--motion-executor",
        "planned",
        "--review-video-fps",
        "60",
    ]
    if writer_lock_file is not None:
        command.extend(("--writer-lock-file", str(writer_lock_file)))
    child: subprocess.Popen[bytes] | None = None
    started = time.monotonic()
    outcome = "failed"
    error = ""
    heartbeat_stop = threading.Event()
    lease_lost = threading.Event()

    def maintain_lease() -> None:
        last_success = time.monotonic()
        while not heartbeat_stop.wait(HEARTBEAT_SECONDS):
            try:
                current = request_json(
                    url,
                    "/heartbeat",
                    {"task": task, "demo_index": index, "token": token},
                )
            except Exception as failure:
                LOGGER.warning("Heartbeat failed for %s/%d: %s", task, index, failure)
                if time.monotonic() - last_success >= LEASE_SECONDS:
                    lease_lost.set()
                    return
                continue
            if not current:
                lease_lost.set()
                return
            last_success = time.monotonic()

    heartbeat_thread = threading.Thread(target=maintain_lease, daemon=True)
    heartbeat_thread.start()
    try:
        if shutil.disk_usage(stage.parent).free < MINIMUM_FREE_GIB * 1024**3:
            raise RuntimeError(f"Shared storage below {MINIMUM_FREE_GIB} GiB free")
        if shutil.disk_usage(spool_directory).free < 10 * 1024**3:
            raise RuntimeError("Local scratch below 10 GiB free")
        with log_path.open("wb") as log:
            child = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while child.poll() is None:
                now = time.monotonic()
                if lease_lost.is_set():
                    error = "Lease expired or was revoked"
                    break
                if stop_event.is_set() or (
                    deadline_epoch is not None and time.time() >= deadline_epoch - 300
                ):
                    outcome = "released"
                    break
                if now - started >= MAX_ATTEMPT_SECONDS:
                    error = "Attempt exceeded 15-minute limit"
                    break
                if shutil.disk_usage(spool_directory).free < 5 * 1024**3:
                    error = "Local scratch fell below 5 GiB free"
                    break
                time.sleep(1)
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            if outcome != "released":
                if child.returncode == 0:
                    read_shard(output)
                    outcome = "succeeded"
                else:
                    lines = log_path.read_text(errors="replace").splitlines()
                    details = [
                        line.strip()
                        for line in lines
                        if "MotionPlanningError:" in line
                        or "Postcondition failed:" in line
                        or "Failed to grasp" in line
                        or "Error:" in line
                        and "Collected 0/1" not in line
                    ]
                    reason = details[-1] if details else "No specific error in log"
                    error = error or (
                        f"Collector exited {child.returncode}: {reason}; log={log_path}"
                    )
        if local_directory is not None and output.exists():
            shutil.copytree(output, stage)
        if outcome == "succeeded":
            read_shard(stage)
    except Exception as failure:
        outcome = "failed"
        error = str(failure)
        LOGGER.exception("Attempt failed for %s/%d", task, index)
        if local_directory is not None and output.exists() and not stage.exists():
            try:
                shutil.copytree(output, stage)
            except OSError:
                LOGGER.exception("Could not preserve local partial output at %s", stage)
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=2)
        try:
            bytes_written = (
                sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
                if stage.exists()
                else 0
            )
        except OSError:
            bytes_written = None
        try:
            if outcome == "released":
                request_json(
                    url, "/release", {"task": task, "demo_index": index, "token": token}
                )
            else:
                accepted = request_json(
                    url,
                    "/finish",
                    {
                        "task": task,
                        "demo_index": index,
                        "token": token,
                        "outcome": outcome,
                        "error": error,
                        "elapsed_seconds": time.monotonic() - started,
                        "bytes_written": bytes_written,
                        "exit_code": child.returncode if child is not None else None,
                    },
                )
                if not accepted:
                    LOGGER.warning(
                        "Coordinator rejected result for %s/%d token %s",
                        task,
                        index,
                        token,
                    )
        except Exception:
            LOGGER.exception(
                "Could not report result for %s/%d; reconciliation will recover it",
                task,
                index,
            )
        if local_directory is not None:
            shutil.rmtree(local_directory, ignore_errors=True)
        shutil.rmtree(spool_directory, ignore_errors=True)
        LOGGER.info(
            "Attempt %s/%d seed=%s outcome=%s elapsed=%.1fs log=%s",
            task,
            index,
            claim["seed"],
            outcome,
            time.monotonic() - started,
            log_path,
        )


def run_slot(
    url: str,
    task_directory: Path,
    run_root: Path,
    slot: str,
    scratch_root: Path | None,
    spool_root: Path,
    writer_lock_file: Path | None,
    deadline_epoch: float | None,
    stop_event: threading.Event,
    max_claims: int | None,
) -> None:
    """Keep one CPU or GPU worker slot fed until stopped or out of time."""
    owner = f"{socket.gethostname().split('.')[0]}:{os.getpid()}:slot{slot}"
    completed = 0
    while not stop_event.is_set():
        if max_claims is not None and completed >= max_claims:
            break
        if deadline_epoch is not None and time.time() >= deadline_epoch - 300:
            break
        try:
            claim = request_json(
                url,
                "/claim",
                {"owner": owner, "node": socket.gethostname(), "pid": os.getpid()},
            )
        except Exception:
            LOGGER.exception("Claim failed for %s", owner)
            stop_event.wait(15)
            continue
        if claim is None:
            try:
                state = read_status(url)
                counts = state["counts"]
                unfinished = sum(
                    counts.get(name, 0)
                    for name in ("pending", "retryable_failure", "leased")
                )
                if state["draining"] or unfinished == 0:
                    LOGGER.info("Queue drained for %s", owner)
                    break
            except Exception:
                LOGGER.exception("Could not inspect queue after empty claim")
            stop_event.wait(10)
            continue
        collect_attempt(
            url,
            claim,
            task_directory,
            run_root,
            slot,
            scratch_root,
            spool_root,
            writer_lock_file,
            deadline_epoch,
            stop_event,
        )
        completed += 1


def main() -> None:
    """Start one consumer thread per requested worker slot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--gpu-ids",
        nargs="+",
        required=True,
        help="GPU IDs or CPU slot names such as cpu0",
    )
    parser.add_argument(
        "--task-directory",
        type=Path,
        default=Path(__file__).parents[1] / "task_configs",
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--spool-root", type=Path, default=DEFAULT_SPOOL_ROOT)
    parser.add_argument("--writer-lock-file", type=Path)
    parser.add_argument("--deadline-epoch", type=float)
    parser.add_argument("--max-claims-per-slot", type=int)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    stop_event = threading.Event()
    args.spool_root.mkdir(parents=True, exist_ok=True)
    for old in args.spool_root.glob("attempt-*"):
        if old.is_dir() and time.time() - old.stat().st_mtime > 7200:
            shutil.rmtree(old, ignore_errors=True)

    def stop(*_: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threads = [
        threading.Thread(
            target=run_slot,
            args=(
                args.url,
                args.task_directory,
                args.run_root,
                slot,
                args.scratch_root,
                args.spool_root,
                args.writer_lock_file,
                args.deadline_epoch,
                stop_event,
                args.max_claims_per_slot,
            ),
            name=f"slot-{slot}",
        )
        for slot in args.gpu_ids
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
