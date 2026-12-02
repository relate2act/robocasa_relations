"""Coordinate leased, one-demo natural-oracle collection across nodes."""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import math
import os
import shutil
import socket
import statistics
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from robocasa_relations.scripts.collect_task_suite_demos import discover_tasks
from robocasa_relations.scripts.natural_oracle_collection import read_shard

LOGGER = logging.getLogger(__name__)
DEFAULT_DATA_ROOT = Path(__file__).parents[2] / "outputs/shards"
DEFAULT_TASK_DIRECTORY = Path(__file__).parents[1] / "task_configs"
DEFAULT_RUN_ROOT = Path(__file__).parents[2] / "outputs/09-24-natural-oracle-queue"
HARD_TASKS = ("relocate_empty_bowl", "route_pantry_item_to_tupperware")
LEASE_SECONDS = 120
RETRY_DELAYS = (60, 300, 900, 1800)
MAX_ATTEMPTS = 5
SEED_FLOOR = 1_000_000


@dataclass
class Pair:
    """Durable state for one requested task and demo index."""

    task: str
    demo_index: int
    status: str = "pending"
    attempts: int = 0
    seed: int | None = None
    token: str | None = None
    owner: str | None = None
    node: str | None = None
    pid: int | None = None
    claimed_at: float | None = None
    heartbeat_at: float | None = None
    expires_at: float | None = None
    eligible_at: float = 0
    stage_path: str | None = None
    outcome: str | None = None
    error: str | None = None
    elapsed_seconds: float | None = None
    bytes_written: int | None = None
    exit_code: int | None = None

    @property
    def key(self) -> str:
        """Return the stable journal key."""
        return f"{self.task}/{self.demo_index}"


class Queue:
    """Own claims, attempt history, reconciliation, and final publication."""

    def __init__(
        self,
        task_directory: Path,
        data_root: Path,
        run_root: Path,
        target_demos: int,
        *,
        deferred_tasks: tuple[str, ...] = HARD_TASKS,
        task_names: tuple[str, ...] | None = None,
        max_attempts: int = MAX_ATTEMPTS,
        load_on_init: bool = True,
    ) -> None:
        """Load the journal and reconcile it with validated final shards."""
        if target_demos <= 0:
            raise ValueError("target_demos must be positive")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self.task_directory = task_directory
        self.data_root = data_root
        self.run_root = run_root
        self.target_demos = target_demos
        available_tasks = tuple(path.stem for path in discover_tasks(task_directory))
        if task_names is not None and (
            not task_names
            or len(set(task_names)) != len(task_names)
            or not set(task_names).issubset(available_tasks)
        ):
            raise ValueError(
                "task_names must be unique, nonempty, and present in task_directory"
            )
        self.tasks = task_names if task_names is not None else available_tasks
        self.max_attempts = max_attempts
        self.deferred_tasks = set(deferred_tasks)
        self.lock = threading.RLock()
        self.journal = run_root / "events.jsonl"
        self.pairs = {
            f"{task}/{index}": Pair(task, index)
            for task in self.tasks
            for index in range(target_demos)
        }
        self.used_seeds: dict[str, set[int]] = {task: set() for task in self.tasks}
        self.next_seed: dict[str, int] = {task: SEED_FLOOR for task in self.tasks}
        self.last_task = ""
        self.draining = False
        self.coordinator_token: str | None = None
        self.pending: dict[str, deque[str]] = {task: deque() for task in self.tasks}
        self.retries: dict[str, list[tuple[float, int, str]]] = {
            task: [] for task in self.tasks
        }
        self.leased_keys: set[str] = set()
        run_root.mkdir(parents=True, exist_ok=True)
        if load_on_init:
            self._replay()
            self.reconcile()
            self._rebuild_ready()

    def _rebuild_ready(self) -> None:
        """Index claimable pairs without scanning all pairs on each claim."""
        self.pending = {task: deque() for task in self.tasks}
        self.retries = {task: [] for task in self.tasks}
        self.leased_keys = set()
        for pair in self.pairs.values():
            if pair.status == "pending":
                self.pending[pair.task].append(pair.key)
            elif pair.status == "retryable_failure":
                heapq.heappush(
                    self.retries[pair.task],
                    (pair.eligible_at, pair.demo_index, pair.key),
                )
            elif pair.status == "leased":
                self.leased_keys.add(pair.key)

    def _next_available(self, now: float) -> Pair | None:
        task_order = list(self.tasks)
        if self.last_task in task_order:
            pivot = task_order.index(self.last_task) + 1
            task_order = task_order[pivot:] + task_order[:pivot]
        for task in task_order:
            pending = self.pending[task]
            while pending:
                pair = self.pairs[pending.popleft()]
                if pair.status == "pending":
                    return pair
        due: list[tuple[float, int, Pair]] = []
        for task_rank, task in enumerate(task_order):
            retries = self.retries[task]
            while retries:
                eligible_at, _, key = retries[0]
                pair = self.pairs[key]
                if (
                    pair.status != "retryable_failure"
                    or pair.eligible_at != eligible_at
                ):
                    heapq.heappop(retries)
                    continue
                if eligible_at <= now:
                    due.append((eligible_at, task_rank, pair))
                break
        if not due:
            return None
        pair = min(due, key=lambda item: (item[0], item[1]))[2]
        heapq.heappop(self.retries[pair.task])
        return pair

    def _replay(self) -> None:
        """Replay complete, fsynced events; preserve a torn final record."""
        if not self.journal.exists():
            return
        with self.journal.open("rb") as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                    if line[-1:] != b"\n":
                        raise ValueError("Incomplete journal line")
                except (ValueError, json.JSONDecodeError):
                    with self.journal.open("rb") as tail_stream:
                        tail_stream.seek(position)
                        tail = tail_stream.read()
                    quarantine = self.run_root / f"events.torn.{int(time.time())}.bin"
                    quarantine.write_bytes(tail)
                    with self.journal.open("r+b") as writable:
                        writable.truncate(position)
                        writable.flush()
                        os.fsync(writable.fileno())
                    LOGGER.warning("Preserved torn journal tail at %s", quarantine)
                    break
                state = Pair(**event["pair"])
                if state.task not in self.tasks:
                    continue
                if state.key not in self.pairs:
                    raise ValueError(f"Journal contains out-of-scope pair: {state.key}")
                self.pairs[state.key] = state
                if state.seed is not None:
                    self.used_seeds[state.task].add(state.seed)
                    self.next_seed[state.task] = max(
                        self.next_seed[state.task], state.seed + 1
                    )

    def _save(self, pair: Pair) -> None:
        """Durably append a state transition before exposing its result."""
        self._require_ownership()
        entry = json.dumps({"time": time.time(), "pair": asdict(pair)}, sort_keys=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(entry + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _require_ownership(self) -> None:
        """Fail closed if another coordinator took over this run."""
        if self.coordinator_token is None:
            return
        owner_path = self.run_root / "coordinator.lock/owner.json"
        if json.loads(owner_path.read_text())["token"] != self.coordinator_token:
            raise RuntimeError("Coordinator ownership was lost")

    def _final_path(self, pair: Pair) -> Path:
        return self.data_root / pair.task / f"demo_{pair.demo_index:03d}"

    def _validated(self, path: Path, pair: Pair, seed: int | None = None) -> bool:
        if not path.exists():
            return False
        entry = read_shard(path)
        if seed is not None and entry["seed"] != seed:
            raise ValueError(f"Unexpected seed at {path}: {entry['seed']} != {seed}")
        return True

    def _publish(self, pair: Pair) -> None:
        """Publish only the active token's validated staging directory."""
        if pair.status != "leased" or pair.token is None or pair.stage_path is None:
            raise ValueError("Only an active lease may publish")
        self._require_ownership()
        final = self._final_path(pair)
        stage = Path(pair.stage_path)
        published = final.parent / ".published" / stage.name
        if stage.exists():
            self._validated(stage, pair, pair.seed)
            published.parent.mkdir(parents=True, exist_ok=True)
            if published.exists():
                raise FileExistsError(
                    f"Published candidate already exists: {published}"
                )
            os.rename(stage, published)
        self._validated(published, pair, pair.seed)
        if final.exists() or final.is_symlink():
            self._validated(final, pair)
            if not final.is_symlink() or final.resolve() != published.resolve():
                raise FileExistsError(f"Final shard already exists: {final}")
        else:
            # Symlink creation fails with EEXIST; NFS directory rename would overwrite.
            os.symlink(Path(".published") / published.name, final)
        self.used_seeds[pair.task].add(int(pair.seed))
        pair.status = "succeeded"
        self.leased_keys.discard(pair.key)
        pair.outcome = "validated"
        pair.error = None
        self._save(pair)

    def _quarantine(self, pair: Pair) -> None:
        if pair.stage_path is None:
            return
        stage = Path(pair.stage_path)
        if not stage.exists():
            final = self._final_path(pair)
            published = final.parent / ".published" / stage.name
            if published.exists() and not (
                final.is_symlink() and final.resolve() == published.resolve()
            ):
                stage = published
        if not stage.exists():
            return
        destination = self.run_root / "quarantine" / pair.task / stage.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination = destination.with_name(
                destination.name + "-" + uuid.uuid4().hex
            )
        os.rename(stage, destination)
        LOGGER.warning("Preserved partial attempt at %s", destination)

    def reconcile(
        self, *, full_scan: bool = True, include_summary: bool = True
    ) -> dict[str, Any]:
        """Rebuild successes from shards and recover expired leases."""
        with self.lock:
            now = time.time()
            pairs = (
                self.pairs.values()
                if full_scan
                else (self.pairs[key] for key in tuple(self.leased_keys))
            )
            for pair in pairs:
                final = self._final_path(pair)
                if full_scan and (final.exists() or final.is_symlink()):
                    self._validated(final, pair)
                    seed = int(read_shard(final)["seed"])
                    if seed in self.used_seeds[pair.task] and pair.seed != seed:
                        raise ValueError(f"Duplicate seed for {pair.task}: {seed}")
                    self.used_seeds[pair.task].add(seed)
                    self.next_seed[pair.task] = max(self.next_seed[pair.task], seed + 1)
                    if pair.status != "succeeded" or pair.seed != seed:
                        pair.status = "succeeded"
                        self.leased_keys.discard(pair.key)
                        pair.seed = seed
                        pair.outcome = "validated"
                        self._save(pair)
                    continue
                if pair.status == "succeeded":
                    raise FileNotFoundError(f"Succeeded shard disappeared: {final}")
                if pair.status == "leased" and (pair.expires_at or 0) <= now:
                    stage = Path(pair.stage_path) if pair.stage_path else None
                    published = (
                        final.parent / ".published" / stage.name
                        if stage is not None
                        else None
                    )
                    if (stage is not None and stage.exists()) or (
                        published is not None and published.exists()
                    ):
                        try:
                            self._publish(pair)
                            continue
                        except (KeyError, ValueError, OSError, json.JSONDecodeError):
                            # A late worker may still own the partial staging path.
                            pass
                    self._fail(pair, "lease_expired", "Lease expired before validation")
                elif (
                    pair.status == "pending"
                    and pair.task in self.deferred_tasks
                    and pair.outcome != "manual_retry"
                ):
                    pair.status = "deferred"
                    pair.outcome = "task_deferred"
                    self._save(pair)
            return self.summary() if include_summary else {}

    def _fail(self, pair: Pair, outcome: str, error: str) -> None:
        self.leased_keys.discard(pair.key)
        pair.outcome = outcome
        pair.error = error[:1000]
        if pair.attempts >= self.max_attempts:
            pair.status = "deferred"
            pair.eligible_at = 0
        else:
            pair.status = "retryable_failure"
            pair.eligible_at = time.time() + RETRY_DELAYS[min(pair.attempts - 1, 3)]
        self._save(pair)
        if pair.status == "retryable_failure":
            heapq.heappush(
                self.retries[pair.task],
                (pair.eligible_at, pair.demo_index, pair.key),
            )

    def claim(self, owner: str, node: str, pid: int) -> dict[str, Any] | None:
        """Atomically reserve one eligible pair and a fresh seed."""
        with self.lock:
            self.reconcile(full_scan=False, include_summary=False)
            if self.draining:
                return None
            now = time.time()
            pair = self._next_available(now)
            if pair is None:
                return None
            seed = self.next_seed[pair.task]
            if seed > 2**32 - 1:
                raise ValueError(f"Seed space exhausted for {pair.task}")
            self.next_seed[pair.task] += 1
            self.used_seeds[pair.task].add(seed)
            pair.attempts += 1
            pair.seed = seed
            pair.token = uuid.uuid4().hex
            pair.owner = owner
            pair.node = node
            pair.pid = pid
            pair.claimed_at = now
            pair.heartbeat_at = now
            pair.expires_at = now + LEASE_SECONDS
            pair.status = "leased"
            self.leased_keys.add(pair.key)
            pair.outcome = None
            pair.error = None
            pair.stage_path = str(
                self.data_root
                / ".attempts"
                / pair.task
                / f"demo_{pair.demo_index:03d}_{pair.token}"
            )
            self._save(pair)
            self.last_task = pair.task
            return asdict(pair)

    def heartbeat(self, task: str, demo_index: int, token: str) -> bool:
        """Extend only a current, unexpired lease."""
        with self.lock:
            pair = self.pairs[f"{task}/{demo_index}"]
            if pair.status != "leased" or pair.token != token:
                return False
            if (pair.expires_at or 0) <= time.time():
                return False
            pair.heartbeat_at = time.time()
            pair.expires_at = pair.heartbeat_at + LEASE_SECONDS
            self._save(pair)
            return True

    def finish(
        self,
        task: str,
        demo_index: int,
        token: str,
        outcome: str,
        error: str = "",
        elapsed_seconds: float | None = None,
        bytes_written: int | None = None,
        exit_code: int | None = None,
    ) -> bool:
        """Accept a current attempt result and quarantine failed staging."""
        with self.lock:
            pair = self.pairs[f"{task}/{demo_index}"]
            if pair.status != "leased" or pair.token != token:
                self._quarantine_token(task, demo_index, token)
                return False
            if (pair.expires_at or 0) <= time.time():
                return False
            pair.elapsed_seconds = elapsed_seconds
            pair.bytes_written = bytes_written
            pair.exit_code = exit_code
            if outcome == "succeeded":
                try:
                    self._publish(pair)
                except (KeyError, ValueError, OSError, json.JSONDecodeError) as failure:
                    self._fail(pair, "validation_failed", str(failure))
                    self._quarantine(pair)
                return pair.status == "succeeded"
            self._fail(pair, outcome, error)
            self._quarantine(pair)
            return True

    def _quarantine_token(self, task: str, demo_index: int, token: str) -> None:
        """Preserve a stopped stale worker's isolated output."""
        if task not in self.tasks or not token.isalnum():
            return
        stage = self.data_root / ".attempts" / task / f"demo_{demo_index:03d}_{token}"
        if stage.exists():
            destination = self.run_root / "quarantine" / task / stage.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                destination = destination.with_name(
                    destination.name + "-" + uuid.uuid4().hex
                )
            os.rename(stage, destination)

    def release(self, task: str, demo_index: int, token: str) -> bool:
        """Return a stopped attempt to the queue without using a retry."""
        with self.lock:
            pair = self.pairs[f"{task}/{demo_index}"]
            if pair.status != "leased" or pair.token != token:
                return False
            pair.attempts -= 1
            pair.status = "pending"
            self.leased_keys.discard(pair.key)
            pair.outcome = "released"
            pair.eligible_at = 0
            self._save(pair)
            self._quarantine(pair)
            self.pending[pair.task].append(pair.key)
            return True

    def set_deferred(self, task: str, demo_index: int | None, deferred: bool) -> int:
        """Defer or release matching unsucceeded pairs."""
        with self.lock:
            selected = [
                pair
                for pair in self.pairs.values()
                if pair.task == task
                and (demo_index is None or pair.demo_index == demo_index)
            ]
            if not selected:
                raise ValueError(f"No requested pair matches {task}/{demo_index}")
            changed = 0
            for pair in selected:
                if pair.status in {"leased", "succeeded"}:
                    continue
                pair.status = "deferred" if deferred else "pending"
                pair.attempts = pair.attempts if deferred else 0
                pair.eligible_at = 0
                pair.outcome = "manual_defer" if deferred else "manual_retry"
                self._save(pair)
                if not deferred:
                    self.pending[pair.task].append(pair.key)
                changed += 1
            return changed

    def summary(self) -> dict[str, Any]:
        """Return per-status counts and current leases."""
        with self.lock:
            counts: dict[str, int] = {}
            by_task = {task: 0 for task in self.tasks}
            leases: list[dict[str, Any]] = []
            for pair in self.pairs.values():
                counts[pair.status] = counts.get(pair.status, 0) + 1
                if pair.status == "succeeded":
                    by_task[pair.task] += 1
                if pair.status == "leased":
                    leases.append(asdict(pair))
            return {
                "counts": counts,
                "by_task": by_task,
                "leases": leases,
                "draining": self.draining,
            }

    def inspect(self, task: str | None, demo_index: int | None) -> list[dict[str, Any]]:
        """Return matching pair states, including recent failure details."""
        with self.lock:
            return [
                asdict(pair)
                for pair in self.pairs.values()
                if (task is None or pair.task == task)
                and (demo_index is None or pair.demo_index == demo_index)
            ]

    def metrics(self) -> dict[str, float | int | None]:
        """Summarize recorded attempts and validated throughput."""
        attempts: dict[str, tuple[float, dict[str, Any]]] = {}
        if not self.journal.exists():
            return {
                "attempts": 0,
                "successful_attempts": 0,
                "success_rate": None,
                "validated_last_hour": 0,
                "p50_seconds": None,
                "p95_seconds": None,
                "bytes_written": 0,
            }
        with self.lock, self.journal.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                pair = event["pair"]
                token = pair["token"]
                if token and pair["outcome"] in {
                    "validated",
                    "failed",
                    "validation_failed",
                    "lease_expired",
                }:
                    attempts[token] = (event["time"], pair)
        finished = list(attempts.values())
        successes = [item for item in finished if item[1]["outcome"] == "validated"]
        latencies = sorted(
            float(pair["elapsed_seconds"])
            for _, pair in finished
            if pair["elapsed_seconds"] is not None
        )
        return {
            "attempts": len(finished),
            "successful_attempts": len(successes),
            "success_rate": len(successes) / len(finished) if finished else None,
            "validated_last_hour": sum(
                ended_at >= time.time() - 3600 for ended_at, _ in successes
            ),
            "p50_seconds": statistics.median(latencies) if latencies else None,
            "p95_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1]
            if latencies
            else None,
            "bytes_written": sum(pair["bytes_written"] or 0 for _, pair in finished),
        }

    def drain(self) -> dict[str, Any]:
        """Stop new claims while current consumers finish their leases."""
        with self.lock:
            self.draining = True
            return self.summary()

    def quarantine_abandoned(self, confirm_workers_stopped: bool) -> int:
        """Preserve orphan staging after draining and stopping all workers."""
        with self.lock:
            if (
                not confirm_workers_stopped
                or not self.draining
                or self.summary()["leases"]
            ):
                raise ValueError("Confirm workers stopped after drain before cleanup")
            count = 0
            for task in self.tasks:
                for stage in (self.data_root / ".attempts" / task).glob("demo_*"):
                    destination = self.run_root / "quarantine" / task / stage.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        destination = destination.with_name(
                            destination.name + "-" + uuid.uuid4().hex
                        )
                    os.rename(stage, destination)
                    count += 1
                task_root = self.data_root / task
                referenced = {
                    final.resolve()
                    for final in task_root.glob("demo_*")
                    if final.is_symlink()
                }
                for published in (task_root / ".published").glob("demo_*"):
                    if published.resolve() in referenced:
                        continue
                    destination = self.run_root / "quarantine" / task / published.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        destination = destination.with_name(
                            destination.name + "-" + uuid.uuid4().hex
                        )
                    os.rename(published, destination)
                    count += 1
            return count

    def write_manifest(self) -> int:
        """Atomically regenerate a manifest from validated final shards."""
        with self.lock:
            entries = []
            for pair in self.pairs.values():
                final = self._final_path(pair)
                if final.exists() or final.is_symlink():
                    entry = read_shard(final)
                    if (
                        entry["task"] != pair.task
                        or entry["demo_index"] != pair.demo_index
                    ):
                        raise ValueError(f"Unexpected final shard identity: {final}")
                    entries.append(entry)
            self.data_root.mkdir(parents=True, exist_ok=True)
            temporary = self.data_root / f".manifest.{os.getpid()}.tmp"
            temporary.write_text(
                "".join(json.dumps(item, sort_keys=True) + "\n" for item in entries),
                encoding="utf-8",
            )
            os.replace(temporary, self.data_root / "manifest.jsonl")
            return len(entries)


def serve(queue: Queue, host: str, port: int, *, takeover: bool = False) -> None:
    """Serve small JSON claim and administration requests to remote workers."""
    lock_dir = queue.run_root / "coordinator.lock"
    try:
        lock_dir.mkdir()
    except FileExistsError:
        owner_path = lock_dir / "owner.json"
        owner = json.loads(owner_path.read_text()) if owner_path.exists() else {}
        if not takeover or time.time() - lock_dir.stat().st_mtime < 300:
            raise RuntimeError(
                f"Coordinator lock exists: {owner}; stale takeover requires --takeover"
            )
        old = queue.run_root / f"coordinator.lock.stale.{int(time.time())}"
        os.rename(lock_dir, old)
        lock_dir.mkdir()
    token = uuid.uuid4().hex
    owner_path = lock_dir / "owner.json"
    owner_path.write_text(
        json.dumps(
            {
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "token": token,
                "started": time.time(),
            }
        )
    )
    queue.coordinator_token = token
    lock_stop = threading.Event()

    def refresh_lock() -> None:
        while not lock_stop.wait(20):
            if not owner_path.exists():
                return
            os.utime(lock_dir, None)

    lock_thread = threading.Thread(target=refresh_lock, daemon=True)
    lock_thread.start()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length)) if length else {}
                if self.path == "/claim":
                    result = queue.claim(
                        request["owner"], request["node"], request["pid"]
                    )
                elif self.path == "/heartbeat":
                    result = queue.heartbeat(**request)
                elif self.path == "/finish":
                    result = queue.finish(**request)
                elif self.path == "/release":
                    result = queue.release(**request)
                elif self.path == "/reconcile":
                    result = queue.reconcile()
                elif self.path == "/manifest":
                    result = queue.write_manifest()
                elif self.path == "/drain":
                    result = queue.drain()
                elif self.path == "/cleanup":
                    result = queue.quarantine_abandoned(**request)
                elif self.path == "/stop":
                    if queue.summary()["leases"]:
                        raise ValueError(
                            "Drain and wait for active leases before stopping"
                        )
                    result = queue.summary()
                    threading.Thread(target=server.shutdown, daemon=True).start()
                elif self.path == "/set-deferred":
                    result = queue.set_deferred(**request)
                elif self.path == "/inspect":
                    result = queue.inspect(**request)
                elif self.path == "/metrics":
                    result = queue.metrics()
                else:
                    self.send_error(404)
                    return
                payload = json.dumps({"result": result}).encode()
                self.send_response(200)
            except (
                KeyError,
                ValueError,
                OSError,
                RuntimeError,
                json.JSONDecodeError,
            ) as error:
                payload = json.dumps({"error": str(error)}).encode()
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path != "/status":
                self.send_error(404)
                return
            payload = json.dumps(queue.summary()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            LOGGER.debug(format, *args)

    try:
        queue._replay()
        queue.reconcile()
        queue._rebuild_ready()
        with ThreadingHTTPServer((host, port), Handler) as server:
            LOGGER.info("Oracle coordinator listening on %s:%d", host, port)
            server.serve_forever(poll_interval=0.5)
    finally:
        lock_stop.set()
        lock_thread.join(timeout=2)
        if owner_path.exists() and json.loads(owner_path.read_text())["token"] == token:
            shutil.rmtree(lock_dir)


def main() -> None:
    """Start the coordinator or send an operational command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "start",
            "status",
            "reconcile",
            "manifest",
            "retry",
            "defer",
            "inspect",
            "metrics",
            "drain",
            "cleanup",
            "stop",
        ),
    )
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--task-directory", type=Path, default=DEFAULT_TASK_DIRECTORY)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--target-demos", type=int, default=50)
    parser.add_argument("--tasks", nargs="+", help="Task config stems to collect")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--task")
    parser.add_argument("--demo-index", type=int)
    parser.add_argument("--takeover", action="store_true")
    parser.add_argument("--confirm-workers-stopped", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.command == "start":
        queue = Queue(
            args.task_directory,
            args.data_root,
            args.run_root,
            args.target_demos,
            task_names=tuple(args.tasks) if args.tasks else None,
            max_attempts=args.max_attempts,
            load_on_init=False,
        )
        serve(queue, args.host, args.port, takeover=args.takeover)
        return
    from urllib.request import Request, urlopen

    if args.command == "status":
        request = Request(args.url + "/status")
    else:
        body: dict[str, Any] = {}
        route = args.command
        if route in {"retry", "defer"}:
            if args.task is None:
                parser.error("retry/defer requires --task")
            body = {
                "task": args.task,
                "demo_index": args.demo_index,
                "deferred": route == "defer",
            }
            route = "set-deferred"
        elif route == "inspect":
            body = {"task": args.task, "demo_index": args.demo_index}
        elif route == "cleanup":
            body = {"confirm_workers_stopped": args.confirm_workers_stopped}
        request = Request(
            args.url + "/" + route,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
    with urlopen(request, timeout=30) as response:
        print(response.read().decode())


if __name__ == "__main__":
    main()
