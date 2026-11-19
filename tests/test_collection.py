"""Queue claims, worker attempt handling and the monitor, with fake runners."""

import json
import os
import threading
import time
from pathlib import Path

import pytest

from robocasa_relations.collection.enqueue import build_items
from robocasa_relations.collection.failures import classify
from robocasa_relations.collection.monitor import (
    MonitorState,
    check_once,
    scan_logs,
    write_status,
)
from robocasa_relations.collection.work_queue import FileQueue, QueueItem
from robocasa_relations.collection.worker import (
    ATTEMPT_SEED_STRIDE,
    AttemptResult,
    WorkerPaths,
    process_item,
    run_slot,
)
from robocasa_relations.manifest import ManifestEntry, write_manifest


def make_items(count: int, max_attempts: int = 3) -> list[QueueItem]:
    return [
        QueueItem(
            f"stem{index}",
            "task_a",
            f"/cfg/stem{index}.yaml",
            100 + index,
            max_attempts,
            index,
        )
        for index in range(count)
    ]


class ScriptedRunner:
    """Succeeds on the listed attempt number per stem (None = never)."""

    def __init__(self, succeed_on: dict[str, int | None]):
        self.succeed_on = succeed_on
        self.calls: list[tuple[str, int]] = []
        self.lock = threading.Lock()

    def run(self, item, seed, output, gpu, log):
        with self.lock:
            attempt = sum(1 for stem, _ in self.calls if stem == item.stem)
            self.calls.append((item.stem, seed))
        success = self.succeed_on.get(item.stem) == attempt
        if success:
            output.mkdir(parents=True)
        return AttemptResult(success, 0.01, 0 if success else 1)


@pytest.fixture
def paths(tmp_path: Path) -> WorkerPaths:
    layout = WorkerPaths(
        tmp_path / "queue", tmp_path / "raw", tmp_path / "events", tmp_path / "logs"
    )
    for directory in (layout.raw, layout.events, layout.logs):
        directory.mkdir()
    return layout


def test_enqueue_is_idempotent(tmp_path: Path) -> None:
    queue = FileQueue(tmp_path / "q")

    assert queue.enqueue(make_items(3)) == 3
    assert queue.enqueue(make_items(5)) == 2
    assert queue.counts()["pending"] == 5


def test_concurrent_claims_never_hand_out_a_stem_twice(tmp_path: Path) -> None:
    queue = FileQueue(tmp_path / "q")
    queue.enqueue(make_items(40))
    claimed: list[str] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        while (item := queue.claim(name)) is not None:
            with lock:
                claimed.append(item.stem)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(claimed) == sorted(item.stem for item in make_items(40))


def test_stale_claims_are_taken_over_and_fresh_ones_are_not(tmp_path: Path) -> None:
    queue = FileQueue(tmp_path / "q", lease_seconds=60)
    queue.enqueue(make_items(1))
    assert queue.claim("old") is not None
    assert queue.claim("other") is None

    lease = tmp_path / "q/claims/stem0/lease.json"
    os.utime(lease, (time.time() - 120, time.time() - 120))

    assert queue.claim("new").stem == "stem0"
    assert json.loads(lease.read_text())["worker"] == "new"


def test_finished_items_are_not_claimed_again(tmp_path: Path) -> None:
    queue = FileQueue(tmp_path / "q")
    queue.enqueue(make_items(2))
    first = queue.claim("w")
    queue.complete(first.stem, {"accepted": True})
    second = queue.claim("w")
    queue.fail(second.stem, {"accepted": False})

    assert queue.claim("w") is None
    assert queue.counts() == {
        "total": 2,
        "done": 1,
        "failed": 1,
        "claimed": 0,
        "pending": 0,
    }


def test_process_item_retries_with_distinct_seeds_and_publishes_atomically(
    paths: WorkerPaths,
) -> None:
    item = make_items(1)[0]
    runner = ScriptedRunner({"stem0": 2})

    result = process_item(item, runner, paths, "w", 0, "0")

    assert result == {
        "accepted": True,
        "attempts": 3,
        "seed": 100 + 2 * ATTEMPT_SEED_STRIDE,
    }
    assert [seed for _, seed in runner.calls] == [
        100,
        100 + ATTEMPT_SEED_STRIDE,
        100 + 2 * ATTEMPT_SEED_STRIDE,
    ]
    assert (paths.raw / "stem0").is_dir()
    assert not list((paths.raw / ".tmp").iterdir())
    events = [
        json.loads(line)
        for line in next(paths.events.glob("*.jsonl")).read_text().splitlines()
    ]
    assert [event["success"] for event in events] == [False, False, True]


def test_process_item_reports_exhausted_budget(paths: WorkerPaths) -> None:
    result = process_item(make_items(1, 2)[0], ScriptedRunner({}), paths, "w", 0, "0")

    assert result == {"accepted": False, "attempts": 2, "seed": None}
    assert not (paths.raw / "stem0").exists()


def test_existing_shard_is_not_recollected(paths: WorkerPaths) -> None:
    (paths.raw / "stem0").mkdir()
    runner = ScriptedRunner({})

    result = process_item(make_items(1)[0], runner, paths, "w", 0, "0")

    assert result["accepted"] and runner.calls == []


def test_run_slot_drains_the_queue_and_resumes_after_interruption(
    paths: WorkerPaths,
) -> None:
    queue = FileQueue(paths.queue)
    queue.enqueue(make_items(4))
    runner = ScriptedRunner({f"stem{i}": 0 for i in range(4)})

    class Interrupt(RuntimeError):
        pass

    class FailingRunner(ScriptedRunner):
        def run(self, item, seed, output, gpu, log):
            if item.stem == "stem2":
                raise Interrupt
            return super().run(item, seed, output, gpu, log)

    with pytest.raises(Interrupt):
        run_slot(
            queue,
            FailingRunner({f"stem{i}": 0 for i in range(4)}),
            paths,
            "w",
            0,
            "0",
            threading.Event(),
        )
    assert queue.counts()["done"] == 2 and queue.counts()["claimed"] == 0

    run_slot(queue, runner, paths, "w2", 0, "0", threading.Event())

    assert queue.counts()["done"] == 4
    assert sorted(path.name for path in paths.raw.iterdir() if path.name != ".tmp") == [
        f"stem{i}" for i in range(4)
    ]


def test_build_items_interleaves_tasks_by_demo(tmp_path: Path) -> None:
    def entry(task: str, demo: int) -> ManifestEntry:
        return ManifestEntry(
            task,
            demo,
            "base",
            "train",
            12,
            12,
            demo,
            f"{task}_{demo}",
            "island_island_group",
        )

    write_manifest([entry("b", 0), entry("b", 1)], tmp_path / "b.json")
    write_manifest([entry("a", 0), entry("a", 1)], tmp_path / "a.json")

    items = build_items([tmp_path / "b.json", tmp_path / "a.json"], Path("/cfg"), 5)

    assert [item.stem for item in items] == ["a_0", "b_0", "a_1", "b_1"]
    assert items[0].task_yaml == "/cfg/a_0.yaml" and items[0].max_attempts == 5


def write_event(
    paths: WorkerPaths, worker: str, host: str, task: str, ts: float, success: bool
) -> None:
    with (paths.events / f"{worker}.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "ts": ts,
                    "worker": worker,
                    "host": host,
                    "task": task,
                    "slot": 0,
                    "stem": f"{task}_stem",
                    "success": success,
                    "return_code": 0 if success else 1,
                    "timed_out": False,
                }
            )
            + "\n"
        )


def test_monitor_reports_stalls_log_faults_job_states_and_counts(
    tmp_path: Path, paths: WorkerPaths
) -> None:
    queue = FileQueue(paths.queue)
    queue.enqueue(make_items(3))
    queue.claim("hostA_1/slot0")
    now = time.time()
    write_event(paths, "hostA_1", "hostA", "task_a", now - 30 * 60, False)
    write_event(paths, "hostB_2", "hostB", "task_a", now - 30 * 60, True)
    (paths.logs / "hostA_1_slot0.log").write_text(
        "ok\nOSError: [Errno 122] Disk quota exceeded\n"
    )
    state = MonitorState()
    squeue = lambda: [{"id": "7", "state": "FAILED", "name": "collect", "reason": ""}]  # noqa: E731

    status, faults = check_once(
        tmp_path, paths.queue, state, now=now, squeue=squeue, min_free_gigabytes=0
    )

    assert "worker hostA_1 made no attempt for 20 min" in faults
    assert not any("hostB_2" in fault for fault in faults)
    assert "slurm job 7 collect is FAILED" in faults
    assert any("quota" in fault for fault in faults)
    assert status["accepted_by_host"] == {"hostB": 1}
    assert status["attempts_by_task"] == {"task_a": 2}
    assert status["queue"]["claimed"] == 1

    _, repeated = check_once(
        tmp_path, paths.queue, state, now=now, squeue=squeue, min_free_gigabytes=0
    )

    assert repeated == []
    write_status(tmp_path, status, faults)
    assert "1 claimed" in (tmp_path / "status.md").read_text()
    assert len((tmp_path / "faults.jsonl").read_text().splitlines()) == len(faults)


def test_log_scan_only_reads_new_lines(paths: WorkerPaths) -> None:
    log = paths.logs / "w.log"
    log.write_text("OSError: [Errno 122] Disk quota exceeded\n")
    state = MonitorState()

    assert scan_logs(paths.logs, state) == ["w.log: 1 x quota"]
    assert scan_logs(paths.logs, state) == []
    with log.open("a") as stream:
        stream.write("EGL_BAD_ALLOC\n")
    assert scan_logs(paths.logs, state) == ["w.log: 1 x gl"]


def test_monitor_flags_low_free_space(tmp_path: Path, paths: WorkerPaths) -> None:
    _, faults = check_once(
        tmp_path,
        paths.queue,
        MonitorState(),
        now=time.time(),
        squeue=lambda: [],
        min_free_gigabytes=10**9,
    )

    assert any("GB free" in fault for fault in faults)


def test_subprocess_runner_points_tempfiles_at_the_tmp_root(
    tmp_path: Path, monkeypatch
) -> None:
    from robocasa_relations.collection import worker

    captured = {}

    def fake_run(command, env, **kwargs):
        captured["env"] = env
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    output = tmp_path / "out"
    output.mkdir()
    runner = worker.SubprocessRunner(tmp_path / "scratch" / "tmp")

    result = runner.run(make_items(1)[0], 5, output, "0", tmp_path / "log.txt")

    assert result.success
    assert captured["env"]["TMPDIR"] == str(tmp_path / "scratch" / "tmp")
    assert (tmp_path / "scratch" / "tmp").is_dir()


def test_subprocess_runner_detects_with_the_three_v1_cameras(
    tmp_path: Path, monkeypatch
) -> None:
    from robocasa_relations.collection import worker

    captured = {}

    def fake_run(command, env, **kwargs):
        captured["command"] = command
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    output = tmp_path / "out"
    output.mkdir()

    worker.SubprocessRunner().run(make_items(1)[0], 5, output, "0", tmp_path / "log")

    command = captured["command"]
    start = command.index("--detection-cameras")
    assert command[start + 1 : start + 4] == [
        "robot_left",
        "robot_right",
        "robot_and_counter",
    ]
    assert command[start + 4] == "--video-cameras"


def test_failed_attempts_are_classified_from_slot_logs(tmp_path: Path) -> None:
    import json

    from robocasa_relations.collection.failures import (
        FAILURE_CLASSES,
        attempt_records,
        classify,
    )

    lines = {
        "already_satisfied": "RuntimeError: Command 1 is already satisfied before "
        "execution: move(a, left_of, b)",
        "grasp": "PickPlaceExecutionError: command 0 planning: planned transport: "
        "object 'peach' slipped from the gripper",
        "planning_placement": "PickPlaceExecutionError: command 1 planning: "
        "constrained placement: No collision-free IK solution",
        "planning_lift": "PickPlaceExecutionError: command 1 planning: "
        "constrained lift: Constrained Cartesian IK failed",
        "invalid_depth": "PickPlaceExecutionError: command 1 precondition: "
        "Invalid raw depth from camera robot_left: min=-2.9",
        "other": "ValueError: something new",
    }
    (tmp_path / "events").mkdir()
    (tmp_path / "logs").mkdir()
    events, log = [], ""
    for index, text in enumerate(lines.values()):
        events.append(
            {
                "ts": float(index),
                "worker": "w",
                "slot": 0,
                "stem": f"s{index}",
                "task": "t",
                "success": False,
                "return_code": 1,
                "timed_out": False,
            }
        )
        log += f"Traceback...\n{text}\nRuntimeError: Collected 0/1 successful x\n"
    events.append({**events[0], "ts": 10.0, "stem": "timeout", "return_code": None})
    events[-1]["timed_out"] = True
    (tmp_path / "events/w.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "logs/w_slot0.log").write_text(log)

    records = attempt_records(tmp_path)

    assert [record["failure_class"] for record in records] == [
        *lines,
        "timeout",
    ]
    assert set(lines) | {"timeout"} <= set(FAILURE_CLASSES)
    assert classify(
        "PickPlaceExecutionError: ... Gripper converged without grasping"
    ) == ("grasp")
    assert classify(
        "PickPlaceExecutionError: command 0 execution: Gripper timed out while "
        "executing 'close gripper'"
    ) == ("grasp")
    assert classify(
        "PickPlaceExecutionError: command 1 postcondition: Postcondition failed: "
        "lemon in pot"
    ) == ("postcondition")
    assert classify(
        "PickPlaceExecutionError: command 2 precondition: Destination is out of the "
        "robot's reach: lateral minimum is -0.4900 m, bounding-box extent is -0.5232 m"
    ) == ("precondition_reach")


class InvalidDepthRunner:
    """Every attempt of the listed stems reports invalid depth; others succeed."""

    def __init__(self, invalid_stems: set[str]):
        self.invalid_stems = invalid_stems
        self.calls: list[tuple[str, int]] = []

    def run(self, item, seed, output, gpu, log):
        self.calls.append((item.stem, seed))
        if item.stem in self.invalid_stems:
            return AttemptResult(False, 0.01, 1, invalid_depth=True)
        output.mkdir(parents=True)
        return AttemptResult(True, 0.01, 0)


def test_stem_with_repeated_invalid_depth_is_released_and_not_reclaimed_by_the_slot(
    tmp_path: Path, paths: WorkerPaths
) -> None:
    queue = FileQueue(tmp_path / "queue")
    queue.enqueue(make_items(2, max_attempts=10))
    runner = InvalidDepthRunner({"stem0"})
    stop = threading.Event()

    run_slot(queue, runner, paths, "w", 0, "0", stop)

    assert [stem for stem, _ in runner.calls].count("stem0") == 3
    assert queue.attempts_made("stem0") == 3
    assert queue.counts()["done"] == 1
    assert queue.counts()["claimed"] == 0
    assert queue.counts()["failed"] == 0


def test_released_stem_continues_its_attempt_numbers_on_the_next_slot(
    tmp_path: Path, paths: WorkerPaths
) -> None:
    queue = FileQueue(tmp_path / "queue")
    queue.enqueue(make_items(1, max_attempts=10))
    stop = threading.Event()
    first = InvalidDepthRunner({"stem0"})
    run_slot(queue, first, paths, "w", 0, "0", stop)

    second = InvalidDepthRunner(set())
    run_slot(queue, second, paths, "w", 1, "0", stop)

    assert second.calls == [("stem0", 100 + 3 * ATTEMPT_SEED_STRIDE)]
    assert queue.counts()["done"] == 1


def test_finished_stem_keeps_its_claim_so_no_second_worker_reruns_it(
    tmp_path: Path,
) -> None:
    queue = FileQueue(tmp_path / "queue", lease_seconds=0.0)
    queue.enqueue(make_items(1))
    item = queue.claim("w1")
    assert item is not None
    queue.fail(item.stem, {"accepted": False})
    # Even where the failed record is not visible yet, the claim still exists.
    (tmp_path / "queue" / "failed" / f"{item.stem}.json").unlink()
    time.sleep(0.01)

    assert queue.claim("w2") is None
    assert queue.counts()["claimed"] == 0
    assert queue.claim_holders() == set()


def test_completion_check_and_missing_object_are_classified() -> None:
    assert classify(
        "ValueError: Command relation move(apple, on, plate) is false at completion "
        "state 391"
    ) == ("completion_check")
    assert classify(
        "PickPlaceExecutionError: command 0 localization: Object 'potato' is not "
        "visible in any detection camera"
    ) == ("not_visible")


def test_simultaneous_takeover_of_a_stale_claim_has_one_winner(tmp_path: Path) -> None:
    queue = FileQueue(tmp_path / "queue")
    queue.enqueue(make_items(1))
    assert queue.claim("old") is not None
    long_ago = time.time() - 2 * queue.lease_seconds
    os.utime(tmp_path / "queue/claims/stem0/lease.json", (long_ago, long_ago))
    wins: list[str] = []
    barrier = threading.Barrier(16)

    def take_over(name: str) -> None:
        barrier.wait()
        for _ in range(20):
            if queue.claim(name) is not None:
                wins.append(name)
                return

    threads = [threading.Thread(target=take_over, args=(f"w{i}",)) for i in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(wins) == 1
    assert queue.counts()["claimed"] == 1
    assert queue.claim_holders() == {wins[0]}
