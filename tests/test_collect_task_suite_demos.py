"""Tests for the bounded task-suite collection runner."""

import json
import subprocess
import time
from pathlib import Path

import pytest

from robocasa_relations.scripts.collect_task_suite_demos import (
    _get_attempt_log_path,
    _get_attempt_seed,
    _is_complete,
    _require_new_or_complete_output,
    collect_task_suite_demos,
    discover_tasks,
)


def test_discover_tasks_is_sorted(tmp_path: Path) -> None:
    (tmp_path / "second.yaml").touch()
    (tmp_path / "first.yaml").touch()

    tasks = discover_tasks(tmp_path)

    assert [task.name for task in tasks] == ["first.yaml", "second.yaml"]


def test_complete_output_is_resumable(tmp_path: Path) -> None:
    output_dir = tmp_path / "task"
    info_path = output_dir / "meta" / "info.json"
    info_path.parent.mkdir(parents=True)
    info_path.write_text(json.dumps({"total_episodes": 50}), encoding="utf-8")

    assert _is_complete(output_dir, 50)
    _require_new_or_complete_output(output_dir, 50)


def test_partial_output_is_rejected(tmp_path: Path) -> None:
    output_dir = tmp_path / "task"
    output_dir.mkdir()

    with pytest.raises(FileExistsError, match="cannot be resumed"):
        _require_new_or_complete_output(output_dir, 50)


def test_one_episode_metadata_without_data_is_incomplete(tmp_path: Path) -> None:
    output_dir = tmp_path / "task" / "demo_000"
    info_path = output_dir / "meta" / "info.json"
    info_path.parent.mkdir(parents=True)
    info_path.write_text(json.dumps({"total_episodes": 1}), encoding="utf-8")

    assert not _is_complete(output_dir, 1)


def test_unknown_selected_task_is_rejected(tmp_path: Path) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()

    with pytest.raises(ValueError, match="Unknown tasks: missing"):
        collect_task_suite_demos(
            task_directory,
            tmp_path / "output",
            num_demos=1,
            workers=1,
            base_seed=0,
            max_attempts=1,
            review_video_fps=60,
            task_names=("missing",),
        )


def test_per_demo_sharding_is_the_default_and_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def succeed_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", succeed_attempt)
    collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=1,
        workers=1,
        base_seed=0,
        max_attempts=1,
        review_video_fps=60,
        minimum_free_gib=0,
    )

    assert commands[0][commands[0].index("--output") + 1].endswith("known/demo_000")

    with pytest.raises(ValueError, match="Per-demo sharding is required"):
        collect_task_suite_demos(
            task_directory,
            tmp_path / "unsharded-output",
            num_demos=1,
            workers=1,
            base_seed=0,
            max_attempts=1,
            review_video_fps=60,
            shard_by_demo=False,
        )


def test_sharded_attempt_limit_is_per_demo(tmp_path: Path) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()

    results = collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=2,
        workers=1,
        base_seed=0,
        max_attempts=1,
        review_video_fps=60,
        task_names=(),
        shard_by_demo=True,
    )

    assert results == []


def test_sharded_retries_use_fresh_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def fail_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fail_attempt)
    results = collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=1,
        workers=1,
        base_seed=50,
        max_attempts=3,
        review_video_fps=60,
        minimum_free_gib=0,
        shard_by_demo=True,
    )

    assert len(commands) == 3
    assert [command[command.index("--seed") + 1] for command in commands] == [
        "50",
        "51",
        "52",
    ]
    assert all(
        command[command.index("--max-attempts") + 1] == "1" for command in commands
    )
    assert results[0].log_path.endswith("demo_000_attempt_002.log")


def test_sharded_task_is_skipped_after_attempt_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def fail_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fail_attempt)
    output_root = tmp_path / "output"
    results = collect_task_suite_demos(
        task_directory,
        output_root,
        num_demos=3,
        workers=1,
        base_seed=10,
        max_attempts=2,
        review_video_fps=60,
        minimum_free_gib=0,
        shard_by_demo=True,
    )

    assert len(commands) == 2
    assert [(result.demo_index, result.return_code) for result in results] == [(0, 1)]
    status = json.loads((output_root / "collection_status.json").read_text())
    assert status["skipped_tasks"] == ["known"]


def test_sharded_attempt_names_are_stable(tmp_path: Path) -> None:
    assert _get_attempt_seed(100, 2, 5, 3) == 113
    assert _get_attempt_log_path(tmp_path, "task", 2, 3) == (
        tmp_path / "task" / "demo_002_attempt_003.log"
    )


def test_custom_status_path_and_disabled_writer_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def fail_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fail_attempt)
    status_path = tmp_path / "status" / "known.json"
    collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=1,
        workers=1,
        base_seed=0,
        max_attempts=1,
        review_video_fps=60,
        minimum_free_gib=0,
        shard_by_demo=True,
        status_path=status_path,
        serialize_writes=False,
    )

    assert "--writer-lock-file" not in commands[0]
    assert status_path.is_file()


def test_deadline_stops_before_starting_an_attempt(tmp_path: Path) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()

    results = collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=1,
        workers=1,
        base_seed=0,
        max_attempts=1,
        review_video_fps=60,
        shard_by_demo=True,
        stop_before_epoch=time.time() - 1,
    )

    assert results[0].return_code == 75
    status = json.loads((tmp_path / "output/collection_status.json").read_text())
    assert status["skipped_tasks"] == []


def test_sharded_collection_can_start_at_later_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def fail_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fail_attempt)
    results = collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=50,
        workers=1,
        base_seed=2000,
        max_attempts=1,
        review_video_fps=60,
        minimum_free_gib=0,
        shard_by_demo=True,
        demo_start_index=35,
    )

    assert len(commands) == 1
    assert "demo_035" in commands[0][commands[0].index("--output") + 1]
    assert results[0].demo_index == 35


def test_sharded_collection_stops_at_exclusive_end_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()
    commands: list[list[str]] = []

    def succeed_attempt(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", succeed_attempt)
    results = collect_task_suite_demos(
        task_directory,
        tmp_path / "output",
        num_demos=50,
        workers=1,
        base_seed=2000,
        max_attempts=1,
        review_video_fps=60,
        minimum_free_gib=0,
        shard_by_demo=True,
        demo_start_index=25,
        demo_end_index=27,
    )

    assert [result.demo_index for result in results] == [25, 26]
    assert [command[command.index("--output") + 1] for command in commands] == [
        str(tmp_path / "output/known/demo_025"),
        str(tmp_path / "output/known/demo_026"),
    ]


def test_sharded_collection_rejects_invalid_end_index(tmp_path: Path) -> None:
    task_directory = tmp_path / "tasks"
    task_directory.mkdir()
    (task_directory / "known.yaml").touch()

    with pytest.raises(ValueError, match="valid sharded demo range"):
        collect_task_suite_demos(
            task_directory,
            tmp_path / "output",
            num_demos=50,
            workers=1,
            base_seed=2000,
            max_attempts=1,
            review_video_fps=60,
            shard_by_demo=True,
            demo_start_index=25,
            demo_end_index=25,
        )
