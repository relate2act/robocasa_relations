"""Tests for durable claims and fenced shard publication."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import pytest

from robocasa_relations.scripts.natural_oracle_collection import scan_shards
from robocasa_relations.scripts.oracle_queue import Queue


def make_shard(path: Path, seed: int) -> None:
    """Create a minimal shard accepted by the shared validator."""
    files = {
        "meta/info.json": {"total_episodes": 1},
        "extras/episode_000000/episode.json": {
            "seed": seed,
            "num_frames": 3,
            "metadata": {
                "motion_metrics": {
                    "collision_count": 0,
                    "maximum_orientation_deviation_degrees": 1.0,
                }
            },
        },
    }
    for name, payload in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload))
    for name in ("extras/schema.json", "data/chunk-000/file-000.parquet", "review.mp4"):
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"valid")


def make_queue(tmp_path: Path, count: int = 2) -> Queue:
    task_dir = tmp_path / "tasks"
    task_dir.mkdir(exist_ok=True)
    (task_dir / "easy.yaml").touch()
    return Queue(
        task_dir, tmp_path / "data", tmp_path / "run", count, deferred_tasks=()
    )


def test_concurrent_claims_are_unique(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 20)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(
            pool.map(lambda index: queue.claim(str(index), "node", index), range(20))
        )
    assert len({(claim["task"], claim["demo_index"]) for claim in claims}) == 20
    assert len({claim["token"] for claim in claims}) == 20
    assert len({claim["seed"] for claim in claims}) == 20


def test_selected_tasks_and_attempt_limit(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "easy.yaml").touch()
    (task_dir / "other.yaml").touch()
    queue = Queue(
        task_dir,
        tmp_path / "data",
        tmp_path / "run",
        1,
        task_names=("easy",),
        max_attempts=2,
        deferred_tasks=(),
    )
    assert set(queue.pairs) == {"easy/0"}
    first = queue.claim("worker", "node", 1)
    assert first is not None
    assert queue.finish("easy", 0, first["token"], "failed")
    queue.pairs["easy/0"].eligible_at = 0
    queue._rebuild_ready()
    second = queue.claim("worker", "node", 1)
    assert second is not None
    assert queue.finish("easy", 0, second["token"], "failed")
    assert queue.pairs["easy/0"].status == "deferred"
    assert queue.claim("worker", "node", 1) is None


def test_selected_task_replay_ignores_other_tasks_in_journal(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "easy.yaml").touch()
    (task_dir / "other.yaml").touch()
    run_root = tmp_path / "run"
    run_root.mkdir()
    events = [
        {"pair": {"task": "other", "demo_index": 0, "status": "succeeded"}},
        {
            "pair": {
                "task": "easy",
                "demo_index": 0,
                "status": "retryable_failure",
                "attempts": 1,
            }
        },
    ]
    (run_root / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )

    queue = Queue(
        task_dir,
        tmp_path / "data",
        run_root,
        1,
        task_names=("easy",),
        deferred_tasks=(),
    )

    assert set(queue.pairs) == {"easy/0"}
    assert queue.pairs["easy/0"].status == "retryable_failure"


def test_publish_and_restart_recover_final_shard(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    make_shard(Path(claim["stage_path"]), claim["seed"])
    assert queue.finish("easy", claim["demo_index"], claim["token"], "succeeded")
    final = tmp_path / "data/easy" / f"demo_{claim['demo_index']:03d}"
    assert final.is_dir()
    assert final.is_symlink()
    restarted = make_queue(tmp_path)
    assert restarted.pairs[f"easy/{claim['demo_index']}"].status == "succeeded"
    assert restarted.write_manifest() == 1
    assert restarted.metrics()["successful_attempts"] == 1
    manifest = json.loads((tmp_path / "data/manifest.jsonl").read_text())
    assert manifest["path"] == str(final)


def test_expired_lease_recovers_valid_stage_before_reissue(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    make_shard(Path(claim["stage_path"]), claim["seed"])
    queue.pairs["easy/0"].expires_at = time.time() - 1
    queue._save(queue.pairs["easy/0"])
    restarted = make_queue(tmp_path, 1)
    assert restarted.pairs["easy/0"].status == "succeeded"
    assert restarted.claim("worker2", "node", 2) is None


def test_restart_completes_interrupted_publication(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    stage = Path(claim["stage_path"])
    make_shard(stage, claim["seed"])
    published = tmp_path / "data/easy/.published" / stage.name
    published.parent.mkdir(parents=True)
    stage.rename(published)
    queue.pairs["easy/0"].expires_at = time.time() - 1
    queue._save(queue.pairs["easy/0"])
    restarted = make_queue(tmp_path, 1)
    assert restarted.pairs["easy/0"].status == "succeeded"
    assert (tmp_path / "data/easy/demo_000").is_symlink()


def test_stale_token_cannot_publish_new_lease(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    old = queue.claim("old", "node", 1)
    assert old is not None
    queue.pairs["easy/0"].expires_at = time.time() - 1
    queue._save(queue.pairs["easy/0"])
    queue.reconcile()
    queue.set_deferred("easy", 0, False)
    new = queue.claim("new", "node", 2)
    assert new is not None
    make_shard(Path(old["stage_path"]), old["seed"])
    assert not queue.finish("easy", 0, old["token"], "succeeded")
    assert not (tmp_path / "data/easy/demo_000").exists()
    assert (tmp_path / "run/quarantine/easy" / Path(old["stage_path"]).name).exists()
    assert old["seed"] != new["seed"]


def test_partial_output_is_quarantined_and_retryable(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    Path(claim["stage_path"]).mkdir(parents=True)
    assert queue.finish("easy", 0, claim["token"], "succeeded") is False
    assert queue.pairs["easy/0"].status == "retryable_failure"
    assert (tmp_path / "run/quarantine/easy" / Path(claim["stage_path"]).name).exists()


def test_existing_duplicate_seed_aborts_startup(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    make_shard(tmp_path / "data/easy/demo_000", 10)
    make_shard(tmp_path / "data/easy/demo_001", 10)
    with pytest.raises(ValueError, match="Duplicate seed"):
        queue.reconcile()


def test_publication_never_replaces_existing_final(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    make_shard(Path(claim["stage_path"]), claim["seed"])
    final = tmp_path / "data/easy/demo_000"
    make_shard(final, 42)
    assert not queue.finish("easy", 0, claim["token"], "succeeded")
    assert (
        json.loads((final / "extras/episode_000000/episode.json").read_text())["seed"]
        == 42
    )
    assert (tmp_path / "run/quarantine/easy" / Path(claim["stage_path"]).name).exists()


def test_restart_preserves_torn_journal_tail(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 1)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    with queue.journal.open("ab") as stream:
        stream.write(b'{"partial":')
    restarted = make_queue(tmp_path, 1)
    assert restarted.pairs["easy/0"].token == claim["token"]
    assert list((tmp_path / "run").glob("events.torn.*.bin"))


def test_difficult_task_requires_manual_release(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "hard.yaml").touch()
    queue = Queue(
        task_dir,
        tmp_path / "data",
        tmp_path / "run",
        1,
        deferred_tasks=("hard",),
    )
    assert queue.claim("worker", "node", 1) is None
    assert queue.set_deferred("hard", None, False) == 1
    restarted = Queue(
        task_dir,
        tmp_path / "data",
        tmp_path / "run",
        1,
        deferred_tasks=("hard",),
    )
    assert restarted.claim("worker", "node", 1) is not None


def test_scan_handles_indices_above_three_digits(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "easy.yaml").touch()
    data_root = tmp_path / "data"
    make_shard(data_root / "easy/demo_1000", 42)
    entries, invalid = scan_shards(task_dir, data_root, 1001)
    assert invalid == []
    assert entries[0]["demo_index"] == 1000


def test_cleanup_preserves_published_shards_and_moves_orphans(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, 2)
    claim = queue.claim("worker", "node", 1)
    assert claim is not None
    make_shard(Path(claim["stage_path"]), claim["seed"])
    assert queue.finish("easy", claim["demo_index"], claim["token"], "succeeded")
    final = tmp_path / "data/easy/demo_000"
    orphan = tmp_path / "data/easy/.published/demo_001_orphan"
    orphan.mkdir(parents=True)
    queue.drain()
    assert queue.quarantine_abandoned(True) == 1
    assert final.is_symlink()
    assert (tmp_path / "run/quarantine/easy/demo_001_orphan").is_dir()
