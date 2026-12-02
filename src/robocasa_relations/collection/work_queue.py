"""File-based work queue with atomic claims and heartbeat leases.

Layout under ``root``: ``items/<order>_<stem>.json`` (the work),
``claims/<stem>/lease.json`` (a claim made with an atomic ``mkdir``; its mtime is the
heartbeat), ``done/<stem>.json`` and ``failed/<stem>.json``. A claim whose heartbeat is
older than ``lease_seconds`` is stale and is taken over by renaming it away, so only one
worker wins the takeover.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_LEASE_SECONDS = 900.0
FINISHED_MARKER = "finished"


@dataclass(frozen=True)
class QueueItem:
    """One stem to collect: a task yaml, its base seed and an attempt budget."""

    stem: str
    task: str
    task_yaml: str
    seed: int
    max_attempts: int
    order: int


class FileQueue:
    """Queue shared by workers on different nodes through a common filesystem."""

    def __init__(self, root: Path, lease_seconds: float = DEFAULT_LEASE_SECONDS):
        """Open (and create) the queue directories under ``root``."""
        self.root = root
        self.lease_seconds = lease_seconds
        for name in ("items", "claims", "done", "failed", "progress"):
            (root / name).mkdir(parents=True, exist_ok=True)

    def enqueue(self, items: list[QueueItem]) -> int:
        """Add items that are not queued yet; returns how many were added."""
        added = 0
        for item in items:
            path = self.root / "items" / f"{item.order:06d}_{item.stem}.json"
            if any((self.root / "items").glob(f"*_{item.stem}.json")):
                continue
            path.write_text(json.dumps(asdict(item)))
            added += 1
        return added

    def claim(
        self, worker: str, skip: frozenset[str] | set[str] = frozenset()
    ) -> QueueItem | None:
        """Claim the first unfinished, unheld item whose stem is not in ``skip``."""
        for path in sorted((self.root / "items").glob("*.json")):
            item = QueueItem(**json.loads(path.read_text()))
            if item.stem in skip or self._finished(item.stem):
                continue
            if not self._try_claim(item.stem, worker):
                continue
            if self._finished(item.stem):
                self.release(item.stem)
                continue
            return item
        return None

    def heartbeat(self, stem: str) -> None:
        """Refresh the lease of a claimed stem."""
        os.utime(self.root / "claims" / stem / "lease.json")

    def attempts_made(self, stem: str) -> int:
        """Return how many attempts earlier claims of a stem used (0 when none)."""
        path = self.root / "progress" / f"{stem}.json"
        return json.loads(path.read_text())["attempts"] if path.exists() else 0

    def record_attempts(self, stem: str, attempts: int) -> None:
        """Remember the attempts used so far, for the next claim of the stem."""
        (self.root / "progress" / f"{stem}.json").write_text(
            json.dumps({"attempts": attempts})
        )

    def release(self, stem: str) -> None:
        """Give a claim back without finishing the item."""
        claim = self.root / "claims" / stem
        (claim / "lease.json").unlink(missing_ok=True)
        claim.rmdir()

    def complete(self, stem: str, result: dict[str, Any]) -> None:
        """Mark an item accepted and drop its claim."""
        self._finish("done", stem, result)

    def fail(self, stem: str, result: dict[str, Any]) -> None:
        """Mark an item as exhausted its attempts and drop its claim."""
        self._finish("failed", stem, result)

    def counts(self) -> dict[str, int]:
        """Return pending, claimed, done and failed item counts."""
        total = len(list((self.root / "items").glob("*.json")))
        done = len(list((self.root / "done").glob("*.json")))
        failed = len(list((self.root / "failed").glob("*.json")))
        claimed = sum(
            not (claim / FINISHED_MARKER).exists() for claim in self._live_claims()
        )
        return {
            "total": total,
            "done": done,
            "failed": failed,
            "claimed": claimed,
            "pending": total - done - failed - claimed,
        }

    def claim_holders(self) -> set[str]:
        """Return the worker names (without slot suffix) that hold a claim."""
        holders = set()
        for claim in self._live_claims():
            lease = claim / "lease.json"
            if lease.exists():
                holders.add(json.loads(lease.read_text())["worker"].split("/")[0])
        return holders

    def _finished(self, stem: str) -> bool:
        return (self.root / "done" / f"{stem}.json").exists() or (
            self.root / "failed" / f"{stem}.json"
        ).exists()

    def _finish(self, kind: str, stem: str, result: dict[str, Any]) -> None:
        """Record the result and keep the claim directory as a finished marker.

        Another host can still see the stem as unfinished for a while (NFS caches
        missing files), but ``mkdir`` of an existing claim is decided by the server, so
        a kept claim stops a second worker from running the stem again.
        """
        claim = self.root / "claims" / stem
        (self.root / kind / f"{stem}.json").write_text(json.dumps(result))
        (claim / FINISHED_MARKER).write_text("")
        (claim / "lease.json").unlink(missing_ok=True)

    def _try_claim(self, stem: str, worker: str) -> bool:
        claim = self.root / "claims" / stem
        try:
            try:
                claim.mkdir()
            except FileExistsError:
                if not self._take_over_stale(claim, stem):
                    return False
            (claim / "lease.json").write_text(
                json.dumps({"worker": worker, "claimed_at": time.time()})
            )
        except OSError:
            return False  # lost a race to another worker
        return True

    def _take_over_stale(self, claim: Path, stem: str) -> bool:
        """Replace a stale claim; only one worker at a time may try.

        Staleness check, removal and the new claim happen under a ``mkdir`` lock, so a
        second worker that also saw the claim as stale cannot remove the first one's
        fresh claim (that made two workers run the same stem).
        """
        lock = claim.with_name(f"{stem}.takeover")
        try:
            lock.mkdir()
        except FileExistsError:
            if self._age(lock) > self.lease_seconds:
                shutil.rmtree(lock, ignore_errors=True)
            return False
        try:
            if not self._is_stale(claim):
                return False
            try:
                claim.rename(claim.with_name(f"{stem}.stale.{uuid.uuid4().hex}"))
                claim.mkdir()
            except OSError:
                return False
            return True
        finally:
            shutil.rmtree(lock, ignore_errors=True)

    def _live_claims(self) -> list[Path]:
        """Claim directories of stems, without removed (``.stale.``) or lock dirs."""
        return [
            claim
            for claim in (self.root / "claims").iterdir()
            if ".stale." not in claim.name and not claim.name.endswith(".takeover")
        ]

    @staticmethod
    def _age(path: Path) -> float:
        return time.time() - path.stat().st_mtime

    def _is_stale(self, claim: Path) -> bool:
        if (claim / FINISHED_MARKER).exists():
            return False
        try:
            age = time.time() - (claim / "lease.json").stat().st_mtime
        except FileNotFoundError:
            age = time.time() - claim.stat().st_mtime
        return age > self.lease_seconds
