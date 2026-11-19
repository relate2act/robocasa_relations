"""Fill the queue from per-task manifests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from robocasa_relations.collection.work_queue import FileQueue, QueueItem
from robocasa_relations.manifest import read_manifest

LOGGER = logging.getLogger(__name__)
DEFAULT_MAX_ATTEMPTS = 20


def build_items(
    manifests: list[Path], config_dir: Path, max_attempts: int
) -> list[QueueItem]:
    """Queue items ordered by demo index, then task (partial runs cover all tasks)."""
    entries = sorted(
        (entry for path in manifests for entry in read_manifest(path)),
        key=lambda entry: (entry.demo, entry.task),
    )
    return [
        QueueItem(
            stem=entry.stem,
            task=entry.task,
            task_yaml=str(config_dir / f"{entry.stem}.yaml"),
            seed=entry.seed,
            max_attempts=max_attempts,
            order=order,
        )
        for order, entry in enumerate(entries)
    ]


def main() -> None:
    """Add the manifests' stems to a queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    added = FileQueue(arguments.queue).enqueue(
        build_items(arguments.manifests, arguments.config_dir, arguments.max_attempts)
    )
    LOGGER.info("enqueued %d stems", added)


if __name__ == "__main__":
    main()
