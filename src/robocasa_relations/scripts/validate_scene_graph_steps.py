"""Regenerate and check per-step physical graphs on a validated task suite."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from robocasa_relations.data_collection.task_replay import (
    restore_episode_model,
    set_simulator_state,
)
from robocasa_relations.example_env import make_scene_env
from robocasa_relations.oracles.pick_place import MotionConfig
from robocasa_relations.scene_config import SceneConfig
from robocasa_relations.scene_graph_steps import (
    build_step_graph,
    compare_with_oracle,
    diagnose_commands,
    save_step_graph,
)
from robocasa_relations.task_config import load_task_config
from robocasa_relations.task_suite import load_task_suite

LOGGER = logging.getLogger(__name__)


def validate_dataset(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Regenerate an N+1 graph and compare sampled states with oracle truth."""
    task = load_task_config(dataset_dir.parent.name)
    scene = json.loads((dataset_dir / "extras/scene.json").read_text())
    with np.load(dataset_dir / "extras/episode_000000/states.npz") as archive:
        states = archive["states"]
    stage_trace = json.loads(
        (dataset_dir / "extras/episode_000000/scene_graph_gt.json").read_text()
    )
    boundaries = [
        snapshot["simulator_state_index"] for snapshot in stage_trace["snapshots"][1:]
    ]
    env = make_scene_env(SceneConfig.from_dict(scene), horizon=len(states) + 1)
    start = time.monotonic()
    try:
        restore_episode_model(env, dataset_dir, 0)
        set_simulator_state(env, states[-1])
        graph = build_step_graph(
            env, states, task, scene, boundaries, MotionConfig().relation_tolerance
        )
        sampled_indices = sorted(
            {
                0,
                len(states) // 4,
                len(states) // 2,
                3 * len(states) // 4,
                len(states) - 1,
                *boundaries,
            }
        )
        oracle_mismatches = compare_with_oracle(env, graph, states, sampled_indices)
    finally:
        env.close()
    if oracle_mismatches:
        raise ValueError(
            f"{oracle_mismatches} per-step labels disagree with the oracle"
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    save_step_graph(graph, output_dir)
    diagnostic = diagnose_commands(graph, task)
    result = {
        "source_dataset": str(dataset_dir),
        "state_count": len(states),
        "object_count": len(scene["objects"]),
        "valid_state_count": len(graph.masks),
        "sampled_replay_indices": sampled_indices,
        "oracle_mismatches": oracle_mismatches,
        "all_boundary_edges_true": all(row["true_at_completion"] for row in diagnostic),
        "true_directed_pair_states": int(np.count_nonzero(graph.masks)),
        "raw_bytes": graph.masks.nbytes,
        "compressed_bytes": (output_dir / "scene_graph_steps.npz").stat().st_size,
        "elapsed_seconds": time.monotonic() - start,
        "diagnostic": diagnostic,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> None:
    """Audit one successful skill shard for each frozen suite entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results: dict[str, Any] = {}
    for entry in load_task_suite("diverse_task_scene_suite").tasks:
        datasets = sorted(
            (args.source_root / "skill" / entry.task).glob("demo_*/extras")
        )
        if not datasets:
            raise FileNotFoundError(f"No validated skill shard for {entry.task}")
        LOGGER.info("Validating %s", entry.task)
        results[entry.task] = validate_dataset(
            datasets[0].parent, args.output_dir / entry.task
        )
        (args.output_dir / "report.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
    LOGGER.info("Validated %d suite entries", len(results))


if __name__ == "__main__":
    main()
