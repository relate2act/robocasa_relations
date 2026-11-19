"""Dense physical relation labels aligned with every saved simulator state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robocasa.utils.object_utils import check_obj_in_receptacle

from robocasa_relations.oracles.pick_place import get_object_bounds, verify_relation
from robocasa_relations.relations import DIRECTIONAL_RELATIONS, relation_holds
from robocasa_relations.scene_identity import scene_identifier
from robocasa_relations.task_config import NavigateCommand, TaskConfig, TaskRelation

STEP_GRAPH_VERSION = 2
RELATIONS = tuple(TaskRelation)
RELATION_BITS = {relation: 1 << index for index, relation in enumerate(RELATIONS)}


@dataclass(frozen=True)
class StepGraph:
    """N+1 physical relation masks and their semantic metadata."""

    masks: np.ndarray
    metadata: dict[str, Any]

    def has_edge(
        self,
        state_index: int,
        source_index: int,
        relation: TaskRelation,
        target_index: int,
    ) -> bool:
        """Return the truth of one directed relation at one saved state."""
        return bool(
            self.masks[state_index, source_index, target_index]
            & RELATION_BITS[relation]
        )


def _directional_masks(
    bounds: np.ndarray, tolerance: float, robot_yaw: float
) -> np.ndarray:
    """Apply the shared robot-frame relation test to every directed object pair."""
    count = len(bounds)
    masks = np.zeros((count, count), dtype=np.uint8)
    for source in range(count):
        for target in range(count):
            if source == target:
                continue
            for relation in DIRECTIONAL_RELATIONS:
                if relation_holds(
                    relation, bounds[source], bounds[target], robot_yaw, tolerance
                ):
                    masks[source, target] |= RELATION_BITS[relation]
    return masks


def build_step_graph(
    env: Any,
    states: np.ndarray,
    task_config: TaskConfig,
    scene_snapshot: dict[str, Any],
    completion_state_indices: list[int],
    relation_tolerance: float,
) -> StepGraph:
    """Replay N+1 saved states and label every declared object pair."""
    state_array = np.asarray(states)
    if state_array.ndim != 2 or len(state_array) < 2:
        raise ValueError("Step graph requires an N+1 simulator-state array")
    names = [obj.name for obj in task_config.scene_config.objects]
    if names != [obj["name"] for obj in scene_snapshot["objects"]]:
        raise ValueError("Scene object order differs from the saved scene snapshot")
    if len(completion_state_indices) != len(task_config.commands):
        raise ValueError("Step graph needs one completion boundary per command")
    if not all(0 < index < len(state_array) for index in completion_state_indices):
        raise ValueError("Step graph completion boundary is outside the state trace")
    if completion_state_indices != sorted(set(completion_state_indices)):
        raise ValueError("Step graph completion boundaries must increase")

    masks = np.zeros((len(state_array), len(names), len(names)), dtype=np.uint8)
    final_state = env.sim.get_state().flatten().copy()
    raw_env = getattr(env, "env", env)
    try:
        for state_index, state in enumerate(state_array):
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            bounds = np.stack([get_object_bounds(env, name) for name in names])
            masks[state_index] = _directional_masks(
                bounds, relation_tolerance, env.robot_yaw_at_start
            )
            for source_index, source in enumerate(names):
                for target_index, target in enumerate(names):
                    if source_index == target_index:
                        continue
                    try:
                        contained = check_obj_in_receptacle(raw_env, source, target)
                    except Exception as error:
                        raise RuntimeError(
                            f"Relation failed at state {state_index}: "
                            f"{source} in {target}"
                        ) from error
                    if contained:
                        masks[state_index, source_index, target_index] |= (
                            RELATION_BITS[TaskRelation.IN]
                            | RELATION_BITS[TaskRelation.ON]
                        )
    finally:
        env.sim.set_state_from_flattened(final_state)
        env.sim.forward()

    graph = StepGraph(
        masks=masks,
        metadata={
            "version": STEP_GRAPH_VERSION,
            "relation_frame": "robot_base_at_episode_start",
            "scene_id": scene_identifier(scene_snapshot),
            "object_names": names,
            "instance_ids": [
                {"scene_id": scene_identifier(scene_snapshot), "object_name": name}
                for name in names
            ],
            "relation_bits": {
                relation.value: RELATION_BITS[relation] for relation in RELATIONS
            },
            "relation_tolerance_m": relation_tolerance,
            "semantics": (
                "oracle verify_relation; in and on share check_obj_in_receptacle"
            ),
            "world_frame": "MuJoCo world, meters, right-handed",
            "alignment": "state[0] initial; state[t+1] successor of action row t",
            "state_count": len(state_array),
            "completion_state_indices": completion_state_indices,
            "all_labels_valid": True,
        },
    )
    validate_completion_edges(graph, task_config)
    return graph


def validate_completion_edges(graph: StepGraph, task_config: TaskConfig) -> None:
    """Require every command relation at its recorded completion state."""
    names = graph.metadata["object_names"]
    for command, state_index in zip(
        task_config.commands, graph.metadata["completion_state_indices"]
    ):
        if isinstance(command, NavigateCommand):
            continue
        if not graph.has_edge(
            state_index,
            names.index(command.object),
            command.relation,
            names.index(command.target),
        ):
            raise ValueError(
                f"Command relation {command} is false at completion state {state_index}"
            )


def compare_with_oracle(
    env: Any, graph: StepGraph, states: np.ndarray, indices: list[int]
) -> int:
    """Count bit disagreements with direct oracle predicates at sampled states."""
    names = graph.metadata["object_names"]
    tolerance = graph.metadata["relation_tolerance_m"]
    final_state = env.sim.get_state().flatten().copy()
    mismatches = 0
    try:
        for state_index in indices:
            env.sim.set_state_from_flattened(states[state_index])
            env.sim.forward()
            for source_index, source in enumerate(names):
                for target_index, target in enumerate(names):
                    if source_index == target_index:
                        continue
                    for relation in RELATIONS:
                        expected = verify_relation(
                            env, source, relation.value, target, tolerance
                        )
                        if expected != graph.has_edge(
                            state_index, source_index, relation, target_index
                        ):
                            mismatches += 1
    finally:
        env.sim.set_state_from_flattened(final_state)
        env.sim.forward()
    return mismatches


def diagnose_commands(
    graph: StepGraph, task_config: TaskConfig
) -> list[dict[str, Any]]:
    """Locate first requested-edge truth and any post-boundary regression."""
    names = graph.metadata["object_names"]
    results: list[dict[str, Any]] = []
    for command_index, (command, boundary) in enumerate(
        zip(task_config.commands, graph.metadata["completion_state_indices"])
    ):
        activation = (
            0
            if command_index == 0
            else graph.metadata["completion_state_indices"][command_index - 1]
        )
        if isinstance(command, NavigateCommand):
            results.append(
                {
                    "command_index": command_index,
                    "command": str(command),
                    "activation_state_index": activation,
                    "completion_state_index": boundary,
                    "navigation_only": True,
                }
            )
            continue
        source = names.index(command.object)
        target = names.index(command.target)
        truth = (graph.masks[:, source, target] & RELATION_BITS[command.relation]) != 0
        first_true = np.flatnonzero(truth[activation : boundary + 1])
        regression = np.flatnonzero(~truth[boundary + 1 :])
        results.append(
            {
                "command_index": command_index,
                "command": str(command),
                "activation_state_index": activation,
                "already_true_at_activation": bool(truth[activation]),
                "completion_state_index": boundary,
                "first_true_state_index": int(activation + first_true[0])
                if len(first_true)
                else None,
                "true_at_completion": bool(truth[boundary]),
                "first_regression_state_index": (
                    int(boundary + 1 + regression[0]) if len(regression) else None
                ),
            }
        )
    return results


def save_step_graph(graph: StepGraph, episode_dir: Path) -> None:
    """Save a compact graph mask and its versioned interpretation."""
    np.savez_compressed(episode_dir / "scene_graph_steps.npz", masks=graph.masks)
    with (episode_dir / "scene_graph_steps.json").open("w", encoding="utf-8") as stream:
        json.dump(graph.metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")


def load_step_graph(episode_dir: str | Path) -> StepGraph:
    """Read a saved per-step graph and its semantic mapping."""
    directory = Path(episode_dir)
    with (directory / "scene_graph_steps.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    with np.load(directory / "scene_graph_steps.npz") as archive:
        masks = np.asarray(archive["masks"])
    if masks.shape != (
        metadata["state_count"],
        len(metadata["object_names"]),
        len(metadata["object_names"]),
    ):
        raise ValueError("Per-step graph shape does not match metadata")
    return StepGraph(masks, metadata)
