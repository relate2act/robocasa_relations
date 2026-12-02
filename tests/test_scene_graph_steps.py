"""Tests for dense, state-aligned physical scene graph labels."""

from __future__ import annotations

import numpy as np
import pytest

from robocasa_relations.scene_graph_steps import (
    RELATION_BITS,
    STEP_GRAPH_VERSION,
    StepGraph,
    _directional_masks,
    diagnose_commands,
    load_step_graph,
    save_step_graph,
    validate_completion_edges,
)
from robocasa_relations.task_config import MoveCommand, NavigateCommand, TaskRelation


def _graph() -> StepGraph:
    names = ["can", "basket", "bagel"]
    masks = np.zeros((5, 3, 3), dtype=np.uint8)
    masks[2:, 0, 1] |= RELATION_BITS[TaskRelation.IN]
    masks[3, 2, 1] |= RELATION_BITS[TaskRelation.LEFT_OF]
    return StepGraph(
        masks,
        {
            "version": STEP_GRAPH_VERSION,
            "scene_id": "example",
            "object_names": names,
            "state_count": 5,
            "completion_state_indices": [2, 3],
        },
    )


def _task():
    return type(
        "Task",
        (),
        {
            "commands": (
                MoveCommand("can", TaskRelation.IN, "basket"),
                MoveCommand("bagel", TaskRelation.LEFT_OF, "basket"),
            )
        },
    )()


def test_directional_masks_use_oracle_separation_and_overlap() -> None:
    bounds = np.asarray(
        [
            [[0, 0, 0], [1, 1, 1]],
            [[1.02, 0, 0], [2.02, 1, 1]],
            [[3, 3, 0], [4, 4, 1]],
        ]
    )
    masks = _directional_masks(bounds, tolerance=0.025, robot_yaw=np.pi)
    assert masks[0, 1] & RELATION_BITS[TaskRelation.BEHIND]
    assert masks[1, 0] & RELATION_BITS[TaskRelation.IN_FRONT_OF]
    assert not masks[0, 2] & RELATION_BITS[TaskRelation.BEHIND]
    assert np.all(np.diag(masks) == 0)


def test_completion_edges_and_activation_diagnostic() -> None:
    graph = _graph()
    validate_completion_edges(graph, _task())
    rows = diagnose_commands(graph, _task())
    assert rows[0]["activation_state_index"] == 0
    assert rows[0]["first_true_state_index"] == 2
    assert not rows[0]["already_true_at_activation"]
    assert rows[1]["activation_state_index"] == 2
    assert rows[1]["first_true_state_index"] == 3
    assert rows[1]["first_regression_state_index"] == 4


def test_navigation_boundary_does_not_require_an_object_edge() -> None:
    graph = _graph()
    graph.masks[2, 0, 1] = 0
    task = type(
        "Task",
        (),
        {
            "commands": (
                NavigateCommand("station_fixture"),
                MoveCommand("bagel", TaskRelation.LEFT_OF, "basket"),
            )
        },
    )()
    validate_completion_edges(graph, task)
    rows = diagnose_commands(graph, task)
    assert rows[0]["navigation_only"]
    assert rows[0]["completion_state_index"] == 2
    assert rows[1]["true_at_completion"]


def test_false_completion_edge_fails() -> None:
    graph = _graph()
    graph.masks[3, 2, 1] = 0
    with pytest.raises(ValueError, match="false at completion"):
        validate_completion_edges(graph, _task())


def test_diagnostic_flags_relation_true_at_command_activation() -> None:
    graph = _graph()
    graph.masks[2, 2, 1] |= RELATION_BITS[TaskRelation.LEFT_OF]
    rows = diagnose_commands(graph, _task())
    assert rows[1]["already_true_at_activation"]
    assert rows[1]["first_true_state_index"] == 2
    assert rows[1]["completion_state_index"] == 3


def test_graph_sidecar_round_trip(tmp_path) -> None:
    graph = _graph()
    save_step_graph(graph, tmp_path)
    loaded = load_step_graph(tmp_path)
    np.testing.assert_array_equal(loaded.masks, graph.masks)
    assert loaded.metadata == graph.metadata
    assert loaded.has_edge(2, 0, TaskRelation.IN, 1)
