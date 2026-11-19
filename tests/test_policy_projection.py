"""Tests for causal, allowlisted task observations."""

import numpy as np

from robocasa_relations.data_collection.policy_projection import (
    POLICY_INPUT_KEYS,
    project_policy_observation,
)
from robocasa_relations.data_collection.task_dataset import DeliveredInstruction


def test_policy_projection_excludes_grounded_and_pair_fields() -> None:
    frame = {
        "observation.state": [1.0, 2.0],
        "observation.depth.robot_left": [[3, 4]],
        "observation.object_state": [9.0],
        "annotation.active_command": "move(can, on, source_left)",
        "annotation.command_index": 1,
        "next.reward": 1.0,
        "task": "leaking_task_label",
        "scene_name": "leaking_scene_name",
        "pair_id": "leaking_pair_id",
        "history_id": "leaking_history_id",
        "seed": 2003100,
        "center_placement_offset_xy_m": [0.01, -0.02],
        "memory_scores": {"grounded_referent": True},
        "memory_online_relation_trace": [
            {"state_index": 0, "relations": {"source_left": True}}
        ],
        "source": "source_left",
        "target": "source_left",
        "scene_graph_steps": "leaking_graph",
        "park_after_center_placement": True,
        "robot_parks": [{"target_joint_rad": [0.0] * 7}],
        "reset_joint_rad": [0.0] * 7,
    }
    events = (
        DeliveredInstruction(0, "Put the can in the bowl.", 0),
        DeliveredInstruction(1, "Return it to its source.", 5),
    )
    rgb = {"robot_left": np.zeros((2, 2, 3), dtype=np.uint8)}

    before = project_policy_observation(frame, rgb, events, 4)
    after = project_policy_observation(frame, rgb, events, 5, include_depth=True)

    assert set(before) == POLICY_INPUT_KEYS
    assert set(after) == POLICY_INPUT_KEYS
    assert before["depth"] is None
    assert before["utterances"] == ("Put the can in the bowl.",)
    assert after["utterances"] == (
        "Put the can in the bowl.",
        "Return it to its source.",
    )
    assert after["depth"]["robot_left"].tolist() == [[3, 4]]
    assert before["proprio"].tolist() == [1.0, 2.0]
