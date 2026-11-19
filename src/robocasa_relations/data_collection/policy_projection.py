"""Causal, allowlisted observation view for timed-language pilot tasks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from robocasa_relations.data_collection.task_dataset import (
    DeliveredInstruction,
    depth_meters_to_uint16,
    flatten_robot_state,
)

POLICY_INPUT_KEYS = frozenset({"rgb", "depth", "proprio", "utterances"})


def project_live_policy_observation(
    observation: Mapping[str, np.ndarray],
    camera_names: Sequence[str],
    robot_state_layout: Sequence[str],
    instruction_events: Sequence[DeliveredInstruction],
    state_index: int,
    *,
    include_depth: bool = False,
) -> dict[str, Any]:
    """Project a live scene observation to the stored-shard policy contract.

    The live scene also contains privileged object poses. Only named camera
    arrays and declared robot fields are read from it.
    """
    rgb = {
        name: np.asarray(observation[f"{name}_image"], dtype=np.uint8).copy()
        for name in camera_names
    }
    depth = (
        {
            name: depth_meters_to_uint16(observation[f"{name}_depth"])
            for name in camera_names
        }
        if include_depth
        else None
    )
    return {
        "rgb": rgb,
        "depth": depth,
        "proprio": flatten_robot_state(observation, robot_state_layout),
        "utterances": tuple(
            event.text
            for event in instruction_events
            if event.delivery_state_index <= state_index
        ),
    }


def project_policy_observation(
    frame: Mapping[str, Any],
    rgb_images: Mapping[str, np.ndarray],
    instruction_events: Sequence[DeliveredInstruction],
    state_index: int,
    *,
    include_depth: bool = False,
) -> dict[str, Any]:
    """Expose only allowed sensors and utterances delivered by this state.

    The frame may contain privileged task, graph, object, reward, and command
    fields; none are read or copied into the returned policy observation.
    """
    depth = (
        {
            camera: np.asarray(frame[f"observation.depth.{camera}"])
            for camera in rgb_images
        }
        if include_depth
        else None
    )
    return {
        "rgb": {camera: np.asarray(image) for camera, image in rgb_images.items()},
        "depth": depth,
        "proprio": np.asarray(frame["observation.state"]),
        "utterances": tuple(
            event.text
            for event in instruction_events
            if event.delivery_state_index <= state_index
        ),
    }
