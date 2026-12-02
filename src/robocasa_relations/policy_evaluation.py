"""Causal policy evaluation contracts and the ordered grasp-release-relation checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from robocasa_relations.data_collection.task_dataset import DeliveredInstruction
from robocasa_relations.task_config import MoveCommand, TaskConfig

GENERIC_SCORE_VERSION = 3
GRIPPER_CHANNEL = 7  # native action channel of the gripper; negative opens


class CheckpointPolicy(Protocol):
    """A fixed checkpoint policy that receives only allowlisted observations."""

    input_spec: dict[str, Any]

    @classmethod
    def load_checkpoint(cls, path: Path) -> CheckpointPolicy:
        """Load fixed weights and switch the implementation to inference mode."""

    def reset_episode(self) -> None:
        """Clear recurrent state before an episode."""

    def act(self, observation: dict[str, Any]) -> np.ndarray:
        """Return one native controller action."""


@dataclass
class CommandChecker:
    """Score the commands in order: grasp, release after an opening command, relation.

    The caller observes every control tick after the action is applied and passes,
    for the active command, whether its source is held, the commanded gripper
    channel and whether its relation holds. A command completes when its source has
    been grasped, the gripper was commanded open and the source let go, and the
    relation then holds; the next command becomes active only then, so a relation
    reached while the object is still carried does not count.
    """

    commands: tuple[MoveCommand, ...]
    active_index: int = 0
    grasped: bool = False
    opening_requested: bool = False
    released: bool = False
    grasp_ticks: list[int | None] = field(default_factory=list)
    release_ticks: list[int | None] = field(default_factory=list)
    completion_ticks: list[int | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Initialize one slot per command."""
        if not self.commands:
            raise ValueError("Command checker requires at least one move command")
        self.grasp_ticks = [None] * len(self.commands)
        self.release_ticks = [None] * len(self.commands)
        self.completion_ticks = [None] * len(self.commands)

    @property
    def is_complete(self) -> bool:
        """Return whether every command has been completed in order."""
        return self.active_index == len(self.commands)

    def observe(
        self, held: bool, gripper_command: float, relation_holds: bool, tick: int
    ) -> None:
        """Observe the state after control tick ``tick`` (1 for the first action)."""
        if self.is_complete:
            return
        if not self.grasped and held:
            self.grasped = True
            self.grasp_ticks[self.active_index] = tick
        if self.grasped and gripper_command < 0:
            self.opening_requested = True
        if self.grasped and self.opening_requested and not self.released and not held:
            self.released = True
            self.release_ticks[self.active_index] = tick
        if self.released and relation_holds:
            self.completion_ticks[self.active_index] = tick
            self.active_index += 1
            self.grasped = self.opening_requested = self.released = False

    def result(self, final_relations: tuple[bool, ...]) -> dict[str, Any]:
        """Return the episode score; success means every command completed in order."""
        return {
            "score_version": GENERIC_SCORE_VERSION,
            "grasp_ticks": self.grasp_ticks,
            "release_ticks": self.release_ticks,
            "completion_ticks": self.completion_ticks,
            "episode_success": self.is_complete,
            "subtask_fraction": self.active_index / len(self.commands),
            "final_relations": list(final_relations),
        }


def validate_instruction_schedule(
    task: TaskConfig, schedule: list[dict[str, int]] | None, max_steps: int
) -> tuple[DeliveredInstruction, ...]:
    """Bind declared utterances to frozen pre-action state indices."""
    if not task.instructions:
        if schedule:
            raise ValueError("Task has no authored instructions")
        return ()
    if schedule is None:
        if len(task.instructions) > 1:
            raise ValueError("Later instructions require a frozen schedule")
        schedule = [{"before_command": 0, "delivery_state_index": 0}]
    if len(schedule) != len(task.instructions):
        raise ValueError("Schedule length does not match authored instructions")
    events: list[DeliveredInstruction] = []
    for instruction, item in zip(task.instructions, schedule):
        state_index = item.get("delivery_state_index")
        if (
            item.get("before_command") != instruction.before_command
            or isinstance(state_index, bool)
            or not isinstance(state_index, int)
            or not 0 <= state_index < max_steps
            or (events and state_index <= events[-1].delivery_state_index)
            or (not events and state_index != 0)
        ):
            raise ValueError("Schedule does not match authored instruction order")
        events.append(
            DeliveredInstruction(
                before_command=instruction.before_command,
                text=instruction.text,
                delivery_state_index=state_index,
            )
        )
    return tuple(events)


def validate_action(
    action: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """Reject malformed or out-of-range native controller actions."""
    values = np.asarray(action, dtype=np.float32)
    if values.shape != low.shape or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected a finite native action with shape {low.shape}")
    if np.any(values < low) or np.any(values > high):
        raise ValueError("Policy action is outside native controller bounds")
    return values
