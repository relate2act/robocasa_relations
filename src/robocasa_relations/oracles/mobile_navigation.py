"""Fixture-targeted mobile-base oracle and independent navigation score."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import robocasa.utils.env_utils as EnvUtils
from scipy.spatial.transform import Rotation

from robocasa_relations.example_env import SceneGymEnv
from robocasa_relations.oracles.pick_place import (
    FrameRecorder,
    OracleTransition,
    TransitionCallback,
    get_simulator_state,
)
from robocasa_relations.task_config import NavigateCommand

NAVIGATION_POSITION_TOLERANCE_M = 0.20
NAVIGATION_YAW_COSINE_TOLERANCE = 0.98
NAVIGATION_CONTROL_POSITION_TOLERANCE_M = 0.16
NAVIGATION_MAX_STEPS = 300
NAVIGATION_STOP_STEPS = 10


@dataclass(frozen=True)
class NavigationScore:
    """Measured mobile-base pose relative to the target fixture station."""

    fixture: str
    target_xy: tuple[float, float]
    target_yaw_rad: float
    base_xy: tuple[float, float]
    base_yaw_rad: float
    position_error_m: float
    yaw_error_rad: float
    success: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready score."""
        return asdict(self)


@dataclass(frozen=True)
class NavigationOutcome:
    """Navigation score and executed action count at a command boundary."""

    score: NavigationScore
    executed_steps: int
    base_xy_translation_m: float


class NavigationExecutionError(RuntimeError):
    """Raised when the base stops outside the fixture's success region."""

    def __init__(self, outcome: NavigationOutcome) -> None:
        """Preserve the measured failure for attempt logs."""
        super().__init__(
            f"Navigation to {outcome.score.fixture} failed: "
            f"XY error {outcome.score.position_error_m:.3f} m, "
            f"yaw error {outcome.score.yaw_error_rad:.3f} rad"
        )
        self.outcome = outcome

    def to_dict(self) -> dict[str, Any]:
        """Return measured failure context."""
        return {
            "navigation": self.outcome.score.to_dict(),
            "executed_steps": self.outcome.executed_steps,
            "base_xy_translation_m": self.outcome.base_xy_translation_m,
        }


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _base_pose(env: SceneGymEnv) -> tuple[np.ndarray, float]:
    base_id = env.sim.model.body_name2id("mobilebase0_base")
    position = np.asarray(env.sim.data.body_xpos[base_id], dtype=float)
    quaternion_wxyz = np.asarray(env.sim.data.body_xquat[base_id], dtype=float)
    yaw = Rotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]]).as_euler("xyz")[2]
    return position[:2].copy(), float(yaw)


def _target_pose(env: SceneGymEnv, fixture: str) -> tuple[np.ndarray, float]:
    if fixture not in env.env.fixtures:
        raise ValueError(f"Unknown navigation fixture: {fixture}")
    target_position, target_euler = EnvUtils.compute_robot_base_placement_pose(
        env.env, env.env.fixtures[fixture]
    )
    return np.asarray(target_position[:2], dtype=float), float(target_euler[2])


def _score_base_pose(
    env: SceneGymEnv, fixture: str, target_xy: np.ndarray, target_yaw: float
) -> NavigationScore:
    base_xy, base_yaw = _base_pose(env)
    position_error = float(np.linalg.norm(target_xy - base_xy))
    yaw_error = _wrap_angle(target_yaw - base_yaw)
    success = bool(
        position_error <= NAVIGATION_POSITION_TOLERANCE_M
        and np.cos(yaw_error) >= NAVIGATION_YAW_COSINE_TOLERANCE
    )
    return NavigationScore(
        fixture=fixture,
        target_xy=(float(target_xy[0]), float(target_xy[1])),
        target_yaw_rad=target_yaw,
        base_xy=(float(base_xy[0]), float(base_xy[1])),
        base_yaw_rad=base_yaw,
        position_error_m=position_error,
        yaw_error_rad=yaw_error,
        success=success,
    )


def score_navigation(env: SceneGymEnv, fixture: str) -> NavigationScore:
    """Score the live base pose against a fixture's robot placement pose."""
    target_xy, target_yaw = _target_pose(env, fixture)
    return _score_base_pose(env, fixture, target_xy, target_yaw)


class NavigationSkill:
    """Drive the PandaOmron base to a fixture using live pose feedback."""

    def __init__(
        self,
        env: SceneGymEnv,
        *,
        transition_callback: TransitionCallback | None = None,
        recorder: FrameRecorder | None = None,
    ) -> None:
        """Bind the live environment and optional transition consumers."""
        self.env = env
        self.transition_callback = transition_callback
        self.recorder = recorder
        self._current_state: np.ndarray | None = None

    def navigate(
        self,
        observation: dict[str, np.ndarray],
        command: NavigateCommand,
        command_index: int,
    ) -> tuple[dict[str, np.ndarray], NavigationOutcome]:
        """Execute a bounded feedback route and stop the base at the station."""
        initial_xy, _ = _base_pose(self.env)
        target_xy, target_yaw = _target_pose(self.env, command.fixture)
        if self.transition_callback is not None:
            self._current_state = get_simulator_state(self.env)
        robot = self.env.robots[0]
        executed_steps = 0
        command_text = str(command)
        for _ in range(NAVIGATION_MAX_STEPS):
            score = _score_base_pose(self.env, command.fixture, target_xy, target_yaw)
            if (
                score.position_error_m <= NAVIGATION_CONTROL_POSITION_TOLERANCE_M
                and np.cos(score.yaw_error_rad) >= NAVIGATION_YAW_COSINE_TOLERANCE
            ):
                break
            world_error = np.asarray(score.target_xy) - np.asarray(score.base_xy)
            local_error = (
                Rotation.from_euler("z", score.base_yaw_rad).as_matrix()[:2, :2].T
                @ world_error
            )
            base_action = np.asarray(
                [
                    *np.clip(1.5 * local_error, -0.4, 0.4),
                    np.clip(1.0 * score.yaw_error_rad, -0.3, 0.3),
                ]
            )
            action = robot.create_action_vector(
                {
                    "right": np.zeros(7),
                    "right_gripper": np.asarray([-1.0]),
                    "base": base_action,
                    "torso": np.zeros(1),
                    "base_mode": 1.0,
                }
            )
            observation = self._step(
                observation,
                action,
                command_index,
                command_text,
                f"navigate step {executed_steps + 1}",
            )
            executed_steps += 1

        for _ in range(NAVIGATION_STOP_STEPS):
            action = robot.create_action_vector(
                {
                    "right": np.zeros(7),
                    "right_gripper": np.asarray([-1.0]),
                    "base": np.zeros(3),
                    "torso": np.zeros(1),
                    "base_mode": 1.0,
                }
            )
            observation = self._step(
                observation,
                action,
                command_index,
                command_text,
                f"stop_base step {executed_steps + 1}",
            )
            executed_steps += 1

        score = _score_base_pose(self.env, command.fixture, target_xy, target_yaw)
        final_xy = np.asarray(score.base_xy)
        outcome = NavigationOutcome(
            score=score,
            executed_steps=executed_steps,
            base_xy_translation_m=float(np.linalg.norm(final_xy - initial_xy)),
        )
        if not score.success:
            raise NavigationExecutionError(outcome)
        return observation, outcome

    def _step(
        self,
        observation: dict[str, np.ndarray],
        action: np.ndarray,
        command_index: int,
        command_text: str,
        stage: str,
    ) -> dict[str, np.ndarray]:
        try:
            next_observation, reward, terminated, truncated, info = self.env.step(
                action
            )
        except ValueError as error:
            raise RuntimeError(f"{stage}: {error}") from error
        if self.transition_callback is not None:
            assert self._current_state is not None
            next_state = get_simulator_state(self.env)
            self.transition_callback(
                OracleTransition(
                    observation=observation,
                    action=action.copy(),
                    simulator_state=self._current_state,
                    next_observation=next_observation,
                    next_simulator_state=next_state,
                    reward=float(reward),
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    stage=stage,
                    command_index=command_index,
                    command_text=command_text,
                )
            )
            self._current_state = next_state
        if self.recorder is not None:
            self.recorder.append(next_observation, stage)
        if terminated or truncated:
            raise RuntimeError(f"Episode ended during {stage}")
        return next_observation
