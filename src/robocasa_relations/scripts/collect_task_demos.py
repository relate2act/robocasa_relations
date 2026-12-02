"""Collect successful task-oracle demonstrations as a LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import faulthandler
import fcntl
import gc
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from robocasa_relations.data_collection.task_dataset import (
    DeliveredInstruction,
    DiskEpisodeRecorder,
    TaskDatasetWriter,
    require_supported_lerobot,
)
from robocasa_relations.environment_guard import locate_checkout, read_head
from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles import (
    MotionConfig,
    NavigationSkill,
    OracleTransition,
    PickPlaceExecutionError,
    PickPlaceSkill,
    PlannedMotionExecutor,
    TaskOracle,
    verify_relation,
)
from robocasa_relations.scene_config import resolve_scene_config
from robocasa_relations.scene_graph import (
    SceneGraphTrace,
    build_ground_truth_scene_graph,
    update_symbolic_scene_graph,
)
from robocasa_relations.scene_graph_steps import build_step_graph
from robocasa_relations.task_config import (
    MoveCommand,
    NavigateCommand,
    load_task_config,
    resolve_task_config,
)

LOGGER = logging.getLogger(__name__)


class LiveCameraViewer:
    """Display one configured RGB camera while the oracle is running."""

    def __init__(self, camera_name: str) -> None:
        """Create a named OpenCV window for one scene camera."""
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            raise RuntimeError(
                "--view requires a graphical display (DISPLAY or WAYLAND_DISPLAY)"
            )
        self.camera_name = camera_name
        self.window_name = f"RoboCasa oracle: {camera_name}"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def append(
        self,
        observation: dict[str, np.ndarray],
        stage: str,
        overlays: object = None,
    ) -> None:
        """Show the newest RGB observation and current oracle stage."""
        del overlays
        image = np.asarray(observation[f"{self.camera_name}_image"]).copy()
        cv2.rectangle(image, (0, 0), (image.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(
            image,
            stage,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(self.window_name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt("Live viewing stopped by user")

    def close(self) -> None:
        """Close the live camera window."""
        cv2.destroyWindow(self.window_name)


def collect_task_demos(
    task_reference: str | Path,
    output_dir: str | Path,
    num_demos: int,
    base_seed: int | None,
    *,
    max_attempts: int | None = None,
    detection_cameras: tuple[str, ...] | None = None,
    view: bool = False,
    view_camera: str | None = None,
    motion_executor: str = "planned",
    oracle_mode: str = "skill",
    store_depth: bool = True,
    video_cameras: tuple[str, ...] | None = None,
    review_video_fps: int | None = None,
    writer_lock_file: str | Path | None = None,
    attempt_log: str | Path | None = None,
    instruction_boundary_state_index: int | None = None,
) -> int:
    """Collect a fixed number of successful demonstrations for one task."""
    require_supported_lerobot()
    if view and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise RuntimeError(
            "--view requires a graphical display (DISPLAY or WAYLAND_DISPLAY)"
        )
    if num_demos <= 0:
        raise ValueError("num_demos must be positive")
    if motion_executor not in {"scripted", "planned"}:
        raise ValueError("motion_executor must be 'scripted' or 'planned'")
    if oracle_mode not in {"legacy", "skill"}:
        raise ValueError("oracle_mode must be 'legacy' or 'skill'")
    if oracle_mode == "skill" and motion_executor != "planned":
        raise ValueError("skill mode requires the planned motion executor")
    if review_video_fps is not None and review_video_fps <= 0:
        raise ValueError("review_video_fps must be positive")
    if instruction_boundary_state_index is not None and (
        isinstance(instruction_boundary_state_index, bool)
        or instruction_boundary_state_index <= 0
    ):
        raise ValueError("Instruction boundary state index must be positive")
    attempt_limit = max_attempts if max_attempts is not None else 3 * num_demos
    if attempt_limit < num_demos:
        raise ValueError("max_attempts must be at least num_demos")
    output_path = Path(output_dir)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    task_path = resolve_task_config(task_reference)
    task_config = load_task_config(task_path)
    if base_seed is None:
        base_seed = task_config.seed
    if base_seed is None:
        raise ValueError("Collection requires --seed or a task YAML seed")
    mobile_task = isinstance(task_config.commands[0], NavigateCommand)
    if mobile_task and (oracle_mode != "skill" or motion_executor != "planned"):
        raise ValueError("Mobile tasks require planned skill mode")
    if mobile_task and instruction_boundary_state_index is not None:
        raise ValueError("Fixed instruction boundary is not used for mobile tasks")
    if instruction_boundary_state_index is not None and (
        oracle_mode != "skill"
        or motion_executor != "planned"
        or not any(
            instruction.before_command == 1 for instruction in task_config.instructions
        )
    ):
        raise ValueError(
            "A fixed instruction boundary requires planned skill mode and "
            "an instruction before command 1"
        )
    if view and view_camera is not None:
        camera_group = task_config.scene_config.cameras
        camera_names = camera_group.names if camera_group is not None else ()
        if view_camera not in camera_names:
            raise ValueError(
                f"Unknown view camera '{view_camera}'. Expected one of: "
                + ", ".join(camera_names)
            )
    task_snapshot = _load_mapping(task_path)
    scene_snapshot = _load_scene_snapshot(task_path, task_snapshot["scene_name"])
    if motion_executor == "planned":
        scene_snapshot = dict(scene_snapshot)
        scene_snapshot["robot"] = dict(scene_snapshot["robot"])
        scene_snapshot["robot"]["controller"] = PANDAOMRON_JOINT_POSITION_CONTROLLER
    motion_config = MotionConfig()
    horizon = len(task_config.commands) * (
        6 * motion_config.max_waypoint_steps + 2 * motion_config.gripper_max_steps
    ) + (410 if mobile_task else 100)

    writer: TaskDatasetWriter | None = None
    pending_failures: list[tuple[int, BaseException]] = []
    successful_demos = 0
    try:
        for attempt_index in range(attempt_limit):
            if successful_demos >= num_demos:
                break
            seed = base_seed + attempt_index
            attempt_start = time.monotonic()
            attempt_failure: BaseException | None = None
            attempt_succeeded = False
            active_command_index: int | None = None
            completed_commands = 0
            env: SceneGymEnv | None = None
            viewer: LiveCameraViewer | None = None
            controller: TaskOracle | PickPlaceSkill | None = None
            try:
                # Random object styles can be selected while the MuJoCo model is
                # constructed, so construction failures reject only this seed.
                attempt_scene = replace(
                    task_config.scene_config,
                    seed=seed,
                    controller=(
                        PANDAOMRON_JOINT_POSITION_CONTROLLER
                        if motion_executor == "planned"
                        else task_config.scene_config.controller
                    ),
                )
                build_started = time.monotonic()
                created_env = make_scene_env(attempt_scene, horizon=horizon)
                if not isinstance(created_env, SceneGymEnv):
                    raise TypeError("make_scene_env() did not return SceneGymEnv")
                env = created_env
                observation, _ = env.reset(seed=seed)
                scene_build_seconds = time.monotonic() - build_started
                initial_state = env.sim.get_state().flatten().copy()
                initial_observation = observation
                initial_object_positions = {
                    object_config.name: env.sim.data.body_xpos[
                        env.obj_body_id[object_config.name]
                    ]
                    .astype(float)
                    .tolist()
                    for object_config in task_config.scene_config.objects
                }
                initial_object_models = {
                    object_config.name: Path(
                        env.env.objects[object_config.name].mjcf_path
                    ).parent.name
                    for object_config in task_config.scene_config.objects
                    if getattr(env.env.objects[object_config.name], "mjcf_path", None)
                    is not None
                }
                LOGGER.info(
                    "Initial object positions in world coordinates for seed %d: %s",
                    seed,
                    initial_object_positions,
                )
                LOGGER.info(
                    "Initial object models for seed %d: %s",
                    seed,
                    initial_object_models,
                )
                initial_robot_base_position = observation.get("robot0_base_pos")
                initial_robot_base_quaternion = observation.get("robot0_base_quat")
                review_camera = (
                    _resolve_view_camera(env, view_camera)
                    if review_video_fps is not None
                    else None
                )
                with DiskEpisodeRecorder(
                    seed,
                    initial_state,
                    review_camera=review_camera,
                    review_video_fps=review_video_fps,
                ) as recorder:

                    def record_transition(transition: OracleTransition) -> None:
                        recorder.record_oracle_transition(transition)

                    cameras = detection_cameras or _default_detection_cameras(env)
                    if view:
                        camera_name = _resolve_view_camera(env, view_camera)
                        viewer = LiveCameraViewer(camera_name)
                        viewer.append(observation, f"seed {seed}: initial scene")
                    planned_motion = (
                        PlannedMotionExecutor(
                            env,
                            viewer,
                            motion_config,
                            transition_callback=record_transition,
                            seed=seed,
                        )
                        if motion_executor == "planned"
                        else None
                    )
                    if oracle_mode == "skill":
                        assert planned_motion is not None
                        controller = PickPlaceSkill(
                            env,
                            observation,
                            detection_cameras=cameras,
                            seed=seed,
                            motion_config=motion_config,
                            motion_executor=planned_motion,
                        )
                    else:
                        controller = TaskOracle(
                            env,
                            cameras,
                            motion_config=motion_config,
                            recorder=viewer,
                            transition_callback=(
                                None
                                if planned_motion is not None
                                else record_transition
                            ),
                            motion_executor=planned_motion,
                        )

                    initial_graph = build_ground_truth_scene_graph(
                        env,
                        task_config,
                        simulator_state_index=recorder.simulator_state_index,
                    )
                    ground_truth_trace = SceneGraphTrace(
                        "ground_truth", (initial_graph,)
                    )
                    symbolic_trace = SceneGraphTrace("symbolic", (initial_graph,))
                    instruction_events: list[DeliveredInstruction] = []
                    instructions_by_command = {
                        instruction.before_command: instruction
                        for instruction in task_config.instructions
                    }
                    navigation_skill = (
                        NavigationSkill(
                            env,
                            transition_callback=record_transition,
                            recorder=viewer,
                        )
                        if mobile_task
                        else None
                    )
                    mobile_scores: dict[str, Any] = {
                        "navigation": None,
                        "manipulation": [],
                    }

                    for command_index, command in enumerate(task_config.commands):
                        active_command_index = command_index
                        instruction = instructions_by_command.get(command_index)
                        if instruction is not None:
                            instruction_events.append(
                                DeliveredInstruction(
                                    before_command=command_index,
                                    text=instruction.text,
                                    delivery_state_index=recorder.simulator_state_index,
                                )
                            )
                        if isinstance(command, MoveCommand) and verify_relation(
                            env,
                            command.object,
                            command.relation.value,
                            command.target,
                            tolerance=motion_config.relation_tolerance,
                        ):
                            raise RuntimeError(
                                f"Command {command_index} is already satisfied before "
                                f"execution: {command}"
                            )
                        if isinstance(command, NavigateCommand):
                            assert navigation_skill is not None
                            observation, navigation_outcome = navigation_skill.navigate(
                                observation, command, command_index
                            )
                            if isinstance(controller, PickPlaceSkill):
                                controller.observation = observation
                            mobile_scores["navigation"] = {
                                "command_index": command_index,
                                "state_index": recorder.simulator_state_index,
                                "executed_steps": navigation_outcome.executed_steps,
                                "base_xy_translation_m": (
                                    navigation_outcome.base_xy_translation_m
                                ),
                                **navigation_outcome.score.to_dict(),
                            }
                        elif isinstance(controller, PickPlaceSkill):
                            controller.next_command_index = command_index
                            observation, outcome = controller.pick_and_place(
                                command.object, command.relation, command.target
                            )
                            if not outcome.success:
                                raise PickPlaceExecutionError(outcome)
                        else:
                            observation, _ = controller.execute_command(
                                observation, command, command_index
                            )
                        if (
                            command_index == 0
                            and instruction_boundary_state_index is not None
                        ):
                            if (
                                recorder.simulator_state_index
                                > instruction_boundary_state_index
                            ):
                                raise RuntimeError(
                                    "First command exceeded the fixed instruction "
                                    "boundary state index"
                                )
                            assert isinstance(controller, PickPlaceSkill)
                            observation = controller.motion.hold_open_gripper(
                                observation,
                                instruction_boundary_state_index
                                - recorder.simulator_state_index,
                                command_index=command_index,
                                command_text=str(command),
                            )
                            controller.observation = observation
                            if not verify_relation(
                                env,
                                command.object,
                                command.relation,
                                command.target,
                                tolerance=motion_config.relation_tolerance,
                            ):
                                raise RuntimeError(
                                    "First command postcondition changed during "
                                    "the pre-instruction hold"
                                )
                        completed_commands += 1
                        recorder.mark_command_completed(command_index)
                        state_index = recorder.simulator_state_index
                        if mobile_task and not isinstance(command, NavigateCommand):
                            relation_success = verify_relation(
                                env,
                                command.object,
                                command.relation.value,
                                command.target,
                                tolerance=motion_config.relation_tolerance,
                            )
                            if not relation_success:
                                raise RuntimeError(
                                    f"Manipulation relation false at command "
                                    f"boundary: {command}"
                                )
                            mobile_scores["manipulation"].append(
                                {
                                    "command_index": command_index,
                                    "state_index": state_index,
                                    "source": command.object,
                                    "relation": command.relation.value,
                                    "target": command.target,
                                    "success": relation_success,
                                }
                            )
                        ground_truth_trace = ground_truth_trace.append(
                            build_ground_truth_scene_graph(
                                env,
                                task_config,
                                stage_index=command_index + 1,
                                simulator_state_index=state_index,
                                completed_command_index=command_index,
                                completed_command=command,
                            )
                        )
                        symbolic_trace = symbolic_trace.append(
                            update_symbolic_scene_graph(
                                symbolic_trace.snapshots[-1],
                                command,
                                command_index=command_index,
                                simulator_state_index=state_index,
                            )
                        )

                    episode = recorder.finish(
                        model_xml=env.model.get_xml(),
                        camera_calibration=env.get_camera_calibration(),
                        scene_graph_ground_truth=ground_truth_trace.to_dict(),
                        scene_graph_symbolic=symbolic_trace.to_dict(),
                        instruction_events=tuple(instruction_events),
                        metadata={
                            "attempt_index": attempt_index,
                            "initial_object_positions_world": initial_object_positions,
                            "initial_robot_base_position_world": (
                                initial_robot_base_position.astype(float).tolist()
                                if initial_robot_base_position is not None
                                else None
                            ),
                            "initial_robot_base_quaternion_xyzw": (
                                initial_robot_base_quaternion.astype(float).tolist()
                                if initial_robot_base_quaternion is not None
                                else None
                            ),
                            "motion_executor": motion_executor,
                            "oracle_mode": oracle_mode,
                            "code_commit": read_head(
                                locate_checkout("robocasa_relations")
                            ),
                            "scene_build_seconds": scene_build_seconds,
                            "depth_retries": env.depth_retries,
                            "placement_resamples": dict(
                                getattr(env.env, "placement_rejections", {})
                            ),
                            "motion_metrics": controller.motion.metrics.to_dict(
                                env.config.control_freq
                            ),
                            **({"mobile_scores": mobile_scores} if mobile_task else {}),
                        },
                    )
                    step_graph = build_step_graph(
                        env,
                        episode.simulator_states,
                        task_config,
                        scene_snapshot,
                        [
                            snapshot.simulator_state_index
                            for snapshot in ground_truth_trace.snapshots[1:]
                        ],
                        motion_config.relation_tolerance,
                    )
                    episode = replace(episode, scene_graph_steps=step_graph)
                    with _exclusive_writer_lock(writer_lock_file):
                        if writer is None:
                            # LeRobot starts streaming video encoders with its backend.
                            # Defer setup until the first successful rollout.
                            writer = TaskDatasetWriter(
                                output_path,
                                task_config.name,
                                task_config.scene_config,
                                initial_observation,
                                action_size=env.action_space.shape[0],
                                environment_state_size=initial_state.size,
                                task_snapshot=task_snapshot,
                                scene_snapshot=scene_snapshot,
                                gripper_action_index=env.robots[
                                    0
                                ].composite_controller.get_action_info_dict()[
                                    "right_gripper"
                                ][0],
                                native_action_layout={
                                    key: value
                                    for key, value in env.robots[0]
                                    .composite_controller.get_action_info_dict()
                                    .items()
                                    if key != "Action Dimension"
                                },
                                store_depth=store_depth,
                                video_cameras=video_cameras,
                                root_review_video=num_demos == 1,
                            )
                            for failure_seed, failure in pending_failures:
                                writer.log_failure(failure_seed, failure)
                            pending_failures.clear()
                        writer.save_episode(episode)
                        if successful_demos + 1 == num_demos:
                            writer.finalize()
                            writer = None
                        _release_unused_writer_memory()
                successful_demos += 1
                attempt_succeeded = True
                LOGGER.info(
                    "Collected demonstration %d/%d with seed %d",
                    successful_demos,
                    num_demos,
                    seed,
                )
            except Exception as error:
                attempt_failure = error
                LOGGER.exception("Rejected task rollout with seed %d", seed)
                if writer is None:
                    pending_failures.append((seed, error))
                else:
                    writer.discard_episode()
                    writer.log_failure(seed, error)
            finally:
                if attempt_log is not None:
                    log_path = Path(attempt_log)
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    metrics = (
                        controller.motion.metrics.to_dict(env.config.control_freq)
                        if controller is not None and env is not None
                        else None
                    )
                    event = {
                        "task": task_config.name,
                        "seed": seed,
                        "oracle_mode": oracle_mode,
                        "success": attempt_succeeded,
                        "active_command_index": active_command_index,
                        "completed_commands": completed_commands,
                        "wall_seconds": time.monotonic() - attempt_start,
                        "motion_metrics": metrics,
                        "failure": (
                            attempt_failure.to_dict()
                            if hasattr(attempt_failure, "to_dict")
                            else str(attempt_failure)
                            if attempt_failure
                            else None
                        ),
                    }
                    with log_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event) + "\n")
                if viewer is not None:
                    viewer.close()
                if env is not None:
                    env.close()
    finally:
        if writer is not None:
            with _exclusive_writer_lock(writer_lock_file):
                writer.finalize()

    if successful_demos != num_demos:
        raise RuntimeError(
            f"Collected {successful_demos}/{num_demos} successful demonstrations "
            f"after {attempt_limit} attempts"
        )
    return successful_demos


def _default_detection_cameras(env: SceneGymEnv) -> tuple[str, ...]:
    camera_group = env.config.cameras
    if camera_group is None:
        raise ValueError("Task collection requires configured cameras")
    return camera_group.names


@contextlib.contextmanager
def _exclusive_writer_lock(lock_file: str | Path | None):
    """Serialize memory-heavy LeRobot commits across collection processes."""
    if lock_file is None:
        yield
        return
    lock_path = Path(lock_file)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _release_unused_writer_memory() -> None:
    """Return large temporary LeRobot/Arrow allocations to the OS."""
    gc.collect()
    malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if malloc_trim is not None:
        malloc_trim(0)


def _resolve_view_camera(env: SceneGymEnv, requested: str | None) -> str:
    camera_group = env.config.cameras
    if camera_group is None:
        raise ValueError("Live viewing requires configured cameras")
    camera_name = requested or camera_group.names[0]
    if camera_name not in camera_group.names:
        raise ValueError(
            f"Unknown view camera '{camera_name}'. Expected one of: "
            + ", ".join(camera_group.names)
        )
    return camera_name


def _load_scene_snapshot(task_path: Path, scene_reference: str) -> dict[str, Any]:
    candidate = Path(scene_reference).expanduser()
    if not candidate.is_absolute():
        relative_candidate = task_path.parent / candidate
        if relative_candidate.is_file():
            candidate = relative_candidate
        else:
            candidate = resolve_scene_config(scene_reference)
    return _load_mapping(candidate)


def _load_mapping(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            value = json.load(stream)
        else:
            value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


HANG_TRACEBACK_SECONDS = 1150.0
"""Stack dump written to stderr 50 s before the worker's 1,200 s attempt timeout."""


def main() -> None:
    """Parse command-line options and collect task demonstrations."""
    faulthandler.dump_traceback_later(HANG_TRACEBACK_SECONDS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Task YAML path or bundled name")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-demos", required=True, type=int)
    parser.add_argument("--seed", type=int, help="Override the task YAML seed")
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--detection-cameras", nargs="+")
    parser.add_argument(
        "--motion-executor",
        choices=("scripted", "planned"),
        default="planned",
        help="Low-level motion executor (default: planned)",
    )
    parser.add_argument("--oracle-mode", choices=("legacy", "skill"), default="skill")
    parser.add_argument("--attempt-log", type=Path)
    parser.add_argument(
        "--view",
        action="store_true",
        help="Show a live RGB camera window; press q to stop",
    )
    parser.add_argument(
        "--view-camera",
        help="Camera shown by --view (defaults to the first scene camera)",
    )
    parser.add_argument(
        "--no-store-depth",
        action="store_true",
        help="Do not store depth arrays (depth remains available to the oracle)",
    )
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        help="Cameras whose videos are stored (default: every configured camera)",
    )
    parser.add_argument(
        "--review-video-fps",
        type=int,
        help="Save a per-episode review.mp4 at this playback frame rate",
    )
    parser.add_argument(
        "--writer-lock-file",
        type=Path,
        help="Serialize LeRobot commits across parallel collector processes",
    )
    parser.add_argument(
        "--instruction-boundary-state-index",
        type=int,
        help="Hold command 0 until this pre-action state before instruction 1",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    collect_task_demos(
        args.task,
        args.output,
        args.num_demos,
        args.seed,
        max_attempts=args.max_attempts,
        detection_cameras=(
            tuple(args.detection_cameras) if args.detection_cameras else None
        ),
        view=args.view,
        view_camera=args.view_camera,
        motion_executor=args.motion_executor,
        oracle_mode=args.oracle_mode,
        store_depth=not args.no_store_depth,
        video_cameras=tuple(args.video_cameras) if args.video_cameras else None,
        review_video_fps=args.review_video_fps,
        writer_lock_file=args.writer_lock_file,
        attempt_log=args.attempt_log,
        instruction_boundary_state_index=args.instruction_boundary_state_index,
    )


if __name__ == "__main__":
    main()
