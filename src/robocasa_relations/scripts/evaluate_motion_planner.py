"""Run the planned task oracle and record headless multi-camera videos."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import cv2
import imageio.v2 as imageio
import numpy as np

from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.oracles import MotionConfig, PlannedMotionExecutor, TaskOracle
from robocasa_relations.task_config import load_task_config

LOGGER = logging.getLogger(__name__)


class HeadlessVideoRecorder:
    """Stream configured RGB observations to an annotated MP4 file."""

    def __init__(
        self,
        output_path: Path,
        camera_names: tuple[str, ...],
        frames_per_second: int,
    ) -> None:
        """Open an H.264 video writer without requiring an onscreen display."""
        self.output_path = output_path
        self.camera_names = camera_names
        self.temporary_path = output_path.with_name(
            f"{output_path.stem}.partial{output_path.suffix}"
        )
        self._writer = imageio.get_writer(
            self.temporary_path,
            fps=frames_per_second,
            codec="libx264",
            quality=8,
        )

    def append(
        self,
        observation: Mapping[str, np.ndarray],
        stage: str,
        overlays: object = None,
    ) -> None:
        """Append a labeled horizontal montage of the selected cameras."""
        del overlays
        frames = [
            np.asarray(observation[f"{camera_name}_image"]).copy()
            for camera_name in self.camera_names
        ]
        frame = np.concatenate(frames, axis=1)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(
            frame,
            stage,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self._writer.append_data(frame)

    def close(self, destination: Path | None = None) -> None:
        """Finalize the video and move it to its final destination."""
        self._writer.close()
        final_path = destination or self.output_path
        final_path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary_path.replace(final_path)


def evaluate_motion_planner(
    task_reference: str | Path,
    output_dir: str | Path,
    seeds: tuple[int, ...],
    camera_names: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Run task rollouts and save videos plus per-seed motion metrics."""
    if not seeds:
        raise ValueError("At least one seed is required")
    task_config = load_task_config(task_reference)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results_path = output_path / "results.json"
    saved_results: list[dict[str, Any]] = []
    if results_path.is_file():
        loaded_results = json.loads(results_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_results, list):
            raise ValueError(f"Expected a list in {results_path}")
        saved_results = loaded_results
    current_results: list[dict[str, Any]] = []

    for seed in seeds:
        scene_config = replace(
            task_config.scene_config,
            seed=seed,
            controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
        )
        env = make_scene_env(scene_config, horizon=3000)
        if not isinstance(env, SceneGymEnv):
            raise TypeError("make_scene_env() did not return SceneGymEnv")
        configured_cameras = (
            scene_config.cameras.names if scene_config.cameras is not None else ()
        )
        selected_cameras = camera_names or configured_cameras
        unknown_cameras = sorted(set(selected_cameras) - set(configured_cameras))
        if unknown_cameras:
            env.close()
            raise ValueError("Unknown video cameras: " + ", ".join(unknown_cameras))

        video_path = output_path / f"seed_{seed:04d}.mp4"
        recorder: HeadlessVideoRecorder | None = None
        motion: PlannedMotionExecutor | None = None
        try:
            observation, _ = env.reset(seed=seed)
            recorder = HeadlessVideoRecorder(
                video_path, selected_cameras, scene_config.control_freq
            )
            recorder.append(observation, f"seed {seed}: initial scene")
            motion_config = MotionConfig()
            motion = PlannedMotionExecutor(
                env,
                recorder=recorder,
                config=motion_config,
                seed=seed,
            )
            oracle = TaskOracle(
                env,
                configured_cameras[:2],
                motion_config=motion_config,
                motion_executor=motion,
            )
            for command_index, command in enumerate(task_config.commands):
                observation, _ = oracle.execute_command(
                    observation, command, command_index
                )

            result = {
                "seed": seed,
                "success": True,
                "video": video_path.name,
                "metrics": motion.metrics.to_dict(scene_config.control_freq),
            }
            recorder.close()
            recorder = None
            LOGGER.info("Completed planned rollout for seed %d", seed)
        except Exception as error:
            LOGGER.exception("Planned rollout failed for seed %d", seed)
            failure_video = output_path / "failures" / f"seed_{seed:04d}.mp4"
            if recorder is not None:
                recorder.close(failure_video)
                recorder = None
            result = {
                "seed": seed,
                "success": False,
                "video": str(failure_video.relative_to(output_path)),
                "error": (error.to_dict() if hasattr(error, "to_dict") else str(error)),
                "metrics": (
                    motion.metrics.to_dict(scene_config.control_freq)
                    if motion is not None
                    else None
                ),
            }
        finally:
            if recorder is not None:
                recorder.close(output_path / "failures" / f"seed_{seed:04d}.mp4")
            env.close()

        current_results.append(result)
        saved_results = [
            saved_result
            for saved_result in saved_results
            if saved_result.get("seed") != seed
        ]
        saved_results.append(result)
        saved_results.sort(key=lambda saved_result: saved_result["seed"])
        results_path.write_text(
            json.dumps(saved_results, indent=2) + "\n", encoding="utf-8"
        )
    return current_results


def main() -> None:
    """Parse command-line options and run headless planner evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", default="example_put_objects_in_basket", help="Task config"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--cameras", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    results = evaluate_motion_planner(
        args.task,
        args.output,
        tuple(args.seeds),
        tuple(args.cameras) if args.cameras else None,
    )
    success_count = sum(result["success"] for result in results)
    LOGGER.info("Successful rollouts: %d/%d", success_count, len(results))
    if success_count != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
