"""Export and replay-check surface tracks on validated task demonstrations."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import pyarrow.parquet as parquet
from PIL import Image, ImageDraw

from robocasa_relations.data_collection.surface_point_tracks import (
    build_surface_point_tracks,
)
from robocasa_relations.data_collection.task_dataset import SURFACE_POINT_COUNT
from robocasa_relations.task_suite import load_task_suite

LOGGER = logging.getLogger(__name__)
OVERLAY_TASKS = {
    "pack_and_arrange_snacks",
    "sort_groceries_with_bowl",
    "serve_breakfast_on_tray",
    "pack_tupperware_and_arrange",
    "weigh_two_items_in_sequence",
}
COLORS = (
    (255, 50, 50),
    (50, 255, 75),
    (50, 170, 255),
    (255, 195, 40),
    (215, 75, 255),
    (40, 255, 230),
)


def _restore_state(
    model: mujoco.MjModel, data: mujoco.MjData, state: np.ndarray
) -> None:
    data.time = state[0]
    data.qpos[:] = state[1 : 1 + model.nq]
    data.qvel[:] = state[1 + model.nq :]
    mujoco.mj_forward(model, data)


def _replay_error(
    model_xml: str,
    states: np.ndarray,
    objects: list[dict[str, Any]],
    tracks: dict[str, np.ndarray],
) -> float:
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    indices = sorted(
        {0, len(states) // 4, len(states) // 2, 3 * len(states) // 4, len(states) - 1}
    )
    maximum = 0.0
    for index in indices:
        _restore_state(model, data, states[index])
        for object_index, obj in enumerate(objects):
            body_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{obj['name']}_main"
            )
            expected = (
                tracks["local_points"][object_index]
                @ data.xmat[body_id].reshape(3, 3).T
                + data.xpos[body_id]
            )
            error = np.linalg.norm(
                expected - tracks["world_points"][index, object_index], axis=1
            )
            maximum = max(maximum, float(error.max()))
    return maximum


def _observation_pose_error(
    dataset_dir: Path, objects: list[dict[str, Any]], tracks: dict[str, np.ndarray]
) -> tuple[float, float]:
    parquet_path = next((dataset_dir / "data").glob("*/*.parquet"))
    column = parquet.read_table(parquet_path, columns=["observation.object_state"])
    indices = sorted({0, len(column) // 2, len(column) - 1})
    maximum_position = 0.0
    maximum_quaternion = 0.0
    for index in indices:
        observed = np.asarray(column[0][index].as_py()).reshape(len(objects), 7)
        saved = tracks["root_poses_wxyz"][index]
        maximum_position = max(
            maximum_position,
            float(np.linalg.norm(observed[:, :3] - saved[:, :3], axis=1).max()),
        )
        saved_xyzw = saved[:, [4, 5, 6, 3]]
        quaternion_error = np.minimum(
            np.linalg.norm(observed[:, 3:] - saved_xyzw, axis=1),
            np.linalg.norm(observed[:, 3:] + saved_xyzw, axis=1),
        )
        maximum_quaternion = max(maximum_quaternion, float(quaternion_error.max()))
    return maximum_position, maximum_quaternion


def _draw_overlay(
    dataset_dir: Path,
    episode_dir: Path,
    output_path: Path,
    tracks: dict[str, np.ndarray],
    camera_name: str,
) -> dict[str, int]:
    video_path = next(
        (dataset_dir / "videos" / f"observation.images.{camera_name}").glob("*/*.mp4")
    )
    with imageio.get_reader(video_path) as reader:
        image = Image.fromarray(np.asarray(reader.get_data(0), dtype=np.uint8))
    with np.load(episode_dir / "camera_calibration.npz") as calibration:
        intrinsics = calibration[f"{camera_name}.intrinsics"]
        world_to_camera = np.linalg.inv(calibration[f"{camera_name}.camera_to_world"])
    parquet_path = next((dataset_dir / "data").glob("*/*.parquet"))
    column = parquet.read_table(
        parquet_path, columns=[f"observation.depth.{camera_name}"]
    )
    depth = np.asarray(column[0][0].as_py(), dtype=np.float32) / 1000
    draw = ImageDraw.Draw(image)
    projected_count = 0
    depth_consistent_count = 0
    for object_index, points in enumerate(tracks["world_points"][0]):
        homogeneous = np.column_stack((points, np.ones(len(points))))
        camera_points = (homogeneous @ world_to_camera.T)[:, :3]
        valid = camera_points[:, 2] > 0
        pixels = camera_points @ intrinsics.T
        pixels[:, :2] /= pixels[:, 2:3]
        for point_index in np.flatnonzero(valid):
            x, y = np.rint(pixels[point_index, :2]).astype(int)
            if not (0 <= x < image.width and 0 <= y < image.height):
                continue
            projected_count += 1
            visible = abs(float(depth[y, x]) - camera_points[point_index, 2]) < 0.03
            if visible:
                depth_consistent_count += 1
            color = COLORS[object_index % len(COLORS)] if visible else (110, 110, 110)
            radius = 3 if visible else 1
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    image.save(output_path)
    return {
        "projected_points": projected_count,
        "depth_consistent_points": depth_consistent_count,
    }


def validate_episode(
    dataset_dir: Path, output_dir: Path, *, overlay: bool
) -> dict[str, Any]:
    """Export one episode and compare tracks with independently replayed states."""
    episode_dir = dataset_dir / "extras" / "episode_000000"
    scene = json.loads((dataset_dir / "extras" / "scene.json").read_text())
    model_xml = gzip.open(episode_dir / "model.xml.gz", "rt").read()
    with np.load(episode_dir / "states.npz") as archive:
        states = archive["states"]
    tracks, metadata = build_surface_point_tracks(
        model_xml, states, scene, SURFACE_POINT_COUNT
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "surface_point_tracks.npz", **tracks)
    (output_dir / "surface_point_tracks.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    replay_error = _replay_error(model_xml, states, scene["objects"], tracks)
    pose_error, quaternion_error = _observation_pose_error(
        dataset_dir, scene["objects"], tracks
    )
    overlay_counts = (
        _draw_overlay(
            dataset_dir,
            episode_dir,
            output_dir / "overlay_robot_and_counter.png",
            tracks,
            "robot_and_counter",
        )
        if overlay
        else None
    )
    result = {
        "source_dataset": str(dataset_dir),
        "state_count": len(states),
        "declared_object_count": len(scene["objects"]),
        "exported_object_count": len(metadata["objects"]),
        "mesh_source_count": sum(
            source["type"] == "mesh"
            for obj in metadata["objects"]
            for source in obj["sources"]
        ),
        "ellipsoid_source_count": sum(
            source["type"] == "ellipsoid"
            for obj in metadata["objects"]
            for source in obj["sources"]
        ),
        "maximum_replay_error_m": replay_error,
        "maximum_observation_position_error_m": pose_error,
        "maximum_observation_quaternion_error": quaternion_error,
        "raw_track_bytes": sum(value.nbytes for value in tracks.values()),
        "compressed_track_bytes": (output_dir / "surface_point_tracks.npz")
        .stat()
        .st_size,
        "overlay": overlay_counts,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> None:
    """Validate one successful skill demonstration for each suite entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results: dict[str, Any] = {}
    for entry in load_task_suite("diverse_task_scene_suite").tasks:
        task = entry.task
        datasets = sorted((args.source_root / "skill" / task).glob("demo_*/extras"))
        if not datasets:
            raise FileNotFoundError(f"No successful skill shard for {task}")
        dataset_dir = datasets[0].parent
        LOGGER.info("Validating %s from %s", task, dataset_dir)
        results[task] = validate_episode(
            dataset_dir, args.output_dir / task, overlay=task in OVERLAY_TASKS
        )
        (args.output_dir / "report.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
    LOGGER.info("Validated %d suite entries", len(results))


if __name__ == "__main__":
    main()
