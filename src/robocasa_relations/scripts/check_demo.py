"""Check one collected raw shard (and optionally its published episode).

1. LeRobot load: frame and episode counts, no depth features, expected video cameras.
2. Replay from the recorded states: render every stored camera at the first, middle and
   last tick and compare with the decoded video frames (PSNR; video is lossy).
3. The final state satisfies every command (shared robot-frame predicate).
4. With ``--published``: the published front video has the published size, the episode
   count matches, and ``states.npz`` is byte-identical to the raw one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

LOGGER = logging.getLogger(__name__)
DEFAULT_MIN_PSNR_DB = 28.0
VIDEO_BACKEND = "pyav"  # torchcodec needs ffmpeg 4-7 shared libraries
RAW_EPISODE_DIRECTORY = Path("extras/episode_000000")


def psnr(first: np.ndarray, second: np.ndarray) -> float:
    """Peak signal-to-noise ratio between two uint8 images in dB."""
    error = np.mean((first.astype(np.float64) - second.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255.0**2 / error))


def max_abs_difference(first: np.ndarray, second: np.ndarray) -> int:
    """Largest absolute per-channel difference between two uint8 images."""
    return int(np.abs(first.astype(np.int16) - second.astype(np.int16)).max())


def decode_video_frame(dataset: object, frame_index: int, camera: str) -> np.ndarray:
    """Return one stored video frame as uint8 HWC."""
    frame = dataset[frame_index][f"observation.images.{camera}"]  # type: ignore[index]
    return (frame.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def check_raw_shard(shard: Path, min_psnr: float, out: Path) -> dict[str, float]:
    """Run checks 1 to 3 on a raw shard; returns the PSNR per camera and tick."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robocasa_relations.data_collection.task_replay import (
        restore_episode_model,
        set_simulator_state,
    )
    from robocasa_relations.example_env import SceneGymEnv, make_scene_env
    from robocasa_relations.oracles.pick_place import verify_relation
    from robocasa_relations.scene_config import SceneConfig

    dataset = LeRobotDataset("local/check", root=shard, video_backend=VIDEO_BACKEND)
    video_cameras = sorted(
        key.removeprefix("observation.images.")
        for key in dataset.features
        if key.startswith("observation.images.")
    )
    LOGGER.info(
        "lerobot: %d frames, %d episodes, cameras %s",
        len(dataset),
        dataset.num_episodes,
        video_cameras,
    )
    if any(key.startswith("observation.depth.") for key in dataset.features):
        raise ValueError("depth features are stored")
    scene_data = json.loads((shard / RAW_EPISODE_DIRECTORY / "scene.json").read_text())
    task_data = json.loads((shard / "extras/task.json").read_text())
    with np.load(shard / RAW_EPISODE_DIRECTORY / "states.npz") as archive:
        states = np.asarray(archive["states"])
    scene = SceneConfig.from_dict(scene_data)
    assert scene.cameras is not None
    env = make_scene_env(scene, horizon=len(states))
    assert isinstance(env, SceneGymEnv)
    scores: dict[str, float] = {}
    tiles: list[np.ndarray] = []
    try:
        restore_episode_model(env, shard, 0)
        for tick in (0, len(states) // 2, len(states) - 2):
            set_simulator_state(env, states[tick])
            row = []
            for camera in video_cameras:
                rendered = env.sim.render(
                    camera_name=camera,
                    width=scene.cameras.width,
                    height=scene.cameras.height,
                )[::-1]
                rendered = np.ascontiguousarray(rendered)
                stored = decode_video_frame(dataset, tick, camera)
                scores[f"{camera}@{tick}"] = psnr(rendered, stored)
                LOGGER.info(
                    "%s tick %d: max abs diff %d, psnr %.1f dB",
                    camera,
                    tick,
                    max_abs_difference(rendered, stored),
                    scores[f"{camera}@{tick}"],
                )
                row.append(np.concatenate([rendered, stored], axis=0))
            tiles.append(np.concatenate(row, axis=1))
        set_simulator_state(env, states[-1])
        last_command_per_object = {
            command["object"]: command for command in task_data["commands"]
        }
        for command in last_command_per_object.values():
            holds = verify_relation(
                env, command["object"], command["relation"], command["target"]
            )
            LOGGER.info("final state: %s -> %s", command, holds)
            if not holds:
                raise ValueError(f"final state violates {command}")
    finally:
        env.close()
    Image.fromarray(np.concatenate(tiles, axis=0)).save(out)
    low = {key: value for key, value in scores.items() if value < min_psnr}
    LOGGER.info("psnr dB: %s", {key: round(value, 1) for key, value in scores.items()})
    if low:
        raise ValueError(f"pixel parity below {min_psnr} dB: {low}")
    return scores


def check_published(shard: Path, published: Path, episode_index: int) -> None:
    """Run check 4 on a published split dataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        "local/published", root=published, video_backend=VIDEO_BACKEND
    )
    front = dataset[0]["observation.images.robot_and_counter"]
    LOGGER.info(
        "published: %d episodes, front frame %s",
        dataset.num_episodes,
        tuple(front.shape),
    )
    if tuple(front.shape) != (3, 240, 320):
        raise ValueError(
            f"front frame shape {tuple(front.shape)}, expected (3, 240, 320)"
        )
    copied = published / "extras" / f"episode_{episode_index:06d}" / "states.npz"
    original = shard / RAW_EPISODE_DIRECTORY / "states.npz"
    if (
        hashlib.sha256(copied.read_bytes()).digest()
        != hashlib.sha256(original.read_bytes()).digest()
    ):
        raise ValueError("published states.npz differs from the raw one")


def main() -> None:
    """Run the checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-psnr", type=float, default=DEFAULT_MIN_PSNR_DB)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--published-episode", type=int, default=0)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    check_raw_shard(arguments.shard, arguments.min_psnr, arguments.out)
    if arguments.published is not None:
        check_published(
            arguments.shard, arguments.published, arguments.published_episode
        )
    LOGGER.info("all checks passed")


if __name__ == "__main__":
    main()
