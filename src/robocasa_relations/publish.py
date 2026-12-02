"""Publish raw collection shards as one LeRobot v3 dataset per family and split.

A raw shard is one demo written by ``collect_task_demos`` (three 640x480 videos, no
depth). The published dataset keeps the recorded columns (states, robot state, actions,
annotations, rewards), replaces the video by the front camera re-rendered from the
recorded states at 320x240, and keeps every per-episode extra (states, model xml,
calibration, scene and task descriptions, scene graphs) in
``extras/episode_<index>/``. ``meta/manifest.jsonl`` maps each episode to its manifest
entry (split, layout, style, seed, stem). Rerunning skips episodes already published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from robocasa_relations.manifest import ManifestEntry, read_manifest

LOGGER = logging.getLogger(__name__)
FRONT_CAMERA = "robot_and_counter"
FRONT_VIDEO_KEY = f"observation.images.{FRONT_CAMERA}"
PUBLISHED_WIDTH = 320
PUBLISHED_HEIGHT = 240
RAW_EPISODE_DIRECTORY = Path("extras/episode_000000")
AUTOMATIC_COLUMNS = frozenset(
    {"timestamp", "frame_index", "episode_index", "index", "task_index"}
)
DROPPED_FEATURE_PREFIXES = ("observation.depth.", "observation.images.")
# Their length follows the task's object count, so one dataset cannot hold them; the
# per-episode ``states.npz`` extra reproduces them by replay.
OBJECT_STATE_KEY = "observation.object_state"
OBJECT_POSES_FILE = "object_poses.npz"
OBJECT_POSE_SIZE = 7  # x, y, z, qx, qy, qz, qw
VARIABLE_LENGTH_FEATURES = frozenset(
    {OBJECT_STATE_KEY, "observation.environment_state"}
)
RENDER_WINDOW_BYTES = 4 * 2**30
# LeRobot's streaming encoder silently drops frames when its queue (default 30) is
# full, which happens as soon as frames arrive faster than they are encoded. The queue
# must hold a whole episode (horizon 3,200 steps).
ENCODER_QUEUE_FRAMES = 4096
MANIFEST_FILE = "meta/manifest.jsonl"
DATASET_EXTRAS = ("task.json", "schema.json")


class FrontRenderer(Protocol):
    """Renders the front camera for every pre-action state of a raw shard."""

    def render(
        self, shard: Path, states: np.ndarray, width: int, height: int
    ) -> Iterator[np.ndarray]:
        """Yield one ``height x width x 3`` uint8 frame per state in ``states``."""


class SplitDataset(Protocol):
    """The part of ``LeRobotDataset`` the publisher uses."""

    def add_frame(self, frame: dict[str, Any]) -> None:
        """Append one frame to the episode buffer."""

    def save_episode(self) -> None:
        """Commit the buffered episode."""

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        """Drop the buffered episode."""

    def finalize(self) -> None:
        """Write the dataset footers."""


class SimulatorFrontRenderer:
    """Replay recorded states in the simulator and render the front camera."""

    def render(
        self, shard: Path, states: np.ndarray, width: int, height: int
    ) -> Iterator[np.ndarray]:
        """Rebuild the demo's scene from its extras and render each state."""
        from robocasa_relations.data_collection.task_replay import (
            restore_episode_model,
            set_simulator_state,
        )
        from robocasa_relations.example_env import SceneGymEnv, make_scene_env
        from robocasa_relations.scene_config import SceneConfig

        scene_data = json.loads(
            (shard / RAW_EPISODE_DIRECTORY / "scene.json").read_text()
        )
        env = make_scene_env(SceneConfig.from_dict(scene_data), horizon=len(states))
        assert isinstance(env, SceneGymEnv)
        try:
            restore_episode_model(env, shard, 0)
            for state in states:
                set_simulator_state(env, state)
                yield env.sim.render(
                    camera_name=FRONT_CAMERA, width=width, height=height
                )[::-1].copy()
        finally:
            env.close()


def episode_length(shard: Path) -> int:
    """Return the number of frames a raw shard publishes."""
    return len(read_raw_episode(shard)[0])


def render_shard_frames(shard: Path, width: int, height: int) -> np.ndarray:
    """Render all frames of one raw shard (runs in a pool process)."""
    with np.load(shard / RAW_EPISODE_DIRECTORY / "states.npz") as archive:
        states = np.asarray(archive["states"])[: episode_length(shard)]
    return np.stack(list(SimulatorFrontRenderer().render(shard, states, width, height)))


class PooledFrontRenderer:
    """Render shards ahead of the writer in a process pool, handing frames out in order.

    ``prepare`` queues the shards in publish order; ``render`` returns the frames of the
    next shard once its future is done. At most ``window_bytes`` of rendered frames are
    in flight, so memory stays bounded. A failed render raises from ``render``, which
    stops the publish loudly.
    """

    def __init__(
        self,
        executor: Executor,
        render_shard: Callable[[Path, int, int], np.ndarray] = render_shard_frames,
        window_bytes: int = RENDER_WINDOW_BYTES,
        frame_count: Callable[[Path], int] = episode_length,
    ):
        """Use ``executor`` to run ``render_shard`` for each prepared shard."""
        self.executor = executor
        self.render_shard = render_shard
        self.window_bytes = window_bytes
        self.frame_count = frame_count
        self.waiting: deque[tuple[Path, int, int]] = deque()
        self.running: dict[Path, tuple[Future, int]] = {}
        self.in_flight_bytes = 0

    def prepare(self, shards: list[Path], width: int, height: int) -> None:
        """Queue the shards to render, in the order they will be published."""
        self.waiting = deque(
            (shard, self.frame_count(shard) * width * height * 3, width)
            for shard in shards
        )
        self.height = height
        self._submit_within_window()

    def render(
        self, shard: Path, states: np.ndarray, width: int, height: int
    ) -> Iterator[np.ndarray]:
        """Return the pre-rendered frames of a prepared ``shard``."""
        future, size = self.running.pop(shard)
        try:
            frames = future.result()
        finally:
            self.in_flight_bytes -= size
            self._submit_within_window()
        if len(frames) != len(states):
            raise ValueError(
                f"{shard}: rendered {len(frames)} frames for {len(states)}"
            )
        return iter(frames)

    def _submit_within_window(self) -> None:
        while self.waiting:
            shard, size, width = self.waiting[0]
            if self.running and self.in_flight_bytes + size > self.window_bytes:
                return
            self.waiting.popleft()
            self.running[shard] = (
                self.executor.submit(self.render_shard, shard, width, self.height),
                size,
            )
            self.in_flight_bytes += size


def make_render_pool(workers: int, gpus: list[str]) -> ProcessPoolExecutor:
    """Spawn ``workers`` render processes; process ``i`` uses EGL device ``i % n``."""
    context = multiprocessing.get_context("spawn")
    counter = context.Value("i", 0)
    return ProcessPoolExecutor(
        workers,
        mp_context=context,
        initializer=_select_gpu,
        initargs=(counter, gpus),
    )


def _select_gpu(counter: Any, gpus: list[str]) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    os.environ["MUJOCO_EGL_DEVICE_ID"] = gpus[index % len(gpus)]


def count_video_frames(path: Path) -> int:
    """Return the number of frames in a video file (packets of its first stream)."""
    import av

    with av.open(str(path)) as container:
        return sum(1 for packet in container.demux(video=0) if packet.size)


def verify_published_videos(dataset_root: Path, fps: int) -> None:
    """Fail unless every episode's video holds exactly its frames on an exact timeline.

    LeRobot's streaming encoder drops frames silently when its queue is full, so a
    published dataset must prove that each video file has as many frames as the
    episodes in it have states, and that each episode starts where the previous one
    ended and lasts ``length / fps`` seconds.

    Raises:
        ValueError: With every mismatch found.
    """
    episode_files = sorted(
        (dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet")
    )
    if not episode_files:
        return
    episodes = pd.concat([pd.read_parquet(path) for path in episode_files])
    video_keys = sorted(
        {
            column.split("/")[1]
            for column in episodes.columns
            if column.startswith("videos/") and column.endswith("/from_timestamp")
        }
    )
    problems: list[str] = []
    for key in video_keys:
        prefix = f"videos/{key}/"
        for (chunk, file), group in episodes.groupby(
            [prefix + "chunk_index", prefix + "file_index"]
        ):
            group = group.sort_values("episode_index")
            video = dataset_root / f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4"
            expected = int(group["length"].sum())
            actual = count_video_frames(video)
            if actual != expected:
                problems.append(f"{video}: {actual} frames, episodes need {expected}")
            clock = float(group[prefix + "from_timestamp"].iloc[0])
            for _, row in group.iterrows():
                start, end = (
                    row[prefix + "from_timestamp"],
                    row[prefix + "to_timestamp"],
                )
                length = row["length"] / fps
                if (
                    abs(start - clock) > 0.5 / fps
                    or abs(end - start - length) > 0.5 / fps
                ):
                    problems.append(
                        f"{video}: episode {int(row['episode_index'])} runs "
                        f"{start:.3f}-{end:.3f} s, "
                        f"expected {clock:.3f}-{clock + length:.3f} s"
                    )
                clock = clock + length
    if problems:
        raise ValueError("Published videos are inconsistent:\n" + "\n".join(problems))


def published_features(
    raw_info: dict[str, Any], width: int, height: int
) -> dict[str, dict[str, Any]]:
    """Raw features without depth and extra cameras, plus the resized front video."""
    features = {
        key: {**value, "shape": tuple(value["shape"])}
        for key, value in raw_info["features"].items()
        if key not in AUTOMATIC_COLUMNS | VARIABLE_LENGTH_FEATURES
        and not key.startswith(DROPPED_FEATURE_PREFIXES)
    }
    features[FRONT_VIDEO_KEY] = {
        "dtype": "video",
        "shape": (height, width, 3),
        "names": ["height", "width", "channel"],
    }
    return features


def read_raw_episode(shard: Path) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Return the raw parquet rows, the task text and ``meta/info.json``."""
    table = pq.read_table(shard / "data/chunk-000/file-000.parquet")
    info = json.loads((shard / "meta/info.json").read_text())
    tasks = pd.read_parquet(shard / "meta/tasks.parquet")
    return table.to_pandas(), str(tasks.index[0]), info


def build_frame(
    row: pd.Series,
    features: dict[str, dict[str, Any]],
    task: str,
    front_image: np.ndarray,
) -> dict[str, Any]:
    """Convert one raw parquet row to a LeRobot frame with the new front image."""
    frame: dict[str, Any] = {"task": task, FRONT_VIDEO_KEY: front_image}
    for key, feature in features.items():
        if key == FRONT_VIDEO_KEY:
            continue
        if feature["dtype"] == "string":
            frame[key] = str(np.asarray(row[key]).reshape(-1)[0])
            continue
        frame[key] = np.asarray(row[key], dtype=feature["dtype"]).reshape(
            feature["shape"]
        )
    return frame


def publish_demo(
    dataset: SplitDataset,
    dataset_root: Path,
    entry: ManifestEntry,
    shard: Path,
    renderer: FrontRenderer,
    features: dict[str, dict[str, Any]],
    episode_index: int,
    width: int = PUBLISHED_WIDTH,
    height: int = PUBLISHED_HEIGHT,
) -> None:
    """Append one raw demo as an episode, copy its extras and record its manifest row.

    Raises:
        ValueError: If the published states differ from the raw states.
    """
    rows, task, raw_info = read_raw_episode(shard)
    with np.load(shard / RAW_EPISODE_DIRECTORY / "states.npz") as archive:
        states = np.asarray(archive["states"])
    if len(states) != len(rows) + 1:
        raise ValueError(f"{entry.stem}: {len(states)} states for {len(rows)} frames")
    try:
        frames = renderer.render(shard, states[: len(rows)], width, height)
        for (_, row), image in zip(rows.iterrows(), frames, strict=True):
            dataset.add_frame(build_frame(row, features, task, image))
        dataset.save_episode()
    except Exception:
        dataset.clear_episode_buffer(delete_images=True)
        raise
    copy_episode_extras(shard, dataset_root, episode_index)
    object_names = object_names_from_info(raw_info)
    episode_metadata = json.loads(
        (shard / RAW_EPISODE_DIRECTORY / "episode.json").read_text()
    ).get("metadata", {})
    object_poses = object_poses_by_name(
        np.stack(rows[OBJECT_STATE_KEY].to_numpy()), object_names
    )
    episode_extras = dataset_root / "extras" / f"episode_{episode_index:06d}"
    np.savez(episode_extras / OBJECT_POSES_FILE, **object_poses)
    verify_published_states(shard, dataset_root, episode_index)
    (dataset_root / MANIFEST_FILE).parent.mkdir(parents=True, exist_ok=True)
    with (dataset_root / MANIFEST_FILE).open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "episode_index": episode_index,
                    **asdict(entry),
                    "objects": object_names,
                    "placement_resamples": episode_metadata.get(
                        "placement_resamples", {}
                    ),
                }
            )
            + "\n"
        )


def object_names_from_info(raw_info: dict[str, Any]) -> list[str]:
    """Return the scene's object names in the order of the raw object-state vector."""
    names = raw_info["features"][OBJECT_STATE_KEY]["names"]
    return [name.rsplit(".", 1)[0] for name in names[::OBJECT_POSE_SIZE]]


def object_poses_by_name(
    object_state: np.ndarray, object_names: list[str]
) -> dict[str, np.ndarray]:
    """Split the (frames, 7 * objects) raw vector into (frames, 7) poses by name."""
    return {
        name: object_state[:, index * OBJECT_POSE_SIZE : (index + 1) * OBJECT_POSE_SIZE]
        for index, name in enumerate(object_names)
    }


def rebuild_object_state(
    object_poses: Mapping[str, np.ndarray], object_names: list[str]
) -> np.ndarray:
    """Rebuild the raw ``observation.object_state`` vector from poses by name."""
    return np.concatenate([object_poses[name] for name in object_names], axis=1)


def copy_episode_extras(shard: Path, dataset_root: Path, episode_index: int) -> None:
    """Copy the demo's extras next to the published episode."""
    target = dataset_root / "extras" / f"episode_{episode_index:06d}"
    shutil.copytree(shard / RAW_EPISODE_DIRECTORY, target)
    for name in DATASET_EXTRAS:
        source = shard / "extras" / name
        if source.is_file():
            shutil.copy(source, target / name)


def verify_published_states(
    shard: Path, dataset_root: Path, episode_index: int
) -> None:
    """Check the copied states file is byte-identical to the raw one."""
    published = dataset_root / "extras" / f"episode_{episode_index:06d}" / "states.npz"
    raw = shard / RAW_EPISODE_DIRECTORY / "states.npz"
    if _digest(published) != _digest(raw):
        raise ValueError(f"{shard}: published states differ from the raw states")


def published_stems(dataset_root: Path) -> set[str]:
    """Return the stems already recorded in the split's manifest."""
    path = dataset_root / MANIFEST_FILE
    if not path.is_file():
        return set()
    return {json.loads(line)["stem"] for line in path.read_text().splitlines() if line}


def open_split_dataset(
    dataset_root: Path, repo_id: str, features: dict[str, dict[str, Any]], fps: int
) -> Any:
    """Create the split dataset, or reopen it to append when it already exists."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    options = {
        "vcodec": "h264",
        "streaming_encoding": True,
        "encoder_queue_maxsize": ENCODER_QUEUE_FRAMES,
    }
    if (dataset_root / "meta/info.json").is_file():
        return LeRobotDataset(repo_id, root=dataset_root, **options)
    return LeRobotDataset.create(
        repo_id,
        fps=fps,
        features=features,
        root=dataset_root,
        robot_type="PandaOmron",
        use_videos=True,
        **options,
    )


def publish_split(
    entries: list[ManifestEntry],
    raw_root: Path,
    output_root: Path,
    renderer: FrontRenderer,
    *,
    delete_raw: bool = False,
) -> int:
    """Publish the available raw shards of one family and split.

    Args:
        entries: Manifest entries of a single family and split.
        raw_root: Directory with one raw shard per stem.
        output_root: Parent of the ``<family>/<split>`` dataset directories.
        renderer: Front-camera renderer.
        delete_raw: Delete each raw shard once its episode is published and verified.

    Returns:
        Number of episodes published in this call.
    """
    families = {(entry.family, entry.split) for entry in entries}
    if len(families) != 1:
        raise ValueError("publish_split needs entries of one family and split")
    family, split = families.pop()
    dataset_root = output_root / family / split
    done = published_stems(dataset_root)
    pending = [
        entry
        for entry in entries
        if entry.stem not in done and (raw_root / entry.stem).is_dir()
    ]
    if not pending:
        return 0
    raw_info = read_raw_episode(raw_root / pending[0].stem)[2]
    features = published_features(raw_info, PUBLISHED_WIDTH, PUBLISHED_HEIGHT)
    dataset = open_split_dataset(
        dataset_root, f"{family}_{split}", features, raw_info["fps"]
    )
    episode_index = len(done)
    published = 0
    if isinstance(renderer, PooledFrontRenderer):
        renderer.prepare(
            [raw_root / entry.stem for entry in pending],
            PUBLISHED_WIDTH,
            PUBLISHED_HEIGHT,
        )
    try:
        for entry in tqdm(pending, desc=f"{family}/{split}"):
            shard = raw_root / entry.stem
            publish_demo(
                dataset,
                dataset_root,
                entry,
                shard,
                renderer,
                features,
                episode_index,
            )
            episode_index += 1
            published += 1
            if delete_raw:
                shutil.rmtree(shard)
    finally:
        dataset.finalize()
    verify_published_videos(dataset_root, int(raw_info["fps"]))
    LOGGER.info("%s/%s: published %d episodes", family, split, published)
    return published


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Publish every split found in the given manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--delete-raw", action="store_true")
    parser.add_argument(
        "--render-workers",
        type=int,
        default=0,
        help="Render frames in this many processes ahead of the writer (0 = serial)",
    )
    parser.add_argument(
        "--render-gpus",
        default="0",
        help="Comma-separated EGL device ids for the render processes",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    entries = [entry for path in arguments.manifests for entry in read_manifest(path)]
    groups: dict[tuple[str, str], list[ManifestEntry]] = {}
    for entry in entries:
        groups.setdefault((entry.family, entry.split), []).append(entry)
    pool = (
        make_render_pool(arguments.render_workers, arguments.render_gpus.split(","))
        if arguments.render_workers
        else None
    )
    renderer = PooledFrontRenderer(pool) if pool else SimulatorFrontRenderer()
    try:
        for group in groups.values():
            publish_split(
                group,
                arguments.raw_root,
                arguments.output_root,
                renderer,
                delete_raw=arguments.delete_raw,
            )
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
