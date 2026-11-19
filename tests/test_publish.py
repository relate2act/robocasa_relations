"""Publishing raw shards into one dataset per family and split, with fakes."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robocasa_relations.manifest import ManifestEntry
from robocasa_relations.publish import (
    FRONT_VIDEO_KEY,
    MANIFEST_FILE,
    PooledFrontRenderer,
    publish_split,
    published_features,
    published_stems,
    rebuild_object_state,
    verify_published_videos,
)

FRAME_COUNT = 4
RAW_FEATURES = {
    "observation.images.robot_left": {"dtype": "video", "shape": [480, 640, 3]},
    "observation.images.robot_and_counter": {"dtype": "video", "shape": [480, 640, 3]},
    "observation.depth.robot_and_counter": {"dtype": "uint16", "shape": [480, 640]},
    "observation.state": {"dtype": "float32", "shape": [3]},
    "observation.environment_state": {"dtype": "float64", "shape": [5]},
    "observation.object_state": {
        "dtype": "float32",
        "shape": [14],
        "names": [
            f"{name}.{component}"
            for name in ("apple", "basket")
            for component in ("x", "y", "z", "qx", "qy", "qz", "qw")
        ],
    },
    "action": {"dtype": "float32", "shape": [2]},
    "next.reward": {"dtype": "float32", "shape": [1]},
    "timestamp": {"dtype": "float32", "shape": [1]},
    "frame_index": {"dtype": "int64", "shape": [1]},
}


class FakeDataset:
    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []
        self.episodes: list[int] = []
        self.finalized = False

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.frames.append(frame)

    def save_episode(self) -> None:
        self.episodes.append(len(self.frames))

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        self.frames = self.frames[: self.episodes[-1] if self.episodes else 0]

    def finalize(self) -> None:
        self.finalized = True


class FakeRenderer:
    def __init__(self) -> None:
        self.sizes: list[tuple[int, int, int]] = []

    def render(
        self, shard: Path, states: np.ndarray, width: int, height: int
    ) -> Iterator[np.ndarray]:
        self.sizes.append((len(states), width, height))
        for index in range(len(states)):
            yield np.full((height, width, 3), index, dtype=np.uint8)


def make_shard(raw_root: Path, stem: str) -> Path:
    shard = raw_root / stem
    (shard / "data/chunk-000").mkdir(parents=True)
    (shard / "meta").mkdir()
    episode = shard / "extras/episode_000000"
    episode.mkdir(parents=True)
    rows = {
        "observation.state": [[float(i)] * 3 for i in range(FRAME_COUNT)],
        "observation.environment_state": [[float(i)] * 5 for i in range(FRAME_COUNT)],
        "observation.object_state": [
            [float(i)] * 7 + [float(i) + 0.5] * 7 for i in range(FRAME_COUNT)
        ],
        "action": [[0.1 * i, 0.2] for i in range(FRAME_COUNT)],
        "next.reward": [[0.0] for _ in range(FRAME_COUNT)],
        "timestamp": [[0.05 * i] for i in range(FRAME_COUNT)],
        "frame_index": [[i] for i in range(FRAME_COUNT)],
    }
    pq.write_table(pa.table(rows), shard / "data/chunk-000/file-000.parquet")
    (shard / "meta/info.json").write_text(
        json.dumps({"fps": 20, "features": RAW_FEATURES})
    )
    pd.DataFrame({"task_index": [0]}, index=["move apple in basket"]).to_parquet(
        shard / "meta/tasks.parquet"
    )
    np.savez(
        episode / "states.npz", states=np.arange((FRAME_COUNT + 1) * 5).reshape(-1, 5)
    )
    (episode / "scene.json").write_text(json.dumps({"scene": {"style_id": 12}}))
    (episode / "episode.json").write_text(
        json.dumps({"metadata": {"placement_resamples": {"already_satisfied": 2}}})
    )
    (shard / "extras/task.json").write_text(json.dumps({"name": stem}))
    return shard


def entry(stem: str, demo: int = 0) -> ManifestEntry:
    return ManifestEntry(
        task="1step_apple_in_basket_easy",
        demo=demo,
        family="base",
        split="train",
        layout=12,
        style=12,
        seed=1 + demo,
        stem=stem,
        island_fixture="island_island_group",
    )


@pytest.fixture
def fake_dataset(monkeypatch) -> FakeDataset:
    dataset = FakeDataset()
    monkeypatch.setattr(
        "robocasa_relations.publish.open_split_dataset", lambda *args: dataset
    )
    return dataset


def test_published_features_drop_depth_and_other_cameras_and_resize_front() -> None:
    features = published_features({"features": RAW_FEATURES}, 320, 240)

    assert not any(key.startswith("observation.depth.") for key in features)
    assert "observation.images.robot_left" not in features
    assert features[FRONT_VIDEO_KEY]["shape"] == (240, 320, 3)
    assert "timestamp" not in features and "frame_index" not in features
    assert "observation.environment_state" not in features
    assert "observation.object_state" not in features


def test_publish_split_writes_frames_extras_and_manifest(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    make_shard(raw_root, "stem_a")
    make_shard(raw_root, "stem_b")
    renderer = FakeRenderer()

    published = publish_split(
        [entry("stem_a"), entry("stem_b", 1)], raw_root, output_root, renderer
    )

    dataset_root = output_root / "base" / "train"
    assert published == 2
    assert renderer.sizes == [(FRAME_COUNT, 320, 240)] * 2
    assert len(fake_dataset.frames) == 2 * FRAME_COUNT
    first = fake_dataset.frames[1]
    assert first["task"] == "move apple in basket"
    assert first[FRONT_VIDEO_KEY].shape == (240, 320, 3)
    assert "observation.environment_state" not in first
    assert first["observation.state"].shape == (3,)
    assert fake_dataset.finalized
    assert (dataset_root / "extras/episode_000001/states.npz").is_file()
    assert (dataset_root / "extras/episode_000000/task.json").is_file()
    rows = [
        json.loads(line)
        for line in (dataset_root / MANIFEST_FILE).read_text().splitlines()
    ]
    assert [(row["episode_index"], row["stem"]) for row in rows] == [
        (0, "stem_a"),
        (1, "stem_b"),
    ]
    assert rows[0]["layout"] == 12 and rows[0]["style"] == 12
    assert rows[0]["objects"] == ["apple", "basket"]
    assert rows[0]["placement_resamples"] == {"already_satisfied": 2}


def test_object_state_is_rebuilt_from_the_published_poses(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    shard = make_shard(raw_root, "stem_a")
    publish_split([entry("stem_a")], raw_root, output_root, FakeRenderer())
    raw_rows = pq.read_table(shard / "data/chunk-000/file-000.parquet").to_pandas()
    raw_vector = np.stack(raw_rows["observation.object_state"].to_numpy())
    dataset_root = output_root / "base" / "train"
    manifest_row = json.loads(
        (dataset_root / MANIFEST_FILE).read_text().splitlines()[0]
    )

    with np.load(dataset_root / "extras/episode_000000/object_poses.npz") as poses:
        rebuilt = rebuild_object_state(poses, manifest_row["objects"])

    np.testing.assert_array_equal(rebuilt, raw_vector)


def test_rerun_skips_published_stems_and_missing_shards(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    make_shard(raw_root, "stem_a")
    entries = [entry("stem_a"), entry("stem_b", 1)]
    publish_split(entries, raw_root, output_root, FakeRenderer())
    make_shard(raw_root, "stem_b")

    published = publish_split(entries, raw_root, output_root, FakeRenderer())

    assert published == 1
    assert published_stems(output_root / "base" / "train") == {"stem_a", "stem_b"}
    manifest = (output_root / "base" / "train" / MANIFEST_FILE).read_text().splitlines()
    assert json.loads(manifest[1])["episode_index"] == 1


def test_delete_raw_removes_only_published_shards(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    make_shard(raw_root, "stem_a")

    publish_split(
        [entry("stem_a")], raw_root, output_root, FakeRenderer(), delete_raw=True
    )

    assert not (raw_root / "stem_a").exists()
    assert (output_root / "base/train/extras/episode_000000/states.npz").is_file()


def test_failed_render_clears_the_episode_and_keeps_the_raw_shard(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    make_shard(raw_root, "stem_a")

    class ShortRenderer(FakeRenderer):
        def render(self, shard, states, width, height):
            yield np.zeros((height, width, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        publish_split(
            [entry("stem_a")], raw_root, output_root, ShortRenderer(), delete_raw=True
        )

    assert (raw_root / "stem_a").is_dir()
    assert fake_dataset.finalized
    assert published_stems(output_root / "base" / "train") == set()


def test_mixed_splits_are_rejected(tmp_path: Path) -> None:
    other = ManifestEntry(**{**entry("b").__dict__, "split": "val"})

    with pytest.raises(ValueError, match="one family and split"):
        publish_split([entry("a"), other], tmp_path, tmp_path, FakeRenderer())


def render_fake(shard: Path, width: int, height: int) -> np.ndarray:
    """Stand-in for a render process; the first shard finishes last."""
    if shard.name == "stem_a":
        time.sleep(0.2)
    return np.stack(
        [
            np.full((height, width, 3), index, dtype=np.uint8)
            for index in range(FRAME_COUNT)
        ]
    )


def test_pooled_renderer_publishes_in_manifest_order_whatever_finishes_first(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    for stem in ("stem_a", "stem_b", "stem_c"):
        make_shard(raw_root, stem)
    with ThreadPoolExecutor(3) as executor:
        renderer = PooledFrontRenderer(
            executor, render_fake, frame_count=lambda shard: FRAME_COUNT
        )
        publish_split(
            [entry("stem_a"), entry("stem_b", 1), entry("stem_c", 2)],
            raw_root,
            output_root,
            renderer,
        )

    rows = [
        json.loads(line)
        for line in (output_root / "base/train" / MANIFEST_FILE)
        .read_text()
        .splitlines()
    ]
    assert [row["stem"] for row in rows] == ["stem_a", "stem_b", "stem_c"]
    assert len(fake_dataset.frames) == 3 * FRAME_COUNT


def test_pooled_renderer_keeps_the_in_flight_bytes_under_the_window() -> None:
    running = 0
    peak = 0
    lock = threading.Lock()

    def slow_render(shard: Path, width: int, height: int) -> np.ndarray:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return np.zeros((FRAME_COUNT, height, width, 3), dtype=np.uint8)

    frame_bytes = FRAME_COUNT * 2 * 2 * 3
    shards = [Path(f"s{index}") for index in range(6)]
    with ThreadPoolExecutor(6) as executor:
        renderer = PooledFrontRenderer(
            executor,
            slow_render,
            window_bytes=2 * frame_bytes,
            frame_count=lambda shard: FRAME_COUNT,
        )
        renderer.prepare(shards, 2, 2)
        for shard in shards:
            renderer.render(shard, np.zeros((FRAME_COUNT, 1)), 2, 2)

    assert peak <= 2


def test_pooled_render_failure_stops_the_publish_with_no_gap(
    tmp_path: Path, fake_dataset: FakeDataset
) -> None:
    raw_root, output_root = tmp_path / "raw", tmp_path / "out"
    for stem in ("stem_a", "stem_b", "stem_c"):
        make_shard(raw_root, stem)

    def crashing_render(shard: Path, width: int, height: int) -> np.ndarray:
        if shard.name == "stem_b":
            raise RuntimeError("render process died")
        return render_fake(shard, width, height)

    with ThreadPoolExecutor(3) as executor:
        renderer = PooledFrontRenderer(
            executor, crashing_render, frame_count=lambda shard: FRAME_COUNT
        )
        with pytest.raises(RuntimeError, match="render process died"):
            publish_split(
                [entry("stem_a"), entry("stem_b", 1), entry("stem_c", 2)],
                raw_root,
                output_root,
                renderer,
            )

    assert published_stems(output_root / "base" / "train") == {"stem_a"}


VIDEO_KEY = "observation.images.front"


def write_video_dataset(root: Path, lengths: list[int], video_frames: int) -> None:
    """A published-looking dataset: one mp4 and its episodes metadata."""
    import av

    video = root / f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for index in range(video_frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), index % 255, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]) / 20
    prefix = f"videos/{VIDEO_KEY}/"
    episodes = pd.DataFrame(
        {
            "episode_index": range(len(lengths)),
            "length": lengths,
            prefix + "chunk_index": 0,
            prefix + "file_index": 0,
            prefix + "from_timestamp": starts,
            prefix + "to_timestamp": starts + np.array(lengths) / 20,
        }
    )
    target = root / "meta/episodes/chunk-000/file-000.parquet"
    target.parent.mkdir(parents=True)
    episodes.to_parquet(target)


def test_video_check_accepts_exact_frames_and_timeline(tmp_path: Path) -> None:
    write_video_dataset(tmp_path, [10, 7, 5], video_frames=22)

    verify_published_videos(tmp_path, fps=20)


def test_video_check_fails_when_the_encoder_dropped_a_frame(tmp_path: Path) -> None:
    write_video_dataset(tmp_path, [10, 7, 5], video_frames=21)

    with pytest.raises(ValueError, match="21 frames, episodes need 22"):
        verify_published_videos(tmp_path, fps=20)


def test_video_check_fails_on_a_timeline_gap(tmp_path: Path) -> None:
    write_video_dataset(tmp_path, [10, 7, 5], video_frames=22)
    path = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pd.read_parquet(path)
    episodes.loc[1, f"videos/{VIDEO_KEY}/from_timestamp"] += 0.05
    episodes.to_parquet(path)

    with pytest.raises(ValueError, match="episode 1 runs"):
        verify_published_videos(tmp_path, fps=20)
