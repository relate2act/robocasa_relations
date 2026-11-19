"""Replay a published episode in plain MuJoCo and render RGB and depth for any camera.

Needs only ``mujoco``, ``numpy``, ``pandas``, ``Pillow`` and ``av`` (pyav); it imports
neither robosuite, robocasa nor ``robocasa_relations``. The episode's ``model.xml.gz``
references its mesh and texture files as ``$PKG_ROOT/<package>/models/assets/...``
(``<package>`` is robosuite or robocasa). ``--asset-root auto`` resolves them to the
installed packages (found without importing them); ``--asset-root robocasa=DIR`` points
one package at a directory (the one that contains ``models/assets``). Rendering needs an
OpenGL context: ``MUJOCO_GL=egl`` on a node with a GPU.

The published datasets keep only the front camera video. Every other camera
(``robot_left``, ``robot_right``, ``side_low``, ``robot0_eye_in_hand``) is reproduced
from the recorded states: the model xml has no scene cameras (added at runtime), so this
script adds them from ``camera_calibration.npz`` (OpenCV convention: x right, y
down, z forward, camera-to-world). Depth is metres along the optical axis (MuJoCo's
metric depth); the PNGs hold millimetres.

    python replay_episode.py DATASET_ROOT EPISODE_INDEX --camera side_low \\
        --width 640 --height 480 --frames 0:200:10 --out out/ --depth-png
    python replay_episode.py DATASET_ROOT EPISODE_INDEX --verify --frames 0:800:100 \\
        --asset-root auto
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from PIL import Image

LOGGER = logging.getLogger(__name__)
PUBLISHED_CAMERA = "robot_and_counter"
PUBLISHED_VIDEO_KEY = f"observation.images.{PUBLISHED_CAMERA}"
PUBLISHED_SIZE = (240, 320)
MODEL_CAMERAS = ("robot0_eye_in_hand", "robot0_robotview")
FAR_MARGIN = 0.999
OPENCV_TO_MUJOCO_CAMERA = np.diag([1.0, -1.0, -1.0])
# Packages whose assets the model xml files name as
# ``$PKG_ROOT/<package>/models/assets/...`` (published scenes; ``$PKG_ROOT`` stands for
# the directory that contains the package) or by their recorded absolute path.
ASSET_PACKAGES = ("robosuite", "robocasa")
AUTO_ASSET_ROOT = "auto"


def installed_package_directory(package: str) -> str:
    """Directory of an installed package, found without importing it."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(
            f"--asset-root auto: package {package!r} is not installed"
        )
    return str(Path(next(iter(spec.submodule_search_locations))).absolute())


def parse_asset_roots(values: list[str]) -> dict[str, str]:
    """Local package directories for the model's asset paths (``auto``, ``PKG=DIR``)."""
    roots: dict[str, str] = {}
    for value in values:
        if value == AUTO_ASSET_ROOT:
            roots |= {
                package: installed_package_directory(package)
                for package in ASSET_PACKAGES
            }
            continue
        package, separator, directory = value.partition("=")
        if not separator or package not in ASSET_PACKAGES:
            raise ValueError(
                f"--asset-root expects auto or PACKAGE=DIR, PACKAGE in "
                f"{sorted(ASSET_PACKAGES)}: {value!r}"
            )
        roots[package] = str(Path(directory).expanduser().absolute())
    return roots


def remap_asset_paths(model_xml: str, roots: dict[str, str]) -> str:
    """Point the asset paths of a model xml at local package directories.

    Any prefix before ``<package>/models/assets/`` is replaced by the package's
    directory: the placeholder ``$PKG_ROOT`` of the published scenes or a recorded
    absolute path.
    """
    for package, directory in roots.items():
        replacement = f'"{directory}/models/assets/'
        model_xml, count = re.subn(
            rf'"[^"]*/{package}/models/assets/',
            lambda _match, text=replacement: text,
            model_xml,
        )
        LOGGER.info("asset root %s: %d paths -> %s", package, count, directory)
    return model_xml


def load_episode(
    dataset_root: Path, episode_index: int
) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    """Return the model xml, per-frame simulator states and camera calibration."""
    episode_dir = dataset_root / "extras" / f"episode_{episode_index:06d}"
    with gzip.open(episode_dir / "model.xml.gz", "rt", encoding="utf-8") as stream:
        model_xml = stream.read()
    with np.load(episode_dir / "states.npz") as archive:
        states = np.asarray(archive["states"])
    with np.load(episode_dir / "camera_calibration.npz") as archive:
        calibration = {key: np.asarray(archive[key]) for key in archive.files}
    return model_xml, states, calibration


def add_calibrated_cameras(model_xml: str, calibration: dict[str, np.ndarray]) -> str:
    """Insert one fixed ``<camera>`` per calibrated scene camera into the world body.

    The calibration holds OpenCV-convention camera-to-world matrices and pinhole
    intrinsics at the raw 640x480 size; MuJoCo cameras look along -z with +y up, hence
    the ``diag(1, -1, -1)`` flip. ``fovy`` is the vertical field of view of the pinhole.
    """
    root = ET.fromstring(model_xml)
    worldbody = root.find("worldbody")
    assert worldbody is not None
    existing = {camera.get("name") for camera in root.iter("camera")}
    for key in sorted(calibration):
        name = key.removesuffix(".intrinsics")
        if not key.endswith(".intrinsics") or name in existing or name in MODEL_CAMERAS:
            continue
        intrinsics = calibration[key]
        to_world = calibration[f"{name}.camera_to_world"]
        rotation = to_world[:3, :3] @ OPENCV_TO_MUJOCO_CAMERA
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
        fovy = np.degrees(2.0 * np.arctan(intrinsics[1, 2] / intrinsics[1, 1]))
        ET.SubElement(
            worldbody,
            "camera",
            name=name,
            mode="fixed",
            pos=" ".join(f"{value:.9g}" for value in to_world[:3, 3]),
            quat=" ".join(f"{value:.9g}" for value in quaternion),
            fovy=f"{fovy:.9g}",
        )
    return ET.tostring(root, encoding="unicode")


def set_state(model: mujoco.MjModel, data: mujoco.MjData, state: np.ndarray) -> None:
    """Set time, qpos and qvel from a flattened state row ``[time, qpos, qvel]``."""
    expected = 1 + model.nq + model.nv
    if len(state) != expected:
        raise ValueError(f"state has {len(state)} values, model needs {expected}")
    data.time = state[0]
    data.qpos[:] = state[1 : 1 + model.nq]
    data.qvel[:] = state[1 + model.nq :]
    mujoco.mj_forward(model, data)


def make_scene_option() -> mujoco.MjvOption:
    """Hide geom group 0 (collision geoms), as the collection renderer did."""
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    return option


def render_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera: str,
    with_depth: bool,
    option: mujoco.MjvOption,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Render RGB (uint8, HxWx3) and optionally depth (float32 metres, 0 = no hit)."""
    renderer.update_scene(data, camera=camera, scene_option=option)
    rgb = renderer.render().copy()
    if not with_depth:
        return rgb, None
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    far = renderer.model.vis.map.zfar * renderer.model.stat.extent
    depth[depth >= far * FAR_MARGIN] = 0.0
    return rgb, depth


def depth_to_millimetres(depth: np.ndarray) -> np.ndarray:
    """Metres to uint16 millimetres (saturating at 65.535 m); 0 means no surface."""
    return np.clip(np.rint(depth * 1000.0), 0, np.iinfo(np.uint16).max).astype(
        np.uint16
    )


def parse_frames(spec: str, count: int) -> range:
    """Parse ``start:stop[:step]`` (stop exclusive; empty fields mean the defaults)."""
    parts = spec.split(":")
    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1]) if len(parts) > 1 and parts[1] else count
    step = int(parts[2]) if len(parts) > 2 and parts[2] else 1
    return range(start, min(stop, count), step)


def psnr(first: np.ndarray, second: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 images."""
    error = np.mean((first.astype(np.float64) - second.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10.0 * np.log10(255.0**2 / error))


def read_published_frames(
    dataset_root: Path, episode_index: int, frames: list[int]
) -> dict[int, np.ndarray]:
    """Decode the requested frames of an episode from the published front video."""
    import av

    info = json.loads((dataset_root / "meta/info.json").read_text())
    fps = info["fps"]
    episode_files = sorted(
        (dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet")
    )
    episodes = pd.concat([pd.read_parquet(path) for path in episode_files])
    row = episodes[episodes["episode_index"] == episode_index].iloc[0]
    prefix = f"videos/{PUBLISHED_VIDEO_KEY}/"
    chunk = int(row[prefix + "chunk_index"])
    file = int(row[prefix + "file_index"])
    video = dataset_root / (
        f"videos/{PUBLISHED_VIDEO_KEY}/chunk-{chunk:03d}/file-{file:03d}.mp4"
    )
    first = round(float(row[prefix + "from_timestamp"]) * fps)
    wanted = {first + frame: frame for frame in frames}
    found: dict[int, np.ndarray] = {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        target = (first + min(frames)) / fps
        container.seek(int(max(target - 2.0, 0.0) / stream.time_base), stream=stream)
        for decoded in container.decode(stream):
            index = round(float(decoded.pts * stream.time_base) * fps)
            if index in wanted:
                found[wanted[index]] = decoded.to_ndarray(format="rgb24")
            if len(found) == len(wanted) or index > max(wanted):
                break
    return found


def build_parser() -> argparse.ArgumentParser:
    """Command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("dataset_root", type=Path, help="<root>/<family>/<split>")
    parser.add_argument("episode_index", type=int)
    parser.add_argument("--camera", default=PUBLISHED_CAMERA)
    parser.add_argument("--width", type=int, default=PUBLISHED_SIZE[1])
    parser.add_argument("--height", type=int, default=PUBLISHED_SIZE[0])
    parser.add_argument("--frames", default="::", help="start:stop[:step]")
    parser.add_argument("--out", type=Path, help="Directory for PNG output")
    parser.add_argument("--rgb-png", action="store_true", help="Write RGB PNGs")
    parser.add_argument(
        "--depth-png", action="store_true", help="Write 16-bit depth PNGs (mm)"
    )
    parser.add_argument(
        "--asset-root",
        action="append",
        default=[],
        help="auto, or PACKAGE=DIR (robosuite, robocasa): model assets; repeatable",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="PSNR against the published video (front camera, 320x240)",
    )
    return parser


def main() -> None:
    """Replay the requested frames; write images, print timing and optional PSNR."""
    arguments = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root, index = arguments.dataset_root, arguments.episode_index
    model_xml, states, calibration = load_episode(root, index)
    model_xml = remap_asset_paths(model_xml, parse_asset_roots(arguments.asset_root))
    model = mujoco.MjModel.from_xml_string(
        add_calibrated_cameras(model_xml, calibration)
    )
    data = mujoco.MjData(model)
    # states has one more row than the video: row t is the state before action t.
    frames = parse_frames(arguments.frames, len(states) - 1)
    camera, width, height = arguments.camera, arguments.width, arguments.height
    if arguments.verify:
        camera, (height, width) = PUBLISHED_CAMERA, PUBLISHED_SIZE
    scale = model.stat.extent
    LOGGER.info(
        "episode %d: %d states, camera %s at %dx%d, znear %.4f m, zfar %.2f m",
        index,
        len(states),
        camera,
        width,
        height,
        model.vis.map.znear * scale,
        model.vis.map.zfar * scale,
    )
    renderer = mujoco.Renderer(model, height=height, width=width)
    option = make_scene_option()
    published = (
        read_published_frames(root, index, list(frames)) if arguments.verify else {}
    )
    if arguments.out:
        arguments.out.mkdir(parents=True, exist_ok=True)
    set_seconds = render_seconds = 0.0
    scores: list[float] = []
    for frame in frames:
        started = time.perf_counter()
        set_state(model, data, states[frame])
        set_seconds += time.perf_counter() - started
        started = time.perf_counter()
        rgb, depth = render_frame(renderer, data, camera, arguments.depth_png, option)
        render_seconds += time.perf_counter() - started
        if arguments.out and arguments.rgb_png:
            Image.fromarray(rgb).save(arguments.out / f"{camera}_{frame:06d}_rgb.png")
        if arguments.out and depth is not None:
            Image.fromarray(depth_to_millimetres(depth)).save(
                arguments.out / f"{camera}_{frame:06d}_depth.png"
            )
        if arguments.verify and frame in published:
            scores.append(psnr(rgb, published[frame]))
            LOGGER.info("frame %d: PSNR %.2f dB", frame, scores[-1])
    count = max(len(frames), 1)
    LOGGER.info(
        "per frame: set state %.1f ms, render %.1f ms (%s)",
        1000 * set_seconds / count,
        1000 * render_seconds / count,
        "RGB + depth" if arguments.depth_png else "RGB",
    )
    if scores:
        LOGGER.info(
            "PSNR over %d frames: mean %.2f dB, min %.2f dB",
            len(scores),
            np.mean(scores),
            np.min(scores),
        )


if __name__ == "__main__":
    main()
