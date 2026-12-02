"""Fly around an exported kitchen in MuJoCo's viewer and read the camera in our frame.

Depends only on ``mujoco`` and ``numpy`` (Python 3.10 or newer). Loads ``layout<N>.mjb``
with ``layout<N>_state.npz`` (initial qpos/qvel) and ``layout<N>_frame.json`` (or
``scene_frame.json``) from the same folder, opens the interactive viewer, and once per
second prints the free camera in the island frame: position, look-at, pitch, azimuth
from the robot's forward axis (positive toward the robot's right), standoff and fovy,
plus the numbers ready for the camera probe and for a camera_rig placement.

Island frame: x along the island's long axis, y across it (the robot stands at the -y
edge facing +y), z up; the counter top is z = 0.92. The free camera has no roll, as
with our default cameras. Set the field of view with ``--fovy`` (the free camera uses
the model's global fovy). On macOS run it with ``mjpython`` instead of ``python``.

    python view_camera.py layout12.mjb --fovy 43 --start far_steep_0
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np

DEFAULT_FOVY_DEG = 45.0
PRINT_INTERVAL_S = 1.0


def load_frame(model_path: Path, frame_path: Path | None) -> dict:
    """Read the island frame file next to the model."""
    candidates = [frame_path] if frame_path else []
    stem = model_path.name.split(".")[0]
    candidates += [
        model_path.with_name(f"{stem}_frame.json"),
        model_path.with_name("scene_frame.json"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return json.loads(candidate.read_text())
    raise FileNotFoundError(f"no frame json next to {model_path}")


def load_model(model_path: Path) -> mujoco.MjModel:
    """Load a compiled model, decompressing ``.mjb.gz`` to a temporary file first."""
    if model_path.suffix != ".gz":
        return mujoco.MjModel.from_binary_path(str(model_path))
    with tempfile.NamedTemporaryFile(suffix=".mjb") as temporary:
        with gzip.open(model_path, "rb") as source:
            shutil.copyfileobj(source, temporary)
        temporary.flush()
        return mujoco.MjModel.from_binary_path(temporary.name)


def free_camera_pose(
    lookat: np.ndarray, distance: float, azimuth_deg: float, elevation_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Camera position and unit viewing direction of MuJoCo's free camera."""
    azimuth, elevation = np.radians(azimuth_deg), np.radians(elevation_deg)
    forward = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    return lookat - distance * forward, forward


def free_camera_from_pose(
    position: np.ndarray, lookat: np.ndarray
) -> tuple[float, float, float]:
    """Return (distance, azimuth_deg, elevation_deg) of a free camera for two points."""
    offset = lookat - position
    distance = float(np.linalg.norm(offset))
    forward = offset / distance
    return (
        distance,
        float(np.degrees(np.arctan2(forward[1], forward[0]))),
        float(np.degrees(np.arcsin(forward[2]))),
    )


def to_island(frame: dict, world: np.ndarray) -> np.ndarray:
    """World point to island coordinates."""
    rotation = np.asarray(frame["island_rotation_world"])
    return rotation.T @ (np.asarray(world) - np.asarray(frame["island_origin_world"]))


def to_world(frame: dict, island: np.ndarray) -> np.ndarray:
    """Island point to world coordinates."""
    rotation = np.asarray(frame["island_rotation_world"])
    return np.asarray(frame["island_origin_world"]) + rotation @ np.asarray(island)


def describe_view(
    frame: dict,
    lookat: np.ndarray,
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
) -> dict:
    """The camera in island coordinates and in our conventions."""
    position, _ = free_camera_pose(lookat, distance, azimuth_deg, elevation_deg)
    position_island = to_island(frame, position)
    lookat_island = to_island(frame, lookat)
    sign = frame["robot_forward_sign_island_y"]
    horizontal = (position_island - lookat_island)[:2]
    forward_axis, right_axis = np.array([0.0, sign]), np.array([sign, 0.0])
    centre = np.asarray(frame["workspace_centre_island"], dtype=float)

    def relative(point: np.ndarray) -> list[float]:
        # right, ahead, up above the counter, for the front-right orientation
        offset = point[:2] - centre
        return [
            float(offset @ right_axis),
            float(offset @ forward_axis),
            float(point[2] - frame["counter_top_z"]),
        ]

    return {
        "position_relative": relative(position_island),
        "lookat_relative": relative(lookat_island),
        "position": position_island,
        "lookat": lookat_island,
        "pitch_deg": -elevation_deg,
        "azimuth_from_robot_forward_deg": float(
            np.degrees(np.arctan2(horizontal @ right_axis, horizontal @ forward_axis))
        ),
        "standoff_m": distance,
    }


def format_view(view: dict, fovy: float, fixture: str) -> str:
    """Printable lines: the view, the probe arguments and a camera_rig placement."""
    position = np.round(view["position"], 3).tolist()
    lookat = np.round(view["lookat"], 3).tolist()
    placement = {
        "name": "second",
        "fixture": fixture,
        "position": position,
        "look_at": lookat,
        "fovy": round(fovy, 2),
        "roll": 0.0,
    }
    relative_position = np.round(view["position_relative"], 3).tolist()
    relative_lookat = np.round(view["lookat_relative"], 3).tolist()
    return (
        f"island pos {position} lookat {lookat} | pitch {view['pitch_deg']:.1f} deg, "
        f"azimuth {view['azimuth_from_robot_forward_deg']:.1f} deg from robot forward "
        f"(+ toward its right), standoff {view['standoff_m']:.2f} m, fovy {fovy:.1f}\n"
        f"  probe: --pos {position[0]} {position[1]} {position[2]} "
        f"--lookat {lookat[0]} {lookat[1]} {lookat[2]} --fovy {fovy:.1f}\n"
        f"  camera_rig placement: {json.dumps(placement)}\n"
        f"  SideLowSpec override (workspace-relative right/ahead/up): "
        f"position_right_ahead_up={tuple(relative_position)}, "
        f"look_at_right_ahead_up={tuple(relative_lookat)}, fovy_deg={fovy:.2f}"
    )


def main() -> None:
    """Open the viewer and print the camera once per second."""
    import mujoco.viewer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--fovy", type=float)
    parser.add_argument(
        "--start", help="Candidate name from the frame file to start at"
    )
    arguments = parser.parse_args()

    frame = load_frame(arguments.model, arguments.frame)
    fixture = frame.get("island_fixture", "island_island_group")
    model = load_model(arguments.model)
    data = mujoco.MjData(model)
    stem = arguments.model.name.split(".")[0]
    state_path = arguments.state or arguments.model.with_name(f"{stem}_state.npz")
    state = np.load(state_path)
    data.qpos[:] = state["qpos"]
    data.qvel[:] = state["qvel"]
    mujoco.mj_forward(model, data)

    start = frame["candidates"].get(arguments.start) if arguments.start else None
    fovy = arguments.fovy or (start["fovy"] if start else DEFAULT_FOVY_DEG)
    model.vis.global_.fovy = fovy

    base = np.round(to_island(frame, frame["robot_base_world"]), 3).tolist()
    corners = np.round(frame["box_corners_island"], 3).tolist()
    print(f"robot base (island): {base}")
    print(f"placement box corners (island): {corners}")
    print("candidate presets (use --start NAME):", ", ".join(frame["candidates"]))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        camera = viewer.cam
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        if start:
            position = np.asarray(start["position_world"])
            lookat = np.asarray(start["lookat_world"])
        else:
            lookat = to_world(
                frame,
                np.append(frame["workspace_centre_island"], frame["counter_top_z"]),
            )
            position = to_world(
                frame,
                np.append(frame["workspace_centre_island"], 0.0) + [0.0, 1.0, 1.8],
            )
        distance, azimuth, elevation = free_camera_from_pose(position, lookat)
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        last = None
        while viewer.is_running():
            viewer.sync()
            now = time.time()
            if last is None or now - last >= PRINT_INTERVAL_S:
                last = now
                view = describe_view(
                    frame,
                    np.array(camera.lookat),
                    float(camera.distance),
                    float(camera.azimuth),
                    float(camera.elevation),
                )
                print(
                    format_view(view, float(model.vis.global_.fovy), fixture),
                    flush=True,
                )
            time.sleep(0.02)


if __name__ == "__main__":
    main()
