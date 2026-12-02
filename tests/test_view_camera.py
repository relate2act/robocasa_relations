"""Camera conversions of the standalone MuJoCo viewer script."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "view_camera.py"
spec = importlib.util.spec_from_file_location("view_camera", SCRIPT)
view_camera = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view_camera)

ANGLE = np.pi / 2
FRAME = {
    "island_origin_world": [3.0, -2.0, 0.0],
    "island_rotation_world": [
        [np.cos(ANGLE), -np.sin(ANGLE), 0.0],
        [np.sin(ANGLE), np.cos(ANGLE), 0.0],
        [0.0, 0.0, 1.0],
    ],
    "robot_forward_sign_island_y": 1.0,
    "workspace_centre_island": [0.0, -0.3],
    "counter_top_z": 0.92,
}


def test_free_camera_round_trips_through_the_pose() -> None:
    lookat = np.array([0.5, -0.2, 0.9])
    position, _ = view_camera.free_camera_pose(lookat, 1.5, 123.0, -40.0)

    distance, azimuth, elevation = view_camera.free_camera_from_pose(position, lookat)

    assert (distance, azimuth, elevation) == pytest.approx((1.5, 123.0, -40.0))


def test_island_conversion_inverts_to_world() -> None:
    island = np.array([0.7, -0.3, 1.2])

    world = view_camera.to_world(FRAME, island)

    np.testing.assert_allclose(view_camera.to_island(FRAME, world), island, atol=1e-12)


def test_view_reports_pitch_azimuth_and_standoff_in_the_island_frame() -> None:
    # Camera straight ahead of the robot (island +y) looking back, 60 degrees down.
    lookat_island = np.array([0.0, -0.3, 0.92])
    lookat = view_camera.to_world(FRAME, lookat_island)
    horizontal_island = np.array([0.0, 1.0, 0.0])
    # The free camera looks from the camera toward the look-at point.
    direction_island = np.array([0.0, -np.cos(np.radians(60)), -np.sin(np.radians(60))])
    direction_world = np.asarray(FRAME["island_rotation_world"]) @ direction_island
    azimuth = np.degrees(np.arctan2(direction_world[1], direction_world[0]))

    view = view_camera.describe_view(FRAME, lookat, 1.0, azimuth, -60.0)

    assert view["pitch_deg"] == pytest.approx(60.0)
    assert view["azimuth_from_robot_forward_deg"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(
        view["position"], lookat_island - 1.0 * direction_island, atol=1e-9
    )
    assert horizontal_island[1] == 1.0


def test_azimuth_is_positive_toward_the_robot_right() -> None:
    lookat = view_camera.to_world(FRAME, np.array([0.0, 0.0, 0.9]))
    # Camera at island (+1, +1): ahead and to the right of a robot facing +y.
    camera_island = np.array([1.0, 1.0, 1.9])
    camera_world = view_camera.to_world(FRAME, camera_island)
    distance, azimuth, elevation = view_camera.free_camera_from_pose(
        camera_world, lookat
    )

    view = view_camera.describe_view(FRAME, lookat, distance, azimuth, elevation)

    assert view["azimuth_from_robot_forward_deg"] == pytest.approx(45.0)


def test_format_includes_probe_arguments_and_a_rig_placement() -> None:
    view = {
        "position_relative": np.array([0.85, 0.65, 1.15]),
        "lookat_relative": np.array([0.0, 0.0, 0.0]),
        "position": np.array([0.85, 0.35, 2.07]),
        "lookat": np.array([0.0, -0.3, 0.92]),
        "pitch_deg": 47.1,
        "azimuth_from_robot_forward_deg": 52.6,
        "standoff_m": 1.57,
    }

    text = view_camera.format_view(view, 33.6, "island_island_group")

    assert "--pos 0.85 0.35 2.07 --lookat 0.0 -0.3 0.92 --fovy 33.6" in text
    assert "position_right_ahead_up=(0.85, 0.65, 1.15)" in text
    placement = json.loads(text.split("camera_rig placement: ")[1].splitlines()[0])
    assert placement["position"] == [0.85, 0.35, 2.07]
    assert placement["fixture"] == "island_island_group"
