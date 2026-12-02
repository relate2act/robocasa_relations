"""Island-anchored camera definitions."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from robocasa_relations.camera_rig import (
    ISLANDS,
    REFERENCE_DEPTH_M,
    WRIST_CAMERA,
    build_camera_group,
)
from robocasa_relations.scene_config import CameraGroupConfig, SceneConfig

BUNDLED_SCENE = (
    Path(__file__).parents[1]
    / "src/robocasa_relations/scene_configs/1step_apple_in_basket_easy_scene.yaml"
)


def placement(group: dict, name: str) -> dict:
    return next(entry for entry in group["placements"] if entry["name"] == name)


def test_layout_48_reproduces_the_bundled_cameras() -> None:
    bundled_cameras = CameraGroupConfig.from_dict(
        yaml.safe_load(BUNDLED_SCENE.read_text())["cameras"]
    )

    group = CameraGroupConfig.from_dict(build_camera_group(48))

    assert group.placements[:3] == bundled_cameras.placements
    assert (group.width, group.height, group.depth) == (640, 480, True)


@pytest.mark.parametrize("layout_id", sorted(ISLANDS))
def test_group_parses_and_keeps_oracle_cameras_first(layout_id: int) -> None:
    config = CameraGroupConfig.from_dict(build_camera_group(layout_id))

    assert config.names == (
        "robot_left",
        "robot_right",
        "robot_and_counter",
        "side_low",
        WRIST_CAMERA,
    )
    assert {camera.fixture for camera in config.placements} == {
        ISLANDS[layout_id].fixture
    }


@pytest.mark.parametrize("layout_id", [12, 24, 48])
def test_front_camera_is_anchored_to_the_near_island_edge(layout_id: int) -> None:
    island = ISLANDS[layout_id]
    front = placement(build_camera_group(layout_id), "robot_and_counter")

    assert front["position"][1] == pytest.approx(island.depth_m / 2 + 0.45)
    shift = (island.depth_m - REFERENCE_DEPTH_M) / 2
    assert front["look_at"][1] == pytest.approx(-0.35 + shift)
    assert front["position"][2] == 1.27


def test_deeper_islands_move_the_front_camera_back() -> None:
    shallow = placement(build_camera_group(12), "robot_and_counter")
    deep = placement(build_camera_group(24), "robot_and_counter")

    assert deep["position"][1] - shallow["position"][1] == pytest.approx(
        (1.95 - 1.48) / 2
    )


def test_side_low_is_the_second_published_view_of_every_layout() -> None:
    from robocasa_relations.camera_rig import (
        SIDE_LOW_SPEC,
        USER_CAM_A_SPEC,
        WORKSPACE_CENTRES,
    )

    assert SIDE_LOW_SPEC is USER_CAM_A_SPEC
    right, ahead, up = SIDE_LOW_SPEC.position_right_ahead_up
    for layout_id in ISLANDS:
        side = placement(build_camera_group(layout_id), "side_low")
        centre = WORKSPACE_CENTRES[layout_id]
        left = layout_id in SIDE_LOW_SPEC.left_corner_layouts
        expected = [
            centre[0] + (-right if left else right),
            centre[1] + ahead,
            0.92 + up,
        ]

        assert side["position"] == pytest.approx(expected)
        assert side["fovy"] == SIDE_LOW_SPEC.fovy_deg


def test_side_low_is_front_left_only_where_the_front_right_is_in_a_wall() -> None:
    from robocasa_relations.camera_rig import SIDE_LOW_SPEC

    assert SIDE_LOW_SPEC.left_corner_layouts == (29,)


def test_side_low_override_is_one_spec_for_every_layout(monkeypatch) -> None:
    from robocasa_relations import camera_rig
    from robocasa_relations.camera_rig import WORKSPACE_CENTRES, SideLowSpec

    spec = SideLowSpec(
        position_right_ahead_up=(0.5, 0.4, 0.9),
        look_at_right_ahead_up=(0.0, 0.0, 0.0),
        fovy_deg=50.0,
    )
    monkeypatch.setattr(camera_rig, "SIDE_LOW_SPEC", spec)

    right = placement(build_camera_group(12), "side_low")
    left = placement(build_camera_group(29), "side_low")

    centre = WORKSPACE_CENTRES[12]
    assert right["position"] == pytest.approx([centre[0] + 0.5, centre[1] + 0.4, 1.82])
    assert right["fovy"] == 50.0
    centre = WORKSPACE_CENTRES[29]
    assert left["position"] == pytest.approx([centre[0] - 0.5, centre[1] + 0.4, 1.82])


def test_island_fixture_name_follows_the_layout() -> None:
    assert ISLANDS[48].fixture == "island_island_group_1"
    assert ISLANDS[12].fixture == "island_island_group"


@pytest.mark.parametrize(("layout_id", "style_id"), [(12, 3), (24, 57), (2, 41)])
def test_scene_config_takes_native_layout_style_and_island_cameras(
    layout_id: int, style_id: int
) -> None:
    data = yaml.safe_load(BUNDLED_SCENE.read_text())
    island = ISLANDS[layout_id].fixture
    data["scene"].update(layout_id=layout_id, style_id=style_id)
    data["robot"]["base_fixture"] = island
    data["workspace"]["fixture"] = island
    data["cameras"] = build_camera_group(layout_id)

    config = SceneConfig.from_dict(data)

    assert (config.layout_id, config.style_id) == (layout_id, style_id)
    assert config.cameras.names[-1] == WRIST_CAMERA


CENTRE = (0.1, 0.35)


@pytest.mark.parametrize("pitch", [55, 65])
def test_side_steep_has_the_requested_pitch_and_distance(pitch: int) -> None:
    from robocasa_relations.camera_rig import build_side_steep

    placement, _ = build_side_steep(CENTRE, "island_island_group", 1.0, pitch)
    offset = np.array(placement["position"]) - np.array(placement["look_at"])

    assert np.linalg.norm(offset) == pytest.approx(1.0)
    assert np.degrees(np.arcsin(offset[2])) == pytest.approx(pitch)
    assert offset[1] == pytest.approx(0.10)
    assert offset[0] > 0
    assert placement["name"] == f"side_steep_{pitch}"


def test_side_steep_matches_the_suggested_offsets() -> None:
    from robocasa_relations.camera_rig import build_side_steep

    placement, _ = build_side_steep(CENTRE, "island_island_group", 1.0, 55)
    offset = np.array(placement["position"]) - np.array(placement["look_at"])

    assert offset[0] == pytest.approx(0.565, abs=0.01)
    assert offset[2] == pytest.approx(0.82, abs=0.01)


def test_side_steep_fovy_is_the_smallest_with_a_five_percent_margin() -> None:
    from robocasa_relations.camera_rig import (
        STEEP_FIT_MARGIN,
        build_side_steep,
        region_fits,
        workspace_region_corners,
    )

    placement, fovy = build_side_steep(CENTRE, "island_island_group", 1.0, 65)
    position = np.array(placement["position"])
    look_at = np.array(placement["look_at"])
    corners = workspace_region_corners(CENTRE)

    assert region_fits(position, look_at, fovy, corners, STEEP_FIT_MARGIN)
    assert not region_fits(position, look_at, fovy - 0.3, corners, STEEP_FIT_MARGIN)


def test_side_steep_robot_forward_points_to_the_image_right() -> None:
    from scipy.spatial.transform import Rotation

    from robocasa_relations.camera_rig import build_side_steep
    from robocasa_relations.environments.kitchen.configured_kitchen import (
        _camera_quaternion,
    )

    placement, _ = build_side_steep(CENTRE, "island_island_group", 1.0, 55)
    quaternion = _camera_quaternion(
        np.array(placement["position"]), np.array(placement["look_at"])
    )
    image_right = Rotation.from_quat(np.array(quaternion)[[1, 2, 3, 0]]).as_matrix()[
        :, 0
    ]

    assert image_right[1] > 0.95


def test_corner_steep_reproduces_the_reference_position_at_47_degrees() -> None:
    from robocasa_relations.camera_rig import build_corner_steep

    placement, _ = build_corner_steep(CENTRE, "island_island_group", 1.0, 47.0)
    offset = np.array(placement["position"]) - np.array(placement["look_at"])

    np.testing.assert_allclose(offset, [0.85, 0.65, 1.15], atol=0.02)


def test_corner_steep_keeps_the_standoff_and_azimuth_when_steeper() -> None:
    from robocasa_relations.camera_rig import build_corner_steep

    placement, _ = build_corner_steep(CENTRE, "island_island_group", 1.0, 55.0)
    offset = np.array(placement["position"]) - np.array(placement["look_at"])

    assert np.linalg.norm(offset) == pytest.approx(1.5708, abs=1e-3)
    assert np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))) == pytest.approx(
        55
    )
    assert np.arctan2(offset[1], offset[0]) == pytest.approx(np.arctan2(0.65, 0.85))


def test_cameras_follow_the_base_offset() -> None:
    shifted = build_camera_group(24)
    centred = build_camera_group(12)

    assert placement(shifted, "robot_and_counter")["position"][0] == pytest.approx(
        -1.15
    )
    assert placement(shifted, "robot_left")["position"][0] == pytest.approx(-2.15)
    assert placement(shifted, "robot_right")["look_at"][0] == pytest.approx(-1.15)
    assert placement(centred, "robot_and_counter")["position"][0] == 0.0


def test_base_offsets_per_layout() -> None:
    offsets = {layout: island.base_offset_m for layout, island in ISLANDS.items()}

    assert offsets == {
        2: -0.98,
        4: 0.0,
        7: -0.85,
        12: 0.0,
        15: -0.88,
        24: 1.15,
        25: 0.0,
        29: -1.15,
        48: 0.0,
        56: 0.79,
    }


@pytest.mark.parametrize("azimuth", [0.0, 35.0])
@pytest.mark.parametrize("pitch", [60.0, 70.0])
def test_far_steep_puts_the_near_edge_at_the_top_and_fills_the_width(
    azimuth: float, pitch: float
) -> None:
    from robocasa_relations.camera_rig import (
        build_far_steep,
        project_to_image_plane,
        workspace_box_corners,
    )

    placement, fovy = build_far_steep(
        CENTRE, "island_island_group", 1.0, azimuth, pitch
    )
    position = np.array(placement["position"])
    look_at = np.array(placement["look_at"])
    projected = project_to_image_plane(
        position, look_at, workspace_box_corners(CENTRE, 1.0)
    )
    tan_vertical = np.tan(np.radians(fovy) / 2)

    assert np.abs(projected[:, 0]).max() == pytest.approx(4 / 3 * tan_vertical)
    near_middle = (projected[0] + projected[1]) / 2
    assert near_middle[1] == pytest.approx(tan_vertical, rel=1e-3)
    if azimuth == 0.0:
        # Straight on, the far edge is below the near edge; at an azimuth the skewed
        # box's far corner can reach above the top edge.
        assert projected[2:, 1].max() < tan_vertical
    assert position[1] > look_at[1]
    assert np.degrees(
        np.arcsin((position[2] - look_at[2]) / np.linalg.norm(position - look_at))
    ) == pytest.approx(pitch)


def test_far_steep_azimuth_moves_the_camera_toward_the_robot_right() -> None:
    from robocasa_relations.camera_rig import build_far_steep

    straight, _ = build_far_steep(CENTRE, "island_island_group", 1.0, 0.0, 60.0)
    angled, _ = build_far_steep(CENTRE, "island_island_group", 1.0, 35.0, 60.0)

    assert straight["position"][0] == pytest.approx(straight["look_at"][0])
    assert angled["position"][0] > angled["look_at"][0]


@pytest.mark.parametrize("height", [1.15, 0.9, 0.7, 0.55])
def test_corner_height_keeps_the_standoff_and_fills_the_width_with_margin(
    height: float,
) -> None:
    from robocasa_relations.camera_rig import (
        build_corner_height,
        project_to_image_plane,
        workspace_box_corners,
    )

    placement, fovy = build_corner_height(CENTRE, "island_island_group", 1.0, height)
    position = np.array(placement["position"])
    look_at = np.array(placement["look_at"])
    offset = position - look_at
    projected = project_to_image_plane(
        position, look_at, workspace_box_corners(CENTRE, 1.0)
    )

    assert np.hypot(offset[0], offset[1]) == pytest.approx(np.hypot(0.85, 0.65))
    assert offset[2] == pytest.approx(height)
    assert 1.05 * np.abs(projected[:, 0]).max() == pytest.approx(
        4 / 3 * np.tan(np.radians(fovy) / 2)
    )


def test_corner_height_pitch_falls_as_the_camera_comes_down() -> None:
    from robocasa_relations.camera_rig import build_corner_height

    pitches = []
    for height in (1.15, 0.9, 0.7, 0.55):
        placement, _ = build_corner_height(CENTRE, "island_island_group", 1.0, height)
        offset = np.array(placement["position"]) - np.array(placement["look_at"])
        pitches.append(np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset))))

    assert pitches == sorted(pitches, reverse=True)
    assert pitches[0] == pytest.approx(47.1, abs=0.2)


def test_box_fraction_is_one_when_everything_fits_and_falls_when_cropped() -> None:
    from robocasa_relations.camera_rig import (
        box_fraction_in_frame,
        box_with_object_margin,
        build_side_low_steep,
    )

    corners = box_with_object_margin(CENTRE, 1.0)
    placement, fovy = build_side_low_steep(CENTRE, "island_island_group", 1.0, 60, 1.0)
    position = np.array(placement["position"])
    look_at = np.array(placement["look_at"])

    assert box_fraction_in_frame(position, look_at, fovy, corners) == pytest.approx(1.0)
    assert box_fraction_in_frame(position, look_at, fovy * 0.5, corners) < 0.8


@pytest.mark.parametrize(("pitch", "height"), [(60, 0.8), (70, 1.0)])
def test_low_steep_geometry(pitch: int, height: float) -> None:
    from robocasa_relations.camera_rig import build_side_low_steep

    placement, fovy = build_side_low_steep(
        CENTRE, "island_island_group", 1.0, pitch, height
    )
    offset = np.array(placement["position"]) - np.array(placement["look_at"])

    assert offset[2] == pytest.approx(height)
    assert np.hypot(offset[0], offset[1]) == pytest.approx(
        height / np.tan(np.radians(pitch))
    )
    assert np.arctan2(offset[0], offset[1]) == pytest.approx(np.arctan2(0.85, 0.65))
    assert fovy <= 75.0


def test_low_steep_caps_the_fovy_and_accepts_a_fixed_one() -> None:
    from robocasa_relations.camera_rig import build_side_low_steep

    _, capped = build_side_low_steep(CENTRE, "island_island_group", 1.0, 70, 0.8)
    placement, fixed = build_side_low_steep(
        CENTRE, "island_island_group", 1.0, 65, 0.9, fixed_fovy_deg=48.0
    )

    assert capped == pytest.approx(75.0)
    assert fixed == 48.0 and placement["name"] == "low_p65_h90_f48"


@pytest.fixture
def fitted_side_low(monkeypatch) -> None:
    """Use the fitted (not hand-tuned) side_low spec, whose lens follows the range."""
    from robocasa_relations import camera_rig

    monkeypatch.setattr(camera_rig, "SIDE_LOW_SPEC", camera_rig.SideLowSpec())


def test_side_low_lens_follows_the_lateral_half_range(fitted_side_low) -> None:
    default = placement(build_camera_group(12), "side_low")
    same = placement(build_camera_group(12, lateral_half_range=0.5), "side_low")
    narrower = placement(build_camera_group(12, lateral_half_range=0.35), "side_low")

    assert same == default
    assert narrower["fovy"] < default["fovy"]
    assert narrower["position"] == default["position"]


def test_wider_range_widens_the_lens_up_to_the_cap(fitted_side_low) -> None:
    wide = placement(build_camera_group(12, lateral_half_range=0.8), "side_low")

    assert wide["fovy"] == pytest.approx(75.0)
