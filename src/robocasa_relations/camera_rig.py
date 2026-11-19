"""Camera definitions for every scene, anchored to the kitchen island.

Every scene defines the same five cameras. The first three (``robot_left``,
``robot_right`` and ``robot_and_counter``) feed the oracle's object detection. The
front camera ``robot_and_counter`` is the published view;
``side_low`` (a low, steep camera at the robot's front corner, aimed at the placement
box) and the robot's wrist camera are only reproduced by replay. Positions are in the
island fixture frame (+y points from the island centre away from the robot: the robot
stands at the -y edge facing +y, and the front camera sits across the island looking
back at it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ISLAND_FIXTURE_ONE = "island_island_group"
ISLAND_FIXTURE_TWO = "island_island_group_1"
REFERENCE_DEPTH_M = 1.46
FRONT_EDGE_OFFSET_M = 0.45
FRONT_HEIGHT_M = 1.27
FRONT_LOOK_AT_Y_M = -0.35
FRONT_LOOK_AT_Z_M = 0.58
FRONT_FOVY_DEG = 36.0
WRIST_CAMERA = "robot0_eye_in_hand"
WORKSPACE_LATERAL_HALF_M = 0.5


@dataclass(frozen=True)
class IslandGeometry:
    """Island fixture name and footprint in the fixture frame."""

    fixture: str
    length_m: float
    depth_m: float
    base_offset_m: float = 0.0


ISLANDS: dict[int, IslandGeometry] = {
    2: IslandGeometry(ISLAND_FIXTURE_ONE, 2.75, 1.40, base_offset_m=-0.98),
    4: IslandGeometry(ISLAND_FIXTURE_ONE, 2.45, 1.60),
    7: IslandGeometry(ISLAND_FIXTURE_ONE, 2.50, 1.55, base_offset_m=-0.85),
    12: IslandGeometry(ISLAND_FIXTURE_ONE, 3.75, 1.48),
    15: IslandGeometry(ISLAND_FIXTURE_ONE, 2.56, 1.47, base_offset_m=-0.88),
    24: IslandGeometry(ISLAND_FIXTURE_TWO, 3.80, 1.95, base_offset_m=1.15),
    25: IslandGeometry(ISLAND_FIXTURE_TWO, 3.35, 1.40),
    29: IslandGeometry(ISLAND_FIXTURE_ONE, 3.65, 1.80, base_offset_m=-1.15),
    48: IslandGeometry(ISLAND_FIXTURE_TWO, 3.29, REFERENCE_DEPTH_M),
    56: IslandGeometry(ISLAND_FIXTURE_TWO, 2.62, 1.60, base_offset_m=0.79),
}


ROBOT_FORWARD_SIGN = 1.0
# Workspace centre in the island frame at the configured base offsets, measured with
# ``render_layout_views.workspace_from_env`` (a test checks it against the simulator).
WORKSPACE_CENTRES: dict[int, tuple[float, float]] = {
    2: (0.980, -0.266),
    4: (0.000, -0.366),
    7: (0.850, -0.341),
    12: (0.000, -0.304),
    15: (0.880, -0.301),
    24: (-1.150, -0.541),
    25: (0.000, -0.266),
    29: (1.150, -0.466),
    48: (0.000, -0.298),
    56: (-0.790, -0.369),
}


@dataclass(frozen=True)
class SideLowSpec:
    """Fit parameters of the ``side_low`` camera, shared by every layout.

    The default is the low, steep corner camera: ``pitch_deg`` below horizontal at
    ``height_m`` above the counter, at the robot's front corner, looking at the centre
    of the placement box, with the field of view fitted to the whole box. To use a
    hand-tuned view instead (for example from ``scripts/view_camera.py``, which prints
    the workspace-relative numbers), set all three override fields. They are relative to
    the workspace centre in the robot's axes (right, ahead, up above the counter top),
    for the front-right corner; the front-left mirror flips ``right``. One spec serves
    all layouts.
    """

    pitch_deg: float = 70.0
    height_m: float = 1.0
    position_right_ahead_up: tuple[float, float, float] | None = None
    look_at_right_ahead_up: tuple[float, float, float] | None = None
    fovy_deg: float | None = None
    left_corner_layouts: tuple[int, ...] = (29,)


# The user's hand-tuned views (viewer, layout 12, island frame), relative to the
# layout-12 workspace centre (0.000, -0.304). The look-at is the viewer's orbit centre,
# below the counter; only the viewing direction matters. user_cam_a is the default
# (user decision 2026-10-28: box fraction 0.94, fovy 45). user_cam_c was considered
# and dropped: it crops 35 % of the box without making objects materially larger at
# 320x240.
# user_cam_a: position (1.164, -0.654, 1.359), orbit centre (0.002, -0.299, 0.412),
# fovy 45.
USER_CAM_A_SPEC = SideLowSpec(
    position_right_ahead_up=(1.164, -0.350, 0.439),
    look_at_right_ahead_up=(0.002, 0.005, -0.508),
    fovy_deg=45.0,
    left_corner_layouts=(29,),
)
# user_cam_b: position (1.082, -0.831, 1.216), orbit centre (0.015, -0.273, 0.321),
# fovy 45.
USER_CAM_B_SPEC = SideLowSpec(
    position_right_ahead_up=(1.082, -0.527, 0.296),
    look_at_right_ahead_up=(0.015, 0.031, -0.599),
    fovy_deg=45.0,
    left_corner_layouts=(29,),
)
# user_cam_c: position (1.130, -0.551, 1.230), orbit centre (0.013, -0.282, 0.265),
# fovy 45.
USER_CAM_C_SPEC = SideLowSpec(
    position_right_ahead_up=(1.130, -0.247, 0.310),
    look_at_right_ahead_up=(0.013, 0.022, -0.655),
    fovy_deg=45.0,
    left_corner_layouts=(29,),
)
SIDE_LOW_SPEC = USER_CAM_A_SPEC
SIDE_LOW_SPECS = {
    "default": SIDE_LOW_SPEC,
    "user_a": USER_CAM_A_SPEC,
    "user_b": USER_CAM_B_SPEC,
    "user_c": USER_CAM_C_SPEC,
}


def side_low_placement(
    layout_id: int,
    lateral_half_range: float = WORKSPACE_LATERAL_HALF_M,
    spec: SideLowSpec | None = None,
    side: float | None = None,
    name: str = "side_low",
) -> dict[str, Any]:
    """The ``side_low`` camera placement of one layout.

    The fitted field of view follows ``lateral_half_range``: a narrower workspace
    tightens the lens.
    """
    island = ISLANDS[layout_id]
    centre = WORKSPACE_CENTRES[layout_id]
    spec = spec or SIDE_LOW_SPEC
    if side is None:
        side = -1.0 if layout_id in spec.left_corner_layouts else 1.0
    overrides = (
        spec.position_right_ahead_up,
        spec.look_at_right_ahead_up,
        spec.fovy_deg,
    )
    if all(value is not None for value in overrides):
        right, ahead, up = spec.position_right_ahead_up
        look_right, look_ahead, look_up = spec.look_at_right_ahead_up

        def to_island(right_m: float, ahead_m: float, up_m: float) -> tuple[float, ...]:
            return (
                centre[0] + ROBOT_FORWARD_SIGN * side * right_m,
                centre[1] + ROBOT_FORWARD_SIGN * ahead_m,
                COUNTER_TOP_Z_M + up_m,
            )

        return _placement(
            name,
            island.fixture,
            to_island(right, ahead, up),
            to_island(look_right, look_ahead, look_up),
            fovy=spec.fovy_deg,
        )
    placement, _ = build_side_low_steep(
        centre,
        island.fixture,
        ROBOT_FORWARD_SIGN,
        spec.pitch_deg,
        spec.height_m,
        side=side,
        name=name,
        lateral_half_range=lateral_half_range,
    )
    return placement


def build_camera_group(
    layout_id: int,
    *,
    width: int = 640,
    height: int = 480,
    depth: bool = True,
    lateral_half_range: float = WORKSPACE_LATERAL_HALF_M,
    side_low_spec: SideLowSpec | None = None,
) -> dict[str, Any]:
    """Return the scene-config ``cameras`` block for one island layout.

    Args:
        layout_id: RoboCasa layout id with an entry in :data:`ISLANDS`.
        width: Render width in pixels, shared by all cameras.
        height: Render height in pixels, shared by all cameras.
        depth: Whether the simulator renders depth (the oracle needs it).
        lateral_half_range: Workspace lateral half range, which fits ``side_low``.
        side_low_spec: Fit parameters of ``side_low`` (default ``SIDE_LOW_SPEC``).

    Returns:
        A mapping accepted by ``CameraGroupConfig.from_dict``.
    """
    island = ISLANDS[layout_id]
    front_shift = (island.depth_m - REFERENCE_DEPTH_M) / 2
    # Robot-left is island -x (the robot faces +y), so the cameras move with the base.
    lateral = -island.base_offset_m
    return {
        "width": width,
        "height": height,
        "depth": depth,
        "placements": [
            _placement(
                "robot_left",
                island.fixture,
                (lateral - 1.0, -0.12, 0.98),
                (lateral, -0.05, 0.55),
                fovy=38.0,
                roll=-7.0,
            ),
            _placement(
                "robot_right",
                island.fixture,
                (lateral + 1.0, -0.12, 0.98),
                (lateral, -0.05, 0.55),
                fovy=38.0,
                roll=7.0,
            ),
            _placement(
                "robot_and_counter",
                island.fixture,
                (
                    lateral,
                    island.depth_m / 2 + FRONT_EDGE_OFFSET_M,
                    FRONT_HEIGHT_M,
                ),
                (lateral, FRONT_LOOK_AT_Y_M + front_shift, FRONT_LOOK_AT_Z_M),
                fovy=FRONT_FOVY_DEG,
            ),
            side_low_placement(layout_id, lateral_half_range, side_low_spec),
        ],
        "robot_cameras": [WRIST_CAMERA],
    }


def _placement(
    name: str,
    fixture: str,
    position: tuple[float, float, float],
    look_at: tuple[float, float, float],
    *,
    fovy: float,
    roll: float = 0.0,
) -> dict[str, Any]:
    return {
        "name": name,
        "fixture": fixture,
        "position": list(position),
        "look_at": list(look_at),
        "fovy": fovy,
        "roll": roll,
    }


# Workspace-anchored candidate cameras (island frame: robot forward = +y, lateral = x).
# The placement region is the robot-local workspace (forward 0.38 to 0.7874 m, lateral
# +-0.5 m) grown by the object half extent.
COUNTER_TOP_Z_M = 0.92
WORKSPACE_FORWARD_RANGE_M = (0.38, 0.7874)
OBJECT_HALF_EXTENT_M = 0.1
OBJECT_HEIGHT_M = 0.2
FIT_MARGIN = 1.1
IMAGE_ASPECT = 4 / 3
STEEP_DISTANCE_M = 1.0
STEEP_FORWARD_OFFSET_M = 0.10
STEEP_FIT_MARGIN = 1.05
MAX_FOVY_DEG = 120.0


def workspace_region_corners(centre_xy: tuple[float, float]) -> np.ndarray:
    """Return the 8 corners of the placement region in the island frame."""
    forward_half = (
        WORKSPACE_FORWARD_RANGE_M[1] - WORKSPACE_FORWARD_RANGE_M[0]
    ) / 2 + OBJECT_HALF_EXTENT_M
    lateral_half = WORKSPACE_LATERAL_HALF_M + OBJECT_HALF_EXTENT_M
    return np.array(
        [
            (centre_xy[0] + sx * lateral_half, centre_xy[1] + sy * forward_half, z)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (COUNTER_TOP_Z_M, COUNTER_TOP_Z_M + OBJECT_HEIGHT_M)
        ]
    )


def region_fits(
    position: np.ndarray,
    look_at: np.ndarray,
    fovy_deg: float,
    corners: np.ndarray,
    margin: float = FIT_MARGIN,
) -> bool:
    """Whether every corner is inside the 4:3 frame with the given margin factor."""
    forward = look_at - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = corners - position
    depth = relative @ forward
    if np.any(depth <= 0):
        return False
    tan_vertical = np.tan(np.radians(fovy_deg) / 2)
    tan_horizontal = IMAGE_ASPECT * tan_vertical
    return bool(
        np.all(np.abs(relative @ right / depth) * margin <= tan_horizontal)
        and np.all(np.abs(relative @ up / depth) * margin <= tan_vertical)
    )


def fit_fovy(
    position: np.ndarray,
    look_at: np.ndarray,
    corners: np.ndarray,
    margin: float = FIT_MARGIN,
) -> float:
    """Smallest vertical field of view (degrees) showing every corner with margin."""
    low, high = 5.0, MAX_FOVY_DEG
    for _ in range(40):
        middle = (low + high) / 2
        if region_fits(position, look_at, middle, corners, margin):
            high = middle
        else:
            low = middle
    return float(high)


def build_side_steep(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    pitch_deg: float,
) -> tuple[dict[str, Any], float]:
    """Close, high camera beside the workspace, pitched steeply down.

    The camera is on the +x side of the island at the workspace centre, slightly
    ahead of it along the robot's forward axis, and looks at the centre of the
    placement region from ``STEEP_DISTANCE_M`` away at ``pitch_deg`` below
    horizontal. With the default roll the robot's forward axis points to the image
    right when ``forward_sign`` is +1 (the robot base is at the left edge). The field
    of view is the smallest one that shows the placement region with a 5 % margin.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    pitch = np.radians(pitch_deg)
    horizontal = STEEP_DISTANCE_M * np.cos(pitch)
    lateral = np.sqrt(horizontal**2 - STEEP_FORWARD_OFFSET_M**2)
    position = np.array(
        [
            centre_xy[0] + lateral,
            centre_xy[1] + forward_sign * STEEP_FORWARD_OFFSET_M,
            COUNTER_TOP_Z_M + STEEP_DISTANCE_M * np.sin(pitch),
        ]
    )
    look_at = np.array([centre_xy[0], centre_xy[1], COUNTER_TOP_Z_M])
    fovy = fit_fovy(
        position, look_at, workspace_region_corners(centre_xy), STEEP_FIT_MARGIN
    )
    placement = _placement(
        f"side_steep_{round(pitch_deg)}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy


def build_front_steep(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    pitch_deg: float,
) -> tuple[dict[str, Any], float]:
    """Close, high camera across the workspace from the robot, pitched steeply down.

    The camera is ahead of the workspace along the robot's forward axis, over the
    island, and looks back at the placement-region centre from ``STEEP_DISTANCE_M``
    away at ``pitch_deg`` below horizontal. The robot base is at the top edge of the
    image, the nearest island edge at the bottom, and the robot's left is the image
    right. The field of view is the smallest that shows the region with a 5 % margin.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    pitch = np.radians(pitch_deg)
    position = np.array(
        [
            centre_xy[0],
            centre_xy[1] + forward_sign * STEEP_DISTANCE_M * np.cos(pitch),
            COUNTER_TOP_Z_M + STEEP_DISTANCE_M * np.sin(pitch),
        ]
    )
    look_at = np.array([centre_xy[0], centre_xy[1], COUNTER_TOP_Z_M])
    fovy = fit_fovy(
        position, look_at, workspace_region_corners(centre_xy), STEEP_FIT_MARGIN
    )
    placement = _placement(
        f"front_steep_{round(pitch_deg)}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy


CORNER_OFFSET_M = (0.85, 0.65)
CORNER_HEIGHT_M = 1.15


def build_corner_steep(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    pitch_deg: float,
) -> tuple[dict[str, Any], float]:
    """Camera at the workspace's front-right corner, pitched down at ``pitch_deg``.

    The standoff equals that of the reference position (0.85 m to the robot's right,
    0.65 m ahead, 1.15 m up), and the azimuth is kept, so ``pitch_deg`` of about 47
    reproduces it exactly; steeper pitches move the camera inward. With the default
    roll the robot base is at the top left of the image. The field of view is the
    smallest that shows the placement region with a 5 % margin.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    standoff = float(np.linalg.norm([*CORNER_OFFSET_M, CORNER_HEIGHT_M]))
    azimuth = np.arctan2(CORNER_OFFSET_M[1], CORNER_OFFSET_M[0])
    pitch = np.radians(pitch_deg)
    horizontal = standoff * np.cos(pitch)
    position = np.array(
        [
            centre_xy[0] + forward_sign * horizontal * np.cos(azimuth),
            centre_xy[1] + forward_sign * horizontal * np.sin(azimuth),
            COUNTER_TOP_Z_M + standoff * np.sin(pitch),
        ]
    )
    look_at = np.array([centre_xy[0], centre_xy[1], COUNTER_TOP_Z_M])
    fovy = fit_fovy(
        position, look_at, workspace_region_corners(centre_xy), STEEP_FIT_MARGIN
    )
    placement = _placement(
        f"corner_steep_{round(pitch_deg)}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy


OBJECT_MARGIN_M = 0.08
FAR_STEEP_DISTANCE_M = 1.0
FAR_STEEP_AIM_FORWARD_RANGE_M = (0.2, 3.0)


def workspace_box_corners(
    centre_xy: tuple[float, float],
    forward_sign: float,
    lateral_half_range: float = WORKSPACE_LATERAL_HALF_M,
) -> np.ndarray:
    """Corners of the placement box on the counter top, in the island frame.

    The box spans the lateral range plus the object half extent (0.08 m each side) and
    the robot-local forward range 0.38 to 0.7874 m. Order: near-left, near-right,
    far-right, far-left (robot's left is island -x when the robot faces +y).
    """
    base_y = centre_xy[1] - forward_sign * sum(WORKSPACE_FORWARD_RANGE_M) / 2
    near = base_y + forward_sign * WORKSPACE_FORWARD_RANGE_M[0]
    far = base_y + forward_sign * WORKSPACE_FORWARD_RANGE_M[1]
    half_width = lateral_half_range + OBJECT_MARGIN_M
    left = centre_xy[0] - forward_sign * half_width
    right = centre_xy[0] + forward_sign * half_width
    return np.array(
        [
            (left, near, COUNTER_TOP_Z_M),
            (right, near, COUNTER_TOP_Z_M),
            (right, far, COUNTER_TOP_Z_M),
            (left, far, COUNTER_TOP_Z_M),
        ]
    )


def project_to_image_plane(
    position: np.ndarray, look_at: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Return (x / depth, y / depth) of world points for a camera with default roll.

    x is positive to the image right and y is positive up, so the image edges are at
    +-tan(fovy / 2) * (aspect, 1).
    """
    forward = look_at - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = points - position
    depth = relative @ forward
    return np.stack((relative @ right / depth, relative @ up / depth), axis=1)


def _far_steep_pose(
    aim_forward_m: float,
    centre_xy: tuple[float, float],
    forward_sign: float,
    azimuth_deg: float,
    pitch_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    base_y = centre_xy[1] - forward_sign * sum(WORKSPACE_FORWARD_RANGE_M) / 2
    look_at = np.array(
        [centre_xy[0], base_y + forward_sign * aim_forward_m, COUNTER_TOP_Z_M]
    )
    azimuth, pitch = np.radians(azimuth_deg), np.radians(pitch_deg)
    # Ahead of the robot (island forward_sign * y) rotated toward its right (island
    # forward_sign * x).
    horizontal = np.array(
        [forward_sign * np.sin(azimuth), forward_sign * np.cos(azimuth)]
    )
    position = np.array(
        [
            look_at[0] + FAR_STEEP_DISTANCE_M * np.cos(pitch) * horizontal[0],
            look_at[1] + FAR_STEEP_DISTANCE_M * np.cos(pitch) * horizontal[1],
            COUNTER_TOP_Z_M + FAR_STEEP_DISTANCE_M * np.sin(pitch),
        ]
    )
    return position, look_at


def _far_steep_fit(
    aim_forward_m: float,
    centre_xy: tuple[float, float],
    forward_sign: float,
    azimuth_deg: float,
    pitch_deg: float,
) -> tuple[float, float]:
    """Return (vertical tan, top-edge residual) for one aim point."""
    position, look_at = _far_steep_pose(
        aim_forward_m, centre_xy, forward_sign, azimuth_deg, pitch_deg
    )
    corners = workspace_box_corners(centre_xy, forward_sign)
    projected = project_to_image_plane(position, look_at, corners)
    tan_horizontal = np.abs(projected[:, 0]).max()
    tan_vertical = tan_horizontal / IMAGE_ASPECT
    near_middle = (projected[0] + projected[1]) / 2
    return float(tan_vertical), float(near_middle[1] / tan_vertical - 1.0)


def build_far_steep(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    azimuth_deg: float,
    pitch_deg: float,
) -> tuple[dict[str, Any], float]:
    """Camera on the far side of the placement box, robot side at the image top.

    The camera is ``FAR_STEEP_DISTANCE_M`` from its aim point and looks down at
    ``pitch_deg``; ``azimuth_deg`` rotates it from straight ahead of the robot toward
    the robot's right. The aim point slides along the box centre line and the field of
    view is set so that the box's lateral span (plus half extents) fills the image
    width exactly and the middle of the box's near edge (the robot side) sits on the
    top edge of the image.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    low, high = FAR_STEEP_AIM_FORWARD_RANGE_M
    for _ in range(60):
        middle = (low + high) / 2
        _, residual = _far_steep_fit(
            middle, centre_xy, forward_sign, azimuth_deg, pitch_deg
        )
        # Moving the aim point away from the robot raises the near edge in the image.
        if residual > 0:
            high = middle
        else:
            low = middle
    aim = (low + high) / 2
    tan_vertical, _ = _far_steep_fit(
        aim, centre_xy, forward_sign, azimuth_deg, pitch_deg
    )
    position, look_at = _far_steep_pose(
        aim, centre_xy, forward_sign, azimuth_deg, pitch_deg
    )
    fovy = float(np.degrees(2 * np.arctan(tan_vertical)))
    placement = _placement(
        f"far_steep_{round(azimuth_deg)}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy


CORNER_HEIGHT_FIT_MARGIN = 1.05


def build_corner_height(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    height_m: float,
    side: float = 1.0,
) -> tuple[dict[str, Any], float]:
    """Corner camera at a given height above the counter, same standoff as corner 47.

    ``side`` is +1 for the robot's front-right corner and -1 for its front-left.

    The camera is at the workspace's front-right corner at the reference horizontal
    standoff (``CORNER_OFFSET_M``), ``height_m`` above the counter top, looking at the
    workspace centre on the counter, so the pitch falls as the camera comes down. The
    field of view is set so the placement box fills the image width with a 5 % margin.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    position = np.array(
        [
            centre_xy[0] + side * forward_sign * CORNER_OFFSET_M[0],
            centre_xy[1] + forward_sign * CORNER_OFFSET_M[1],
            COUNTER_TOP_Z_M + height_m,
        ]
    )
    look_at = np.array([centre_xy[0], centre_xy[1], COUNTER_TOP_Z_M])
    projected = project_to_image_plane(
        position, look_at, workspace_box_corners(centre_xy, forward_sign)
    )
    tan_horizontal = CORNER_HEIGHT_FIT_MARGIN * np.abs(projected[:, 0]).max()
    fovy = float(np.degrees(2 * np.arctan(tan_horizontal / IMAGE_ASPECT)))
    placement = _placement(
        f"corner_h{round(height_m * 100)}{'' if side > 0 else '_left'}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy


LOW_STEEP_FIT_MARGIN = 1.05
LOW_STEEP_FOVY_CAP_DEG = 75.0
LOW_STEEP_FORWARD_GROW_M = 0.08
CORNER_AZIMUTH_FROM_FORWARD_DEG = float(
    np.degrees(np.arctan2(CORNER_OFFSET_M[0], CORNER_OFFSET_M[1]))
)


def box_with_object_margin(
    centre_xy: tuple[float, float],
    forward_sign: float,
    lateral_half_range: float = WORKSPACE_LATERAL_HALF_M,
) -> np.ndarray:
    """Placement box footprint with 0.08 m object half extent on all four sides."""
    corners = workspace_box_corners(centre_xy, forward_sign, lateral_half_range)
    # near-left, near-right, far-right, far-left: push the near edge toward the robot
    # and the far edge away from it.
    corners[:2, 1] -= forward_sign * LOW_STEEP_FORWARD_GROW_M
    corners[2:, 1] += forward_sign * LOW_STEEP_FORWARD_GROW_M
    return corners


def _clip_polygon(polygon: np.ndarray, edge_axis: int, limit: float, keep_below: bool):
    """Sutherland-Hodgman clip of a polygon against one axis-aligned half plane."""
    output = []
    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        inside_current = (
            current[edge_axis] <= limit if keep_below else current[edge_axis] >= limit
        )
        inside_previous = (
            previous[edge_axis] <= limit if keep_below else previous[edge_axis] >= limit
        )
        if inside_current != inside_previous:
            fraction = (limit - previous[edge_axis]) / (
                current[edge_axis] - previous[edge_axis]
            )
            output.append(previous + fraction * (current - previous))
        if inside_current:
            output.append(current)
    return np.array(output)


def _polygon_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def box_fraction_in_frame(
    position: np.ndarray, look_at: np.ndarray, fovy_deg: float, corners: np.ndarray
) -> float:
    """Fraction of the box footprint's projected area that lies inside the image."""
    projected = project_to_image_plane(position, look_at, corners)
    tan_vertical = np.tan(np.radians(fovy_deg) / 2)
    tan_horizontal = IMAGE_ASPECT * tan_vertical
    full = _polygon_area(projected)
    polygon = projected
    for axis, limit, below in (
        (0, tan_horizontal, True),
        (0, -tan_horizontal, False),
        (1, tan_vertical, True),
        (1, -tan_vertical, False),
    ):
        if len(polygon) == 0:
            break
        polygon = _clip_polygon(polygon, axis, limit, below)
    return _polygon_area(polygon) / full if full > 0 else 0.0


def build_side_low_steep(
    centre_xy: tuple[float, float],
    fixture: str,
    forward_sign: float,
    pitch_deg: float,
    height_m: float,
    fixed_fovy_deg: float | None = None,
    side: float = 1.0,
    name: str | None = None,
    lateral_half_range: float = WORKSPACE_LATERAL_HALF_M,
) -> tuple[dict[str, Any], float]:
    """Low, steep corner camera: close to the workspace, almost only counter top.

    ``side`` is +1 for the robot's front-right corner and -1 for its front-left.

    The camera is at the robot's front-right corner (azimuth
    ``CORNER_AZIMUTH_FROM_FORWARD_DEG`` from its forward axis), ``height_m`` above the
    counter, looking at the box centre on the counter with horizontal standoff
    ``height_m / tan(pitch)``. The field of view is the smallest that shows the whole
    box (plus 0.08 m object half extent) with a 5 % margin, capped at 75 degrees, unless
    ``fixed_fovy_deg`` is given.

    Returns:
        The camera placement and its vertical field of view in degrees.
    """
    standoff = height_m / np.tan(np.radians(pitch_deg))
    azimuth = np.radians(CORNER_AZIMUTH_FROM_FORWARD_DEG)
    position = np.array(
        [
            centre_xy[0] + side * forward_sign * standoff * np.sin(azimuth),
            centre_xy[1] + forward_sign * standoff * np.cos(azimuth),
            COUNTER_TOP_Z_M + height_m,
        ]
    )
    look_at = np.array([centre_xy[0], centre_xy[1], COUNTER_TOP_Z_M])
    if fixed_fovy_deg is not None:
        fovy = fixed_fovy_deg
        suffix = f"_f{round(fixed_fovy_deg)}"
    else:
        corners = box_with_object_margin(centre_xy, forward_sign, lateral_half_range)
        projected = project_to_image_plane(position, look_at, corners)
        tan_vertical = max(
            np.abs(projected[:, 1]).max(),
            np.abs(projected[:, 0]).max() / IMAGE_ASPECT,
        )
        fovy = float(
            min(
                np.degrees(2 * np.arctan(LOW_STEEP_FIT_MARGIN * tan_vertical)),
                LOW_STEEP_FOVY_CAP_DEG,
            )
        )
        suffix = ""
    placement = _placement(
        name or f"low_p{round(pitch_deg)}_h{round(height_m * 100)}{suffix}",
        fixture,
        tuple(float(v) for v in position),
        tuple(float(v) for v in look_at),
        fovy=fovy,
    )
    return placement, fovy
