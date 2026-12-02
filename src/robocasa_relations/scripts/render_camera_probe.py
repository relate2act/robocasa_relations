"""Try a camera by hand: one layout, one task, your own island-frame numbers.

Renders the front camera and your probe camera at 320x240 side by side. The probe view
has the placement box (lateral range plus 0.08 m, forward 0.38 to 0.7874 m from the
base) outlined in green. Prints the workspace centre, the box corners, how the box sits
in the probe image and the smallest field of view that would show the whole box, plus
how much of the image the robot occupies. About 30 s per call.

Island frame: x along the island's long axis, y across it (the robot stands at the
-y edge facing +y), z up; the counter top is z = 0.92. The printed workspace centre
tells you where the box is.

    python -m robocasa_relations.scripts.render_camera_probe --layout 12 \
        --pos 0.0 0.6 1.8 --lookat 0.0 0.1 0.92 --fovy 43 --out probe.png
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robocasa_relations.camera_rig import (
    COUNTER_TOP_Z_M,
    IMAGE_ASPECT,
    ISLANDS,
    _placement,
    box_fraction_in_frame,
    box_with_object_margin,
    fit_fovy,
    project_to_image_plane,
    workspace_box_corners,
)
from robocasa_relations.scripts.render_layout_views import (
    VIEW_HEIGHT,
    VIEW_WIDTH,
    _make_env,
    robot_visibility,
    workspace_from_env,
)
from robocasa_relations.start_poses import START_POSES
from robocasa_relations.suite import SEED_BASE, build_demo_configs

LOGGER = logging.getLogger(__name__)
PROBE_CAMERA = "probe"
DEFAULT_TASK = "1step_apple_in_basket_easy"
DEFAULT_STYLE = 41


def box_outline(
    position: np.ndarray, look_at: np.ndarray, fovy: float, corners: np.ndarray
) -> list[tuple[float, float]]:
    """Pixel coordinates of the box corners in the probe image."""
    projected = project_to_image_plane(position, look_at, corners)
    tan_vertical = np.tan(np.radians(fovy) / 2)
    tan_horizontal = IMAGE_ASPECT * tan_vertical
    return [
        (
            float((0.5 + x / (2 * tan_horizontal)) * VIEW_WIDTH),
            float((0.5 - y / (2 * tan_vertical)) * VIEW_HEIGHT),
        )
        for x, y in projected
    ]


def main() -> None:
    """Render the probe and print the fitted values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--pos", type=float, nargs=3, required=True)
    parser.add_argument("--lookat", type=float, nargs=3, required=True)
    parser.add_argument("--fovy", type=float, required=True)
    parser.add_argument("--roll", type=float, default=0.0)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--style", type=int, default=DEFAULT_STYLE)
    parser.add_argument("--pose", choices=tuple(START_POSES), default="configured")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scene_data, _ = build_demo_configs(
        arguments.task,
        f"probe_L{arguments.layout}",
        arguments.layout,
        arguments.style,
        SEED_BASE,
        start_joints=START_POSES[arguments.pose],
    )
    probe = _placement(
        PROBE_CAMERA,
        ISLANDS[arguments.layout].fixture,
        tuple(arguments.pos),
        tuple(arguments.lookat),
        fovy=arguments.fovy,
        roll=arguments.roll,
    )
    scene_data["cameras"]["placements"].append(probe)
    env = _make_env(scene_data)
    try:
        centre, forward_sign = workspace_from_env(env, arguments.layout)
        images = []
        for camera in ("robot_and_counter", PROBE_CAMERA):
            rgb = env.sim.render(
                camera_name=camera, width=VIEW_WIDTH, height=VIEW_HEIGHT
            )[::-1]
            images.append(Image.fromarray(np.ascontiguousarray(rgb)))
        visibility = robot_visibility(env, PROBE_CAMERA)
    finally:
        env.close()

    position, look_at = np.array(arguments.pos), np.array(arguments.lookat)
    corners = workspace_box_corners(centre, forward_sign)
    outline = box_outline(position, look_at, arguments.fovy, corners)
    ImageDraw.Draw(images[1]).polygon(outline, outline=(0, 255, 0))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([np.asarray(i) for i in images], axis=1)).save(
        arguments.out
    )

    projected = project_to_image_plane(position, look_at, corners)
    tan_vertical = np.tan(np.radians(arguments.fovy) / 2)
    near_middle = (projected[0] + projected[1]) / 2
    pitch = np.degrees(
        np.arcsin((position[2] - look_at[2]) / np.linalg.norm(position - look_at))
    )
    print(f"workspace centre (island x, y): {centre[0]:.3f} {centre[1]:.3f}")
    print(f"robot forward along island y sign: {forward_sign:+.0f}")
    print(
        f"box corners, island frame (near-left, near-right, far-right, far-left): "
        f"{np.round(corners[:, :2], 3).tolist()}  z={COUNTER_TOP_Z_M}"
    )
    standoff = np.linalg.norm(position - look_at)
    print(f"camera pitch {pitch:.1f} deg, standoff {standoff:.2f} m")
    print(
        "box width / image width: "
        f"{np.abs(projected[:, 0]).max() / (IMAGE_ASPECT * tan_vertical):.2f} "
        "(1.00 = fills the width)"
    )
    print(
        "box near-edge middle, image height fraction from the top: "
        f"{0.5 - near_middle[1] / (2 * tan_vertical):.2f} (0.00 = on the top edge)"
    )
    print(
        "smallest fovy showing the whole box: "
        f"{fit_fovy(position, look_at, corners, 1.0):.1f} deg (yours {arguments.fovy})"
    )
    fraction = box_fraction_in_frame(
        position,
        look_at,
        arguments.fovy,
        box_with_object_margin(centre, forward_sign),
    )
    print(f"placement box (plus 0.08 m) inside the frame: {fraction:.2f}")
    print(f"start pose: {arguments.pose}")
    print(f"robot in the probe image: {visibility}")
    print(f"saved {arguments.out}")


if __name__ == "__main__":
    main()
