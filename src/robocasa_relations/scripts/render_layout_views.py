"""Render the initial frame of one task on several layouts with the full camera rig.

One PNG, one row per layout, columns front (``robot_and_counter``), ``side_low`` and
the robot's wrist camera, at 320x240 (``--retracted-out`` adds a second PNG with the
retracted start pose). Used to check the island-anchored framing (G1).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robocasa_relations.camera_rig import (
    IMAGE_ASPECT,
    ISLANDS,
    ROBOT_FORWARD_SIGN,
    SIDE_LOW_SPECS,
    WORKSPACE_CENTRES,
    WORKSPACE_FORWARD_RANGE_M,
    WRIST_CAMERA,
    box_fraction_in_frame,
    box_with_object_margin,
    build_corner_height,
    build_corner_steep,
    build_far_steep,
    build_front_steep,
    build_side_low_steep,
    build_side_steep,
    project_to_image_plane,
    side_low_placement,
)
from robocasa_relations.example_env import (
    PANDAOMRON_JOINT_POSITION_CONTROLLER,
    SceneGymEnv,
    make_scene_env,
)
from robocasa_relations.scene_config import SceneConfig
from robocasa_relations.start_poses import START_POSES
from robocasa_relations.suite import SEED_BASE, build_demo_configs

LOGGER = logging.getLogger(__name__)
VIEW_CAMERAS = ("robot_and_counter", "side_low", WRIST_CAMERA)
VIEW_WIDTH = 320
VIEW_HEIGHT = 240
GEOM_OBJECT_TYPE = 5
DEFAULT_STYLE = 41
CANDIDATES = {
    "side_steep_55": (build_side_steep, 55),
    "side_steep_65": (build_side_steep, 65),
    "front_steep_55": (build_front_steep, 55),
    "front_steep_65": (build_front_steep, 65),
    "corner_steep_47": (build_corner_steep, 47),
    "corner_steep_55": (build_corner_steep, 55),
    "corner_h115": (build_corner_height, 1.15),
    "corner_h90": (build_corner_height, 0.9),
    "corner_h70": (build_corner_height, 0.7),
    "corner_h55": (build_corner_height, 0.55),
    "low_p60_h80": (lambda c, f, s, _: build_side_low_steep(c, f, s, 60, 0.8), 0),
    "low_p60_h100": (lambda c, f, s, _: build_side_low_steep(c, f, s, 60, 1.0), 0),
    "low_p70_h80": (lambda c, f, s, _: build_side_low_steep(c, f, s, 70, 0.8), 0),
    "low_p70_h100": (lambda c, f, s, _: build_side_low_steep(c, f, s, 70, 1.0), 0),
    "low_p65_h90_f48": (
        lambda c, f, s, _: build_side_low_steep(c, f, s, 65, 0.9, 48.0),
        0,
    ),
    "low_p65_h90_f58": (
        lambda c, f, s, _: build_side_low_steep(c, f, s, 65, 0.9, 58.0),
        0,
    ),
    "low_p75_h80": (lambda c, f, s, _: build_side_low_steep(c, f, s, 75, 0.8), 0),
    "low_p75_h100": (lambda c, f, s, _: build_side_low_steep(c, f, s, 75, 1.0), 0),
    "low_p70_h90_f58": (
        lambda c, f, s, _: build_side_low_steep(c, f, s, 70, 0.9, 58.0),
        0,
    ),
    "low_p75_h90_f58": (
        lambda c, f, s, _: build_side_low_steep(c, f, s, 75, 0.9, 58.0),
        0,
    ),
    "far_steep_0": (
        lambda centre, fixture, sign, pitch: build_far_steep(
            centre, fixture, sign, 0.0, pitch
        ),
        60,
    ),
    "far_steep_35": (
        lambda centre, fixture, sign, pitch: build_far_steep(
            centre, fixture, sign, 35.0, pitch
        ),
        60,
    ),
}
DEFAULT_CANDIDATES = (
    "front_steep_55",
    "front_steep_65",
    "corner_steep_47",
    "corner_steep_55",
)


def render_layout_row(
    task: str,
    layout: int,
    style: int,
    start_joints: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Return the three camera views of one layout's initial scene side by side."""
    stem = f"view_L{layout}_{task}"
    scene_data, _ = build_demo_configs(
        task, stem, layout, style, SEED_BASE, start_joints=start_joints
    )
    scene = SceneConfig.from_dict(scene_data)
    assert scene.cameras is not None
    scene = replace(
        scene,
        controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
        cameras=replace(scene.cameras, depth=False),
    )
    env = make_scene_env(scene, horizon=4000)
    assert isinstance(env, SceneGymEnv)
    try:
        env.reset(seed=scene.seed)
        views = []
        for camera in VIEW_CAMERAS:
            rgb = env.sim.render(
                camera_name=camera, width=VIEW_WIDTH, height=VIEW_HEIGHT
            )[::-1]
            image = Image.fromarray(np.ascontiguousarray(rgb))
            ImageDraw.Draw(image).text(
                (4, 4), f"L{layout} {camera}", fill=(255, 255, 0)
            )
            views.append(np.asarray(image))
    finally:
        env.close()
    LOGGER.info("rendered layout %d", layout)
    return np.concatenate(views, axis=1)


def _make_env(scene_data: dict, seed: int | None = None) -> SceneGymEnv:
    scene = SceneConfig.from_dict(scene_data)
    assert scene.cameras is not None
    scene = replace(
        scene,
        controller=PANDAOMRON_JOINT_POSITION_CONTROLLER,
        cameras=replace(scene.cameras, depth=False),
    )
    env = make_scene_env(scene, horizon=4000)
    assert isinstance(env, SceneGymEnv)
    env.reset(seed=scene.seed if seed is None else seed)
    return env


def robot_masks(env: SceneGymEnv, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """Boolean image masks of the whole robot and of its gripper, from segmentation."""
    sim = env.sim
    segmentation = sim.render(
        camera_name=camera, width=VIEW_WIDTH, height=VIEW_HEIGHT, segmentation=True
    )[::-1]
    geom_type, geom_id = segmentation[..., 0], segmentation[..., 1]
    names = [sim.model.body(index).name for index in range(sim.model.nbody)]
    body_of_geom = sim.model.geom_bodyid

    def mask_for(predicate) -> np.ndarray:
        wanted = [
            geom
            for geom in range(sim.model.ngeom)
            if predicate(names[body_of_geom[geom]])
        ]
        return (geom_type == GEOM_OBJECT_TYPE) & np.isin(geom_id, wanted)

    robot = mask_for(lambda name: name.startswith(("robot0", "gripper0")))
    gripper = mask_for(lambda name: "gripper" in name)
    return robot, gripper


def robot_visibility(env: SceneGymEnv, camera: str) -> dict[str, object]:
    """Fractions of the image the robot and its gripper occupy, from segmentation."""
    robot, gripper = robot_masks(env, camera)
    rows = np.flatnonzero(gripper.any(axis=1))
    return {
        "robot_height_fraction": float(robot.any(axis=1).mean()),
        "robot_area_fraction": float(robot.mean()),
        "gripper_rows_fraction": (
            [float(rows.min() / VIEW_HEIGHT), float(rows.max() / VIEW_HEIGHT)]
            if rows.size
            else None
        ),
    }


def workspace_from_env(
    env: SceneGymEnv, layout: int
) -> tuple[tuple[float, float], float]:
    """Workspace centre in the island frame and the robot's forward sign along y."""
    yaw = float(env.init_robot_base_ori[2])
    base = np.asarray(env.init_robot_base_pos[:2])
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    centre_world = base + 0.5 * sum(WORKSPACE_FORWARD_RANGE_M) * forward
    island = env.fixtures[ISLANDS[layout].fixture]
    angle = float(island.rot)
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )
    local = rotation @ (centre_world - np.asarray(island.pos)[:2])
    forward_local = rotation @ forward
    if abs(forward_local[1]) < 0.99:
        raise ValueError(f"layout {layout}: robot is not facing along island y")
    return (float(local[0]), float(local[1])), float(np.sign(forward_local[1]))


def measure_workspace(
    layout: int, scene_data: dict
) -> tuple[tuple[float, float], float]:
    """Build the scene and return its workspace centre and forward sign."""
    env = _make_env(scene_data)
    try:
        return workspace_from_env(env, layout)
    finally:
        env.close()


def robot_covers_box_fraction(
    env: SceneGymEnv, camera: str, placement: dict, corners: np.ndarray
) -> float:
    """Fraction of the box's visible image area that the robot's pixels cover."""
    position, look_at = np.array(placement["position"]), np.array(placement["look_at"])
    tan_vertical = np.tan(np.radians(placement["fovy"]) / 2)
    tan_horizontal = IMAGE_ASPECT * tan_vertical
    projected = project_to_image_plane(position, look_at, corners)
    polygon = [
        (
            (0.5 + x / (2 * tan_horizontal)) * VIEW_WIDTH,
            (0.5 - y / (2 * tan_vertical)) * VIEW_HEIGHT,
        )
        for x, y in projected
    ]
    canvas = Image.new("L", (VIEW_WIDTH, VIEW_HEIGHT), 0)
    ImageDraw.Draw(canvas).polygon(polygon, fill=1)
    box = np.asarray(canvas, dtype=bool)
    robot, _ = robot_masks(env, camera)
    return float((robot & box).sum() / max(box.sum(), 1))


def render_user_cam_row(
    task: str,
    layout: int,
    style: int,
    start_joints: tuple[float, ...] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Front, the two user cameras and the wrist view of one layout."""
    scene_data, _ = build_demo_configs(
        task, f"user_L{layout}", layout, style, SEED_BASE, start_joints=start_joints
    )
    names = {
        f"user_cam_{key.removeprefix('user_')}": spec
        for key, spec in SIDE_LOW_SPECS.items()
        if key.startswith("user_")
    }
    placements = {
        name: side_low_placement(layout, spec=spec, name=name)
        for name, spec in names.items()
    }
    scene_data["cameras"]["placements"] += list(placements.values())
    corners = box_with_object_margin(WORKSPACE_CENTRES[layout], ROBOT_FORWARD_SIGN)
    env = _make_env(scene_data)
    try:
        views, stats = [], {}
        for camera in ("robot_and_counter", *placements, WRIST_CAMERA):
            rgb = env.sim.render(
                camera_name=camera, width=VIEW_WIDTH, height=VIEW_HEIGHT
            )[::-1]
            label = f"L{layout} {camera}"
            if camera in placements:
                placement = placements[camera]
                fraction = box_fraction_in_frame(
                    np.array(placement["position"]),
                    np.array(placement["look_at"]),
                    placement["fovy"],
                    corners,
                )
                stats[camera] = {
                    "position": placement["position"],
                    "look_at": placement["look_at"],
                    "fovy": placement["fovy"],
                    "box_fraction_in_frame": fraction,
                    "robot_covers_box_fraction": robot_covers_box_fraction(
                        env, camera, placement, corners
                    ),
                    "robot": robot_visibility(env, camera),
                }
                label += f" box={fraction:.2f}"
            image = Image.fromarray(np.ascontiguousarray(rgb))
            ImageDraw.Draw(image).text((4, 4), label, fill=(255, 255, 0))
            views.append(np.asarray(image))
    finally:
        env.close()
    LOGGER.info("rendered user cameras for layout %d", layout)
    return np.concatenate(views, axis=1), {"layout": layout, **stats}


def tile_label(
    layout: int, camera: str, steep: dict[str, tuple], corners: np.ndarray
) -> str:
    """Tile text: layout and camera, plus height, pitch, fovy and box fraction."""
    if camera not in steep:
        return f"L{layout} {camera}"
    placement, fovy = steep[camera]
    position, look_at = np.array(placement["position"]), np.array(placement["look_at"])
    offset = position - look_at
    pitch = np.degrees(np.arcsin(offset[2] / np.linalg.norm(offset)))
    fraction = box_fraction_in_frame(position, look_at, fovy, corners)
    return f"{camera} h={offset[2]:.2f} p={pitch:.0f} fov={fovy:.0f} box={fraction:.2f}"


def render_candidate_row(
    task: str,
    layout: int,
    style: int,
    names: tuple[str, ...] = DEFAULT_CANDIDATES,
    with_wrist: bool = False,
    start_joints: list[float] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Front view plus the two workspace-anchored candidates for one layout."""
    stem = f"cand_L{layout}_{task}"
    scene_data, _ = build_demo_configs(task, stem, layout, style, SEED_BASE)
    if start_joints is not None:
        scene_data["robot"]["start_joints"] = start_joints
    centre, forward_sign = measure_workspace(layout, scene_data)
    fixture = ISLANDS[layout].fixture
    steep = {
        name: CANDIDATES[name][0](centre, fixture, forward_sign, CANDIDATES[name][1])
        for name in names
    }
    box = box_with_object_margin(centre, forward_sign)
    scene_data["cameras"]["placements"] += [
        placement for placement, _ in steep.values()
    ]
    env = _make_env(scene_data)
    try:
        views = []
        for camera in (
            "robot_and_counter",
            *names,
            *((WRIST_CAMERA,) if with_wrist else ()),
        ):
            rgb = env.sim.render(
                camera_name=camera, width=VIEW_WIDTH, height=VIEW_HEIGHT
            )[::-1]
            image = Image.fromarray(np.ascontiguousarray(rgb))
            ImageDraw.Draw(image).text(
                (4, 4), tile_label(layout, camera, steep, box), fill=(255, 255, 0)
            )
            views.append(np.asarray(image))
        visibility = {name: robot_visibility(env, name) for name in names}
    finally:
        env.close()
    parameters = {
        "layout": layout,
        "workspace_centre_island_xy": centre,
        "robot_forward_sign_y": forward_sign,
        **{
            name: {
                **placement,
                "fovy_deg": fovy,
                "box_fraction_in_frame": box_fraction_in_frame(
                    np.array(placement["position"]),
                    np.array(placement["look_at"]),
                    fovy,
                    box,
                ),
                "robot": visibility[name],
            }
            for name, (placement, fovy) in steep.items()
        },
    }
    LOGGER.info("rendered candidates for layout %d", layout)
    return np.concatenate(views, axis=1), parameters


def main() -> None:
    """Render every requested layout and save the grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="1step_apple_in_basket_easy")
    parser.add_argument("--layouts", nargs="+", type=int, required=True)
    parser.add_argument("--style", type=int, default=DEFAULT_STYLE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cameras", nargs="+", choices=tuple(CANDIDATES), default=DEFAULT_CANDIDATES
    )
    parser.add_argument("--wrist", action="store_true", help="Add the wrist view")
    parser.add_argument(
        "--start-joints", type=float, nargs=7, help="Override the robot start joints"
    )
    parser.add_argument(
        "--user-cams",
        type=Path,
        help="Render front, the user cameras and wrist; write statistics here",
    )
    parser.add_argument(
        "--pose-rows",
        nargs="+",
        choices=tuple(START_POSES),
        help="With --user-cams: one row of views per named start pose",
    )
    parser.add_argument(
        "--retracted-out",
        type=Path,
        help="Also render the rig views with a named start pose (--pose) to this PNG",
    )
    parser.add_argument(
        "--pose",
        choices=[name for name, joints in START_POSES.items() if joints is not None],
        default="retracted",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        help="Render front and steep-camera rows; write parameters here",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if arguments.user_cams is not None:
        poses = arguments.pose_rows or [None]
        rows, statistics = [], []
        for pose in poses:
            start = (
                START_POSES[pose]
                if pose
                else (tuple(arguments.start_joints) if arguments.start_joints else None)
            )
            for layout in arguments.layouts:
                row, stats = render_user_cam_row(
                    arguments.task, layout, arguments.style, start
                )
                rows.append(row)
                statistics.append({"pose": pose, **stats})
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(arguments.out)
        arguments.user_cams.write_text(json.dumps(statistics, indent=1))
        return
    if arguments.candidates is not None:
        results = [
            render_candidate_row(
                arguments.task,
                layout,
                arguments.style,
                tuple(arguments.cameras),
                arguments.wrist,
                arguments.start_joints,
            )
            for layout in arguments.layouts
        ]
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate([row for row, _ in results], axis=0)).save(
            arguments.out
        )
        arguments.candidates.write_text(
            json.dumps([parameters for _, parameters in results], indent=1)
        )
        return
    outputs = [
        (
            arguments.out,
            tuple(arguments.start_joints) if arguments.start_joints else None,
        )
    ]
    if arguments.retracted_out is not None:
        outputs.append((arguments.retracted_out, START_POSES[arguments.pose]))
    for path, start_joints in outputs:
        rows = [
            render_layout_row(arguments.task, layout, arguments.style, start_joints)
            for layout in arguments.layouts
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(path)
        LOGGER.info("saved %s", path)


if __name__ == "__main__":
    main()
