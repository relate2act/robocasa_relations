"""Render every style of selected object categories side by side, one image each.

Style numbers match the ``style`` field of scene configs (see
``ConfiguredKitchen._get_object_group``): sorted objaverse models followed by
sorted lightwheel models, 1-indexed.

Example:
    MUJOCO_GL=egl python robocasa/scripts/render_object_styles.py apple can \
        --output-dir outputs/object_styles
"""

import argparse
import logging
import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
from robocasa.models.objects.objects import MJCFObject
from robosuite.models.base import MujocoXML
from robosuite.models.world import MujocoWorldBase
from robosuite.utils.mjcf_utils import array_to_string
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)

DEFAULT_OBJECT_REGISTRIES: tuple[str, ...] = ("objaverse", "lightwheel")
STYLE_GAP_METERS: float = 4 * 0.0254
MAX_STYLES_PER_ROW: int = 8
CAMERA_FOVY_DEGREES: float = 35.0
CAMERA_ELEVATION_DEGREES: float = 45.0
ROW_GAP_HEIGHT_FRACTION: float = 0.6
FONT_PATH: str = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"

ARENA_XML: str = """
<mujoco>
  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
    <quality shadowsize="8192"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80"
             rgb2="0.76 0.76 0.74" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0 -1 3" dir="0 0.3 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <geom name="floor" type="plane" size="10 10 0.1" material="grid"/>
  </worldbody>
</mujoco>
"""


def list_style_models(
    category: str, registries: tuple[str, ...]
) -> list[tuple[str, str]]:
    """Return ``(registry, mjcf_path)`` for each style, ordered by style number."""
    return [
        (registry, mjcf_path)
        for registry in registries
        if registry in OBJ_CATEGORIES[category]
        for mjcf_path in OBJ_CATEGORIES[category][registry].mjcf_paths
    ]


def build_style_objects(
    category: str, registries: tuple[str, ...]
) -> list[tuple[MJCFObject, str]]:
    """Instantiate one MJCF object per style with the category's default kwargs."""
    style_objects = []
    for style_index, (registry, mjcf_path) in enumerate(
        list_style_models(category, registries)
    ):
        mjcf_kwargs = OBJ_CATEGORIES[category][registry].get_mjcf_kwargs()
        mjcf_kwargs["mjcf_path"] = mjcf_path
        style_object = MJCFObject(name=f"style_{style_index + 1}", **mjcf_kwargs)
        model_name = Path(mjcf_path).parent.name
        style_objects.append((style_object, f"{registry}/{model_name}"))
    return style_objects


def layout_styles(
    half_sizes: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Lay styles out in rows with a fixed gap between bounding boxes.

    Rows are additionally separated by part of the front row's height so tall
    objects do not hide the row behind them in the oblique camera view.

    Returns:
        Per-style xy centers, and the min / max xy corners of the whole layout.
    """
    row_count = math.ceil(len(half_sizes) / MAX_STYLES_PER_ROW)
    per_row = math.ceil(len(half_sizes) / row_count)
    rows = [half_sizes[i : i + per_row] for i in range(0, len(half_sizes), per_row)]
    row_widths = [
        sum(2 * h[0] for h in row) + STYLE_GAP_METERS * (len(row) - 1) for row in rows
    ]
    row_depths = [max(2 * h[1] for h in row) for row in rows]
    row_heights = [max(2 * h[2] for h in row) for row in rows]
    row_gaps = [
        STYLE_GAP_METERS + ROW_GAP_HEIGHT_FRACTION * front_row_height
        for front_row_height in row_heights[1:]
    ]
    total_depth = sum(row_depths) + sum(row_gaps)

    centers = []
    # First row is farthest from the camera so numbers read top-to-bottom.
    row_y = total_depth / 2
    for row_index, (row, row_width, row_depth) in enumerate(
        zip(rows, row_widths, row_depths)
    ):
        x = -row_width / 2
        for half_size in row:
            centers.append(np.array([x + half_size[0], row_y - row_depth / 2]))
            x += 2 * half_size[0] + STYLE_GAP_METERS
        if row_index < len(row_gaps):
            row_y -= row_depth + row_gaps[row_index]
    max_width = max(row_widths)
    return (
        centers,
        np.array([-max_width / 2, -total_depth / 2]),
        np.array([max_width / 2, total_depth / 2]),
    )


def project_points(
    points: np.ndarray,
    camera_pos: np.ndarray,
    camera_mat: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Project world points to pixel coordinates for a MuJoCo camera."""
    local = (points - camera_pos) @ camera_mat
    focal = 0.5 * height / math.tan(math.radians(CAMERA_FOVY_DEGREES) / 2)
    pixel_x = width / 2 + focal * local[:, 0] / -local[:, 2]
    pixel_y = height / 2 - focal * local[:, 1] / -local[:, 2]
    return np.stack([pixel_x, pixel_y], axis=1)


def render_category(
    category: str,
    registries: tuple[str, ...],
    output_path: Path,
    width: int,
    height: int,
) -> int:
    """Render all styles of one category into a labeled PNG.

    Returns:
        Number of styles rendered.
    """
    style_objects = build_style_objects(category, registries)
    if not style_objects:
        raise ValueError(f"{category} has no models in registries {registries}")
    bbox_points = [np.asarray(obj.get_bbox_points()) for obj, _ in style_objects]
    bbox_mins = [points.min(axis=0) for points in bbox_points]
    bbox_maxs = [points.max(axis=0) for points in bbox_points]
    half_sizes = [(high - low) / 2 for low, high in zip(bbox_mins, bbox_maxs)]
    centers, layout_min, layout_max = layout_styles(half_sizes)

    world = MujocoWorldBase()
    world.merge(_arena_model())
    tops = []
    for (style_object, _), center, low, high in zip(
        style_objects, centers, bbox_mins, bbox_maxs
    ):
        body_pos = [
            center[0] - (low[0] + high[0]) / 2,
            center[1] - (low[1] + high[1]) / 2,
            -low[2],
        ]
        body = style_object.get_obj()
        body.set("pos", array_to_string(body_pos))
        world.worldbody.append(body)
        world.merge_assets(style_object)
        tops.append([center[0], center[1], high[2] - low[2]])

    model = world.get_model(mode="mujoco")
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = CAMERA_FOVY_DEGREES
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    max_height = max(top[2] for top in tops)
    camera = _fit_camera(layout_min, layout_max, max_height, width / height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=camera)
    image = Image.fromarray(renderer.render())
    renderer.close()

    camera_pos = np.asarray(camera.lookat) - camera.distance * _camera_forward(camera)
    pixels = project_points(
        np.asarray(tops) + [0, 0, 0.01],
        camera_pos,
        _camera_matrix(camera),
        width,
        height,
    )
    _draw_labels(image, f"{category} [{' + '.join(registries)}]", style_objects, pixels)
    image.save(output_path)
    return len(style_objects)


def _arena_model() -> MujocoXML:
    with tempfile.TemporaryDirectory() as temp_dir:
        arena_path = Path(temp_dir) / "arena.xml"
        arena_path.write_text(ARENA_XML)
        return MujocoXML(str(arena_path))


def _camera_forward(camera: mujoco.MjvCamera) -> np.ndarray:
    azimuth = math.radians(camera.azimuth)
    elevation = math.radians(camera.elevation)
    return np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )


def _camera_matrix(camera: mujoco.MjvCamera) -> np.ndarray:
    """Columns are the camera's right, up, and backward axes in world frame."""
    forward = _camera_forward(camera)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, up, -forward])


def _fit_camera(
    layout_min: np.ndarray, layout_max: np.ndarray, max_height: float, aspect: float
) -> mujoco.MjvCamera:
    """Aim a free camera from the front so the whole layout fills the frame."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 90.0
    camera.elevation = -CAMERA_ELEVATION_DEGREES
    center = (layout_min + layout_max) / 2
    camera.lookat[:] = [center[0], center[1], max_height / 2]
    half_width = (layout_max[0] - layout_min[0]) / 2 + 0.05
    half_depth = (layout_max[1] - layout_min[1]) / 2 + 0.05
    vertical_extent = half_depth * math.sin(math.radians(CAMERA_ELEVATION_DEGREES)) + (
        max_height / 2 + 0.05
    ) * math.cos(math.radians(CAMERA_ELEVATION_DEGREES))
    tan_half_fovy = math.tan(math.radians(CAMERA_FOVY_DEGREES) / 2)
    # The front row sits closer to the camera than the look-at point, so it
    # needs extra distance to fit horizontally.
    front_row_offset = half_depth * math.cos(math.radians(CAMERA_ELEVATION_DEGREES))
    camera.distance = 1.1 * max(
        vertical_extent / tan_half_fovy,
        half_width / (tan_half_fovy * aspect) + front_row_offset,
    )
    return camera


def _draw_labels(
    image: Image.Image,
    category: str,
    style_objects: list[tuple[MJCFObject, str]],
    pixels: np.ndarray,
) -> None:
    draw = ImageDraw.Draw(image)
    label_font = ImageFont.truetype(FONT_PATH, size=max(18, image.height // 40))
    title_font = ImageFont.truetype(FONT_PATH, size=max(24, image.height // 28))
    draw.text(
        (20, 15),
        f"{category} ({len(style_objects)} styles)",
        fill="black",
        font=title_font,
    )
    for style_index, ((_, model_label), (pixel_x, pixel_y)) in enumerate(
        zip(style_objects, pixels), start=1
    ):
        draw.text(
            (pixel_x, pixel_y),
            str(style_index),
            fill="white",
            font=label_font,
            anchor="mb",
            stroke_width=3,
            stroke_fill="black",
        )
    legend = "   ".join(
        f"{i}: {label}" for i, (_, label) in enumerate(style_objects, start=1)
    )
    _draw_wrapped(draw, legend, image.width, image.height, label_font)


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    width: int,
    height: int,
    font: ImageFont.FreeTypeFont,
) -> None:
    """Draw a model-name legend wrapped along the bottom of the image."""
    small_font = font.font_variant(size=max(12, font.size * 2 // 3))
    lines, line = [], ""
    for entry in text.split("   "):
        candidate = f"{line}   {entry}" if line else entry
        if draw.textlength(candidate, font=small_font) > width - 40:
            lines.append(line)
            line = entry
        else:
            line = candidate
    lines.append(line)
    line_height = small_font.size + 4
    y = height - 10 - line_height * len(lines)
    draw.rectangle([0, y - 6, width, height], fill=(255, 255, 255))
    for line in lines:
        draw.text((20, y), line, fill="black", font=small_font)
        y += line_height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="+", help="Object categories to render")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/object_styles")
    )
    parser.add_argument(
        "--registries",
        nargs="+",
        default=list(DEFAULT_OBJECT_REGISTRIES),
        help="Registries in style order; the default matches ConfiguredKitchen",
    )
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1350)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for category in tqdm(args.categories, desc="categories"):
        output_path = args.output_dir / f"{category}.png"
        try:
            style_count = render_category(
                category, tuple(args.registries), output_path, args.width, args.height
            )
        except Exception:
            LOGGER.exception("Failed to render %s", category)
            continue
        LOGGER.info(
            "Rendered %d styles of %s to %s", style_count, category, output_path
        )


if __name__ == "__main__":
    main()
