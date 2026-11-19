"""The pure parts of the standalone replay script (no OpenGL needed)."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts" / "replay_episode.py"
spec = importlib.util.spec_from_file_location("replay_episode", SCRIPT)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

MODEL_XML = """<mujoco><worldbody>
<geom type="plane" size="1 1 0.1"/>
<body name="box" pos="0 0 0.5"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
</worldbody></mujoco>"""


def make_calibration() -> dict[str, np.ndarray]:
    """A camera 2 m in front of the origin looking along +x (OpenCV axes)."""
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    to_world = np.eye(4)
    to_world[:3, :3] = rotation
    to_world[:3, 3] = [-2.0, 0.0, 0.5]
    intrinsics = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    return {"front.intrinsics": intrinsics, "front.camera_to_world": to_world}


def test_calibrated_camera_looks_along_the_opencv_forward_axis() -> None:
    xml = replay.add_calibrated_cameras(MODEL_XML, make_calibration())
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    camera = model.camera("front").id
    forward = -data.cam_xmat[camera].reshape(3, 3)[:, 2]
    assert np.allclose(data.cam_xpos[camera], [-2.0, 0.0, 0.5])
    assert np.allclose(forward, [1.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(model.cam_fovy[camera], np.degrees(2 * np.arctan(240 / 400)))


def test_state_row_sets_time_position_and_velocity() -> None:
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)
    state = np.concatenate(
        [[1.5], np.arange(model.nq, dtype=float), np.zeros(model.nv)]
    )

    replay.set_state(model, data, state)

    assert data.time == 1.5
    assert np.allclose(data.qpos, np.arange(model.nq))


def test_depth_png_values_are_millimetres_and_saturate() -> None:
    depth = np.array([0.0, 1.2344, 70.0], dtype=np.float32)

    assert replay.depth_to_millimetres(depth).tolist() == [0, 1234, 65535]


def test_frame_spec_and_psnr() -> None:
    assert list(replay.parse_frames("::", 4)) == [0, 1, 2, 3]
    assert list(replay.parse_frames("10:100:30", 50)) == [10, 40]
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    assert replay.psnr(image, image) == float("inf")
    assert np.isclose(replay.psnr(image, image + 1), 20 * np.log10(255.0))
