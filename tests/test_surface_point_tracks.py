"""Tests for deterministic, replay-aligned object surface tracks."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from robocasa_relations.data_collection.surface_point_tracks import (
    build_surface_point_tracks,
    scene_identifier,
)

MESH_XML = """
<mujoco>
  <asset>
    <mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"
          face="0 2 1 0 1 3 0 3 2 1 2 3"/>
  </asset>
  <worldbody>
    <body name="thing_main" pos="0 0 1">
      <freejoint/>
      <geom name="thing_vis" group="1" type="mesh" mesh="tetra" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

ELLIPSOID_XML = """
<mujoco>
  <worldbody>
    <body name="thing_main" pos="0 0 1">
      <freejoint/>
      <geom name="thing_vis" group="1" type="ellipsoid"
            size=".1 .2 .3" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _states(xml: str) -> np.ndarray:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial = np.concatenate(([data.time], data.qpos, data.qvel))
    translated = initial.copy()
    translated[1:4] += [0.2, -0.1, 0.3]
    return np.stack((initial, translated))


def test_scene_identifier_ignores_seed_and_key_order() -> None:
    scene = {"objects": [{"name": "thing"}], "seed": 1, "layout": 2}
    reordered = json.loads('{"layout":2,"seed":99,"objects":[{"name":"thing"}]}')
    assert scene_identifier(scene) == scene_identifier(reordered)
    reordered["layout"] = 3
    assert scene_identifier(scene) != scene_identifier(reordered)


@pytest.mark.parametrize(
    "xml,geom_type", [(MESH_XML, "mesh"), (ELLIPSOID_XML, "ellipsoid")]
)
def test_surface_tracks_are_deterministic_and_follow_rigid_pose(
    xml: str, geom_type: str
) -> None:
    states = _states(xml)
    scene = {"objects": [{"name": "thing"}], "seed": 7}
    first, metadata = build_surface_point_tracks(xml, states, scene, 128)
    second, _ = build_surface_point_tracks(xml, states, scene, 128)

    np.testing.assert_array_equal(first["local_points"], second["local_points"])
    assert first["world_points"].shape == (2, 1, 128, 3)
    np.testing.assert_allclose(
        first["world_points"][1, 0] - first["world_points"][0, 0],
        np.tile([0.2, -0.1, 0.3], (128, 1)),
        atol=2e-7,
    )
    assert metadata["state_count"] == 2
    assert metadata["objects"][0]["instance_id"] == {
        "scene_id": scene_identifier(scene),
        "object_name": "thing",
    }
    assert metadata["objects"][0]["sources"][0]["type"] == geom_type


def test_missing_visual_geometry_is_reported() -> None:
    xml = ELLIPSOID_XML.replace('group="1"', 'group="0"')
    with pytest.raises(ValueError, match="no usable visible geometry"):
        build_surface_point_tracks(
            xml, _states(xml), {"objects": [{"name": "thing"}]}, 8
        )


def test_state_shape_must_match_model() -> None:
    with pytest.raises(ValueError, match="do not match"):
        build_surface_point_tracks(
            MESH_XML,
            np.zeros((2, 4)),
            {"objects": [{"name": "thing"}]},
            8,
        )
