import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from robocasa.utils.errors import PlacementError

from robocasa_relations.relations import world_direction, yaw_rotation_quaternion_wxyz
from robocasa_relations.scene_config import (
    CameraGroupConfig,
    PlacementRelation,
    SceneConfig,
    SceneConfigError,
    load_scene_config,
    resolve_scene_config,
)
from robocasa_relations.utils.scene_config_placement import (
    PLACEMENT_RELATION_TO_TASK_RELATION,
    ConfiguredScenePlacementSampler,
    PlacementWorkspace,
    _bounding_boxes_intersect,
    _random_objects_are_collision_free,
    _rotated_local_points,
)


class FakeObject:
    """Minimal object model exposing the bounding-box interface used by the sampler."""

    def __init__(
        self,
        name: str,
        minimum: tuple[float, float, float],
        maximum: tuple[float, float, float],
    ):
        self.name = name
        self._minimum = np.asarray(minimum, dtype=float)
        self._maximum = np.asarray(maximum, dtype=float)

    def get_bbox_points(self) -> np.ndarray:
        minimum = self._minimum
        maximum = self._maximum
        return np.asarray(
            [
                [x, y, z]
                for x in (minimum[0], maximum[0])
                for y in (minimum[1], maximum[1])
                for z in (minimum[2], maximum[2])
            ]
        )


def make_scene(objects: list[dict[str, object]]) -> dict[str, object]:
    normalized_objects = []
    for raw_object in objects:
        object_config = dict(raw_object)
        normalized_object = {
            "name": object_config.pop("name"),
            "type": object_config.pop("type"),
            "style": object_config.pop("style", 1),
        }
        if "scale" in object_config:
            normalized_object["scale"] = object_config.pop("scale")
        if isinstance(object_config.get("placement"), dict):
            placement = object_config.pop("placement")
        elif object_config.pop("placement", None) == "random":
            placement = {"type": "random"}
        elif "absolute_position" in object_config:
            placement = {
                "type": "absolute",
                "absolute_position": object_config.pop("absolute_position"),
            }
            if "absolute_quat" in object_config:
                placement["absolute_quat"] = object_config.pop("absolute_quat")
            placement.update(object_config)
            object_config.clear()
        else:
            placement = {
                "type": "relation",
                "relative_to": object_config.pop("relative_to", None),
                "relation": {
                    "type": object_config.pop("relation", None),
                    **object_config,
                },
            }
            object_config.clear()
        assert not object_config
        normalized_object["placement"] = placement
        normalized_objects.append(normalized_object)

    return {
        "scene": {
            "environment": "ConfiguredKitchen",
            "layout_id": 48,
            "style_id": 41,
        },
        "robot": {
            "type": "PandaOmron",
            "base_fixture": "island_island_group_1",
            "controller": None,
            "control_freq": 20,
        },
        "device": "keyboard",
        "render_camera": None,
        "objects": normalized_objects,
    }


def write_scene(path: Path, scene: dict[str, object]) -> None:
    path.write_text(json.dumps(scene), encoding="utf-8")


def test_load_scene_and_order_dependencies(tmp_path: Path) -> None:
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {
                    "name": "right",
                    "type": "bagel",
                    "relative_to": "anchor",
                    "relation": "right",
                    "distance": 0.05,
                },
                {
                    "name": "anchor",
                    "type": "avocado",
                    "absolute_position": [1.0, 2.0, 0.9],
                },
                {
                    "name": "top",
                    "type": "can",
                    "relative_to": "right",
                    "relation": "on",
                    "distance": 0.01,
                },
            ]
        ),
    )

    config = load_scene_config(scene_path)

    assert [obj.name for obj in config.objects_in_placement_order()] == [
        "anchor",
        "right",
        "top",
    ]
    assert config.objects[0].relation is PlacementRelation.RIGHT
    assert config.robot_base_fixture == "island_island_group_1"


@pytest.mark.parametrize(
    ("objects", "message"),
    [
        (
            [
                {"name": "same", "type": "can", "absolute_position": [0, 0, 0]},
                {"name": "same", "type": "can", "absolute_position": [1, 0, 0]},
            ],
            "Duplicate object name",
        ),
        (
            [
                {
                    "name": "child",
                    "type": "can",
                    "relative_to": "missing",
                    "relation": "left",
                    "distance": 0.1,
                }
            ],
            "unknown object",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "can",
                    "relative_to": "b",
                    "relation": "left",
                    "distance": 0.1,
                },
                {
                    "name": "b",
                    "type": "can",
                    "relative_to": "a",
                    "relation": "right",
                    "distance": 0.1,
                },
            ],
            "cycle",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "can",
                    "absolute_position": [0, 0, 0],
                    "relative_to": "b",
                    "relation": "left",
                    "distance": 0.1,
                },
                {"name": "b", "type": "can", "absolute_position": [1, 0, 0]},
            ],
            "Unknown field",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "not_a_category",
                    "absolute_position": [0, 0, 0],
                }
            ],
            "Unknown RoboCasa object category",
        ),
        (
            [
                {"name": "a", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "b",
                    "type": "can",
                    "relative_to": "a",
                    "relation": "diagonal",
                    "distance": 0.1,
                },
            ],
            "Unsupported relation",
        ),
        (
            [
                {"name": "a", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "b",
                    "type": "can",
                    "relative_to": "a",
                    "relation": "right",
                },
            ],
            "exactly one of distance or distance_range",
        ),
        (
            [
                {"name": "a", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "b",
                    "type": "can",
                    "relative_to": "a",
                    "relation": "right",
                    "distance": -0.1,
                },
            ],
            "distance must be non-negative",
        ),
        (
            [
                {
                    "name": "a",
                    "type": "can",
                    "absolute_position": [0, 0, 0],
                    "absolute_quat": [1, 1, 0, 0],
                }
            ],
            "absolute_quat must be normalized",
        ),
    ],
)
def test_invalid_scenes_fail_before_environment_creation(
    tmp_path: Path, objects: list[dict[str, object]], message: str
) -> None:
    scene_path = tmp_path / "invalid.json"
    write_scene(scene_path, make_scene(objects))

    with pytest.raises(SceneConfigError, match=message):
        load_scene_config(scene_path)


def test_yaml_and_json_are_equivalent(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    scene = make_scene(
        [{"name": "anchor", "type": "avocado", "absolute_position": [0, 0, 0.9]}]
    )
    json_path = tmp_path / "scene.json"
    yaml_path = tmp_path / "scene.yaml"
    write_scene(json_path, scene)
    yaml_path.write_text(yaml.safe_dump(scene), encoding="utf-8")

    assert load_scene_config(json_path) == load_scene_config(yaml_path)


def test_load_bundled_scene_by_name() -> None:
    config = load_scene_config("expanded_example_scene")

    assert resolve_scene_config("expanded_example_scene").suffix == ".yaml"
    assert config.workspace is not None
    assert config.workspace.forward_range[1] - config.workspace.forward_range[
        0
    ] == pytest.approx(0.4826)
    assert config.workspace.lateral_range[1] - config.workspace.lateral_range[
        0
    ] == pytest.approx(0.8128)
    assert isinstance(config.cameras, CameraGroupConfig)
    assert config.cameras.names == (
        "robot_left",
        "robot_right",
        "robot_and_counter",
    )
    assert (config.cameras.width, config.cameras.height) == (640, 480)
    assert config.cameras.depth is True
    assert config.cameras.placements[0].roll == -7
    assert config.cameras.placements[1].roll == 7
    assert config.robot_start_joints == (
        -0.085558,
        0.231276,
        -0.066809,
        -1.315765,
        0.015312,
        1.546556,
        0.530547,
    )


def test_camera_group_validation() -> None:
    scene = make_scene(
        [{"name": "anchor", "type": "avocado", "absolute_position": [0, 0, 1]}]
    )
    scene["cameras"] = {
        "width": 256,
        "height": 256,
        "depth": True,
        "placements": [
            {
                "name": "fixed",
                "position": [1, 0, 1],
                "look_at": [0, 0, 1],
            },
            {
                "name": "fixed",
                "position": [-1, 0, 1],
                "look_at": [0, 0, 1],
            },
        ],
    }

    with pytest.raises(SceneConfigError, match="Duplicate camera name"):
        SceneConfig.from_dict(scene)


def test_robot_start_joints_must_be_numeric() -> None:
    scene = make_scene(
        [{"name": "anchor", "type": "avocado", "absolute_position": [0, 0, 1]}]
    )
    scene["robot"]["start_joints"] = [0.0, "invalid"]

    with pytest.raises(SceneConfigError, match="robot start_joints must be a number"):
        SceneConfig.from_dict(scene)


@pytest.mark.parametrize("style", [None, 0, -1, "fixed", True])
def test_object_style_must_be_positive_integer_or_random(
    tmp_path: Path, style: object
) -> None:
    scene = make_scene(
        [{"name": "anchor", "type": "avocado", "absolute_position": [0, 0, 0]}]
    )
    if style is None:
        scene["objects"][0].pop("style")
    else:
        scene["objects"][0]["style"] = style
    scene_path = tmp_path / "invalid_style.json"
    write_scene(scene_path, scene)

    with pytest.raises(SceneConfigError, match="style must be a positive integer"):
        load_scene_config(scene_path)


def test_random_object_style_is_explicitly_supported(tmp_path: Path) -> None:
    scene_path = tmp_path / "random_style.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {
                    "name": "anchor",
                    "type": "avocado",
                    "style": "random",
                    "absolute_position": [0, 0, 0],
                }
            ]
        ),
    )

    config = load_scene_config(scene_path)

    assert config.objects[0].object_style == "random"


def test_absolute_position_is_bbox_bottom_center_contact_point(tmp_path: Path) -> None:
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {
                    "name": "offset",
                    "type": "can",
                    "absolute_position": [1.0, 2.0, 0.9],
                }
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {"offset": FakeObject("offset", (-0.1, -0.2, -0.3), (0.3, 0.2, 0.5))}

    placements = ConfiguredScenePlacementSampler(config, objects).sample()
    position, quaternion, _ = placements["offset"]

    np.testing.assert_allclose(position, [0.9, 2.0, 1.2])
    np.testing.assert_allclose(quaternion, [1.0, 0.0, 0.0, 0.0])


def test_absolute_position_accounts_for_rotated_bounds(tmp_path: Path) -> None:
    scene_path = tmp_path / "scene.json"
    half_sqrt_two = np.sqrt(0.5)
    write_scene(
        scene_path,
        make_scene(
            [
                {
                    "name": "rotated",
                    "type": "can",
                    "absolute_position": [1.0, 2.0, 0.9],
                    "absolute_quat": [half_sqrt_two, 0, 0, half_sqrt_two],
                }
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {"rotated": FakeObject("rotated", (-0.1, -0.2, -0.3), (0.3, 0.4, 0.5))}

    placements = ConfiguredScenePlacementSampler(config, objects).sample()
    position = placements["rotated"][0]

    np.testing.assert_allclose(position, [1.1, 1.9, 1.2])


@pytest.mark.parametrize(
    ("relation", "expected_position"),
    [
        # The default robot yaw faces world -x, so world-axis words rotate.
        ("behind", [-0.8, 0.0, 0.2]),
        ("in_front_of", [0.8, 0.0, 0.2]),
        ("right", [0.0, 0.9, 0.2]),
        ("left", [0.0, -0.9, 0.2]),
        ("on", [0.0, 0.0, 1.0]),
    ],
)
def test_relative_placements_use_free_gap_between_bounds(
    tmp_path: Path, relation: str, expected_position: list[float]
) -> None:
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {"name": "anchor", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "child",
                    "type": "bagel",
                    "relative_to": "anchor",
                    "relation": relation,
                    "distance": 0.1,
                },
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {
        "anchor": FakeObject("anchor", (-0.2, -0.3, -0.3), (0.2, 0.3, 0.4)),
        "child": FakeObject("child", (-0.5, -0.5, -0.2), (0.5, 0.5, 0.2)),
    }

    placements = ConfiguredScenePlacementSampler(config, objects).sample()
    child_position = placements["child"][0]

    np.testing.assert_allclose(child_position, expected_position)


def test_relative_distance_and_orthogonal_jitter_are_sampled(tmp_path: Path) -> None:
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {"name": "anchor", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "child",
                    "type": "bagel",
                    "relative_to": "anchor",
                    "relation": "in_front_of",
                    "distance_range": [0.1, 0.2],
                    "orthogonal_jitter_range": [-0.05, 0.05],
                },
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {
        "anchor": FakeObject("anchor", (-0.2, -0.3, -0.3), (0.2, 0.3, 0.4)),
        "child": FakeObject("child", (-0.5, -0.5, -0.2), (0.5, 0.5, 0.2)),
    }

    placements = ConfiguredScenePlacementSampler(
        config, objects, rng=np.random.default_rng(7)
    ).sample()
    anchor_position = placements["anchor"][0]
    child_position = placements["child"][0]
    anchor_maximum_x = anchor_position[0] + 0.2
    child_minimum_x = child_position[0] - 0.5
    gap = child_minimum_x - anchor_maximum_x

    assert 0.1 <= gap <= 0.2
    assert -0.05 <= child_position[1] <= 0.05
    assert child_position[1] != 0.0


def test_relation_options_sample_enum_values_without_collapsing_to_on(
    tmp_path: Path,
) -> None:
    scene_path = tmp_path / "relation_options.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {"name": "anchor", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "child",
                    "type": "bagel",
                    "placement": {
                        "type": "relation",
                        "relative_to": "anchor",
                        "relation": {
                            "type": ["left", "right", "behind", "in_front_of"],
                            "distance": 0.1,
                        },
                    },
                },
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {
        name: FakeObject(name, (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        for name in ("anchor", "child")
    }

    offsets = set()
    for seed in range(40):
        placements = ConfiguredScenePlacementSampler(
            config, objects, rng=np.random.default_rng(seed)
        ).sample()
        anchor_position = placements["anchor"][0]
        child_position = placements["child"][0]
        offsets.add(
            (
                round(float(child_position[0] - anchor_position[0]), 3),
                round(float(child_position[1] - anchor_position[1]), 3),
            )
        )
        assert child_position[2] == pytest.approx(anchor_position[2])

    assert len(offsets) == 4


def test_variable_relation_objects_are_checked_for_collisions(tmp_path: Path) -> None:
    scene_path = tmp_path / "relation_collision.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {"name": "anchor", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "first",
                    "type": "bagel",
                    "placement": {
                        "type": "relation",
                        "relative_to": "anchor",
                        "relation": {
                            "type": ["left", "right"],
                            "distance_range": [0.1, 0.2],
                        },
                    },
                },
                {
                    "name": "second",
                    "type": "bagel",
                    "placement": {
                        "type": "relation",
                        "relative_to": "anchor",
                        "relation": {
                            "type": ["left", "right"],
                            "distance_range": [0.1, 0.2],
                        },
                    },
                },
            ]
        ),
    )
    config = load_scene_config(scene_path)
    objects = {
        name: FakeObject(name, (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        for name in ("anchor", "first", "second")
    }
    quaternion = np.asarray([1.0, 0.0, 0.0, 0.0])
    overlapping = {
        name: (np.asarray(position), quaternion, objects[name])
        for name, position in {
            "anchor": [0.0, 0.0, 0.0],
            "first": [0.5, 0.0, 0.0],
            "second": [0.55, 0.0, 0.0],
        }.items()
    }
    separated = {
        name: (np.asarray(position), quaternion, objects[name])
        for name, position in {
            "anchor": [0.0, 0.0, 0.0],
            "first": [0.5, 0.0, 0.0],
            "second": [0.9, 0.0, 0.0],
        }.items()
    }
    nearby = {
        name: (np.asarray(position), quaternion, objects[name])
        for name, position in {
            "anchor": [0.0, 0.0, 0.0],
            "first": [0.5, 0.0, 0.0],
            "second": [0.75, 0.0, 0.0],
        }.items()
    }

    assert not _random_objects_are_collision_free(config, overlapping)
    assert not _random_objects_are_collision_free(config, nearby)
    assert _random_objects_are_collision_free(config, separated)


def test_random_placement_stays_in_workspace_and_avoids_objects(
    tmp_path: Path,
) -> None:
    scene = make_scene(
        [
            {
                "name": "random",
                "type": "bagel",
                "placement": {
                    "type": "random",
                    "absolute_quat": [0.7071068, 0, 0, 0.7071068],
                },
            },
            {"name": "anchor", "type": "can", "absolute_position": [0.35, 0, 0]},
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.2, 1.0],
        "lateral_range": [-0.4, 0.4],
        "margin": 0.02,
        "random_placement_fraction": 0.5,
        "random_forward_placement_fraction": 0.7,
        "random_lateral_placement_fraction": 0.25,
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    config = load_scene_config(scene_path)
    assert config.objects[0].absolute_quat == pytest.approx(
        (0.7071068, 0, 0, 0.7071068)
    )
    objects = {
        "anchor": FakeObject("anchor", (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1)),
        "random": FakeObject("random", (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1)),
    }
    workspace = PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.2, 1.0),
        lateral_range=(-0.4, 0.4),
        support_z=0.0,
        fixture_p0=np.asarray([0.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([0.0, 1.0, 0.0]),
        margin=0.02,
        random_placement_fraction=0.5,
        random_forward_placement_fraction=0.7,
        random_lateral_placement_fraction=0.25,
    )

    placements = ConfiguredScenePlacementSampler(
        config,
        objects,
        rng=np.random.default_rng(3),
        workspace=workspace,
    ).sample()
    random_position = placements["random"][0]
    random_points = objects["random"].get_bbox_points() + random_position
    anchor_points = objects["anchor"].get_bbox_points() + placements["anchor"][0]

    assert np.all(random_points[:, 0] >= 0.22)
    assert np.all(random_points[:, 0] <= 0.98)
    assert np.all(random_points[:, 1] >= -0.2)
    assert np.all(random_points[:, 1] <= 0.2)
    assert not _bounding_boxes_intersect(random_points, anchor_points)


def test_outside_workspace_margin_expands_random_placement_bounds(
    tmp_path: Path,
) -> None:
    scene = make_scene(
        [
            {
                "name": "distractor",
                "type": "bagel",
                "placement": {"type": "random", "outside_workspace_margin": 0.2},
            },
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.4, 0.6],
        "lateral_range": [-0.1, 0.1],
        "margin": 0.0,
        "max_robot_radius": 0.62,
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    config = load_scene_config(scene_path)
    assert config.objects[0].outside_workspace_margin == pytest.approx(0.2)
    objects = {
        "distractor": FakeObject("distractor", (-0.02, -0.02, 0), (0.02, 0.02, 0.1))
    }
    workspace = PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.4, 0.6),
        lateral_range=(-0.1, 0.1),
        support_z=0.0,
        fixture_p0=np.asarray([0.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([0.0, 1.0, 0.0]),
        margin=0.0,
        max_robot_radius=0.62,
        random_placement_fraction=0.2,
    )

    lateral_positions = []
    for seed in range(40):
        placements = ConfiguredScenePlacementSampler(
            config, objects, rng=np.random.default_rng(seed), workspace=workspace
        ).sample()
        position = placements["distractor"][0]
        assert 0.2 <= position[0] - 0.02 and position[0] + 0.02 <= 0.8
        assert -0.3 <= position[1] - 0.02 and position[1] + 0.02 <= 0.3
        lateral_positions.append(position[1])
    assert max(np.abs(lateral_positions)) > 0.1


def test_outside_workspace_objects_are_placed_last(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {
                "name": "distractor",
                "type": "bagel",
                "placement": {"type": "random", "outside_workspace_margin": 0.1},
            },
            {"name": "anchor", "type": "can", "absolute_position": [0.5, 0, 0]},
            {"name": "item", "type": "apple", "placement": "random"},
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.2, 1.0],
        "lateral_range": [-0.4, 0.4],
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    sampler = ConfiguredScenePlacementSampler(load_scene_config(scene_path), {})

    order = [object_config.name for object_config in sampler._placement_order()]

    assert order == ["anchor", "item", "distractor"]


def test_object_scale_and_relation_rotation_are_parsed(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {"name": "anchor", "type": "can", "absolute_position": [0.5, 0, 0]},
            {
                "name": "item",
                "type": "apple",
                "scale": 0.8,
                "placement": {
                    "type": "relation",
                    "relative_to": "anchor",
                    "relation": {"type": "left", "distance": 0.05},
                    "absolute_quat": [0.7071068, 0, 0, 0.7071068],
                },
            },
        ]
    )
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)

    item = load_scene_config(scene_path).objects[1]

    assert item.scale == pytest.approx(0.8)
    assert item.absolute_quat == pytest.approx((0.7071068, 0, 0, 0.7071068))


def test_object_scale_must_be_positive(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {
                "name": "anchor",
                "type": "can",
                "scale": 0,
                "absolute_position": [0.5, 0, 0],
            }
        ]
    )
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    with pytest.raises(SceneConfigError, match="scale must be positive"):
        load_scene_config(scene_path)


def test_outside_workspace_margin_rejects_negative_values(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {
                "name": "distractor",
                "type": "bagel",
                "placement": {"type": "random", "outside_workspace_margin": -0.1},
            },
        ]
    )
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    with pytest.raises(SceneConfigError, match="outside_workspace_margin"):
        load_scene_config(scene_path)


def test_sampled_relation_retries_when_outside_workspace(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {"name": "anchor", "type": "can", "absolute_position": [0.5, 0, 0]},
            {
                "name": "child",
                "type": "can",
                "relative_to": "anchor",
                "relation": "in_front_of",
                "distance_range": [0.1, 0.3],
            },
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.2, 1.0],
        "lateral_range": [-0.4, 0.4],
        "margin": 0.02,
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    config = load_scene_config(scene_path)
    objects = {
        name: FakeObject(name, (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        for name in ("anchor", "child")
    }
    workspace = PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.2, 1.0),
        lateral_range=(-0.4, 0.4),
        support_z=0.0,
        fixture_p0=np.asarray([0.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([0.0, 1.0, 0.0]),
        margin=0.02,
    )

    placements = ConfiguredScenePlacementSampler(
        config, objects, rng=np.random.default_rng(0), workspace=workspace
    ).sample()
    child_position = placements["child"][0]

    assert child_position[0] + 0.1 <= 0.98
    assert child_position[0] + 0.1 > 0.9


@pytest.mark.parametrize(
    ("position", "boundary"),
    [
        ([0.1, 0.0, 0.0], "forward minimum"),
        ([0.9, 0.0, 0.0], "forward maximum"),
        ([0.5, -0.35, 0.0], "lateral minimum"),
        ([0.5, 0.35, 0.0], "lateral maximum"),
    ],
)
def test_configured_placement_outside_workspace_raises(
    tmp_path: Path, position: list[float], boundary: str
) -> None:
    scene = make_scene(
        [{"name": "outside", "type": "can", "absolute_position": position}]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.2, 1.0],
        "lateral_range": [-0.4, 0.4],
        "margin": 0.02,
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    config = load_scene_config(scene_path)
    objects = {"outside": FakeObject("outside", (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))}
    workspace = PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.2, 1.0),
        lateral_range=(-0.4, 0.4),
        support_z=0.0,
        fixture_p0=np.asarray([0.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([0.0, 1.0, 0.0]),
        margin=0.02,
    )

    with pytest.raises(
        SceneConfigError,
        match=f"Object 'outside' is outside the configured workspace: {boundary}",
    ):
        ConfiguredScenePlacementSampler(config, objects, workspace=workspace).sample()


def test_relative_placement_outside_workspace_raises(tmp_path: Path) -> None:
    scene = make_scene(
        [
            {"name": "anchor", "type": "can", "absolute_position": [0.5, 0, 0]},
            {
                "name": "outside",
                "type": "can",
                "relative_to": "anchor",
                "relation": "in_front_of",
                "distance": 0.5,
            },
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.2, 1.0],
        "lateral_range": [-0.4, 0.4],
        "margin": 0.02,
    }
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    config = load_scene_config(scene_path)
    objects = {
        name: FakeObject(name, (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
        for name in ("anchor", "outside")
    }
    workspace = PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.2, 1.0),
        lateral_range=(-0.4, 0.4),
        support_z=0.0,
        fixture_p0=np.asarray([0.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([0.0, 1.0, 0.0]),
        margin=0.02,
    )

    with pytest.raises(
        SceneConfigError,
        match="Object 'outside' is outside the configured workspace: forward maximum",
    ):
        ConfiguredScenePlacementSampler(config, objects, workspace=workspace).sample()


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("relation", ["left", "right", "in_front_of", "behind"])
def test_relative_placement_follows_the_robot_frame(
    tmp_path: Path, relation: str, quarter_turns: int
) -> None:
    robot_yaw = quarter_turns * np.pi / 2
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {"name": "anchor", "type": "can", "absolute_position": [0, 0, 0]},
                {
                    "name": "child",
                    "type": "bagel",
                    "relative_to": "anchor",
                    "relation": relation,
                    "distance": 0.1,
                },
            ]
        ),
    )
    objects = {
        "anchor": FakeObject("anchor", (-0.2, -0.2, -0.3), (0.2, 0.2, 0.4)),
        "child": FakeObject("child", (-0.1, -0.1, -0.2), (0.1, 0.1, 0.2)),
    }

    placements = ConfiguredScenePlacementSampler(
        load_scene_config(scene_path), objects, robot_yaw=robot_yaw
    ).sample()
    offset = placements["child"][0][:2] - placements["anchor"][0][:2]

    expected_direction = world_direction(
        PLACEMENT_RELATION_TO_TASK_RELATION[PlacementRelation(relation)], robot_yaw
    )
    np.testing.assert_allclose(offset, 0.4 * expected_direction, atol=1e-12)


@pytest.mark.parametrize(
    ("robot_yaw", "expected_yaw_degrees"),
    [(np.pi, 90.0), (np.pi / 2, 0.0), (0.0, -90.0)],
)
def test_absolute_quaternion_turns_with_the_robot_relative_to_v1(
    tmp_path: Path, robot_yaw: float, expected_yaw_degrees: float
) -> None:
    scene_path = tmp_path / "scene.json"
    write_scene(
        scene_path,
        make_scene(
            [
                {
                    "name": "rotated",
                    "type": "can",
                    "absolute_position": [0, 0, 0],
                    "absolute_quat": [0.7071068, 0.0, 0.0, 0.7071068],
                }
            ]
        ),
    )
    objects = {"rotated": FakeObject("rotated", (-0.1, -0.1, 0.0), (0.1, 0.1, 0.2))}

    placements = ConfiguredScenePlacementSampler(
        load_scene_config(scene_path), objects, robot_yaw=robot_yaw
    ).sample()
    w, _, _, z = placements["rotated"][1]

    assert np.degrees(2 * np.arctan2(z, w)) == pytest.approx(
        expected_yaw_degrees, abs=1e-4
    )


def surface_workspace(**overrides) -> PlacementWorkspace:
    fixture_p0 = np.array([-2.0, -2.0, 0.9])
    fields = dict(
        robot_position=np.array([0.0, -1.0, 0.0]),
        robot_yaw=np.pi / 2,
        forward_range=(0.0, 3.0),
        lateral_range=(-1.5, 1.5),
        support_z=0.9,
        fixture_p0=fixture_p0,
        fixture_px=fixture_p0 + [4.0, 0.0, 0.0],
        fixture_py=fixture_p0 + [0.0, 4.0, 0.0],
        margin=0.0,
    )
    fields.update(overrides)
    return PlacementWorkspace(**fields)


def box_at(x: float, y: float, half: float = 0.1):
    obj = FakeObject("box", (-half, -half, 0.0), (half, half, 0.1))
    return obj, np.array([x, y, 0.9]), np.array([1.0, 0.0, 0.0, 0.0])


def rectangle(low: tuple[float, float], high: tuple[float, float]):
    return np.array(low), np.array(high)


def test_object_must_lie_on_the_supporting_surface() -> None:
    from robocasa_relations.utils.scene_config_placement import (
        _get_workspace_violation,
    )

    left_top = rectangle((-1.5, -1.0), (-0.5, 1.0))
    right_top = rectangle((0.5, -1.0), (1.5, 1.0))
    workspace = surface_workspace(support_rectangles=(left_top, right_top))

    assert _get_workspace_violation(*box_at(-1.0, 0.0), workspace) is None
    assert "supporting surface" in _get_workspace_violation(
        *box_at(0.0, 0.0), workspace
    )
    assert "supporting surface" in _get_workspace_violation(
        *box_at(-0.55, 0.0), workspace
    )


def test_adjacent_surface_pieces_count_as_one_surface() -> None:
    from robocasa_relations.utils.scene_config_placement import (
        _get_workspace_violation,
    )

    workspace = surface_workspace(
        support_rectangles=(
            rectangle((-1.5, -1.0), (0.0, 1.0)),
            rectangle((0.0, -1.0), (1.5, 1.0)),
        )
    )

    assert _get_workspace_violation(*box_at(0.0, 0.0), workspace) is None


def test_blocked_footprints_are_excluded_and_empty_ones_change_nothing() -> None:
    from robocasa_relations.utils.scene_config_placement import (
        _get_workspace_violation,
    )

    top = rectangle((-1.5, -1.0), (1.5, 1.0))
    plant = rectangle((0.3, -0.2), (0.7, 0.2))

    blocked = surface_workspace(support_rectangles=(top,), blocked_rectangles=(plant,))
    free = surface_workspace(support_rectangles=(top,), blocked_rectangles=())

    assert "blocked footprint" in _get_workspace_violation(*box_at(0.5, 0.0), blocked)
    assert _get_workspace_violation(*box_at(-0.5, 0.0), blocked) is None
    assert _get_workspace_violation(*box_at(0.5, 0.0), free) is None


def test_robot_base_offset_is_parsed_and_defaults_to_zero() -> None:
    scene_path = (
        Path(__file__).parents[1]
        / "src/robocasa_relations/scene_configs"
        / "1step_apple_in_basket_easy_scene.yaml"
    )
    data = yaml.safe_load(scene_path.read_text())

    assert SceneConfig.from_dict(data).robot_base_offset == 0.0
    data["robot"]["base_offset"] = 1.15
    assert SceneConfig.from_dict(data).robot_base_offset == 1.15
    data["robot"]["base_offset"] = "left"
    with pytest.raises(SceneConfigError):
        SceneConfig.from_dict(data)


def _directional_scene(
    tmp_path: Path, relation: str, target_placement: dict[str, object]
) -> SceneConfig:
    scene = make_scene(
        [
            {"name": "mover", "type": "can", "placement": {"type": "random"}},
            {"name": "target", "type": "bagel", "placement": target_placement},
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.38, 0.7874],
        "lateral_range": [-0.5, 0.5],
        "margin": 0.03,
    }
    scene["placement_commands"] = [
        {"object": "mover", "relation": relation, "target": "target"}
    ]
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    return load_scene_config(scene_path)


def _directional_workspace() -> PlacementWorkspace:
    return PlacementWorkspace(
        robot_position=np.zeros(3),
        robot_yaw=0.0,
        forward_range=(0.38, 0.7874),
        lateral_range=(-0.5, 0.5),
        support_z=0.0,
        fixture_p0=np.asarray([-1.0, -1.0, 0.0]),
        fixture_px=np.asarray([2.0, -1.0, 0.0]),
        fixture_py=np.asarray([-1.0, 1.0, 0.0]),
        margin=0.03,
    )


def _directional_objects(
    target_half_extent: float, mover_height: float = 0.1
) -> dict[str, FakeObject]:
    half = target_half_extent
    return {
        "mover": FakeObject("mover", (-0.05, -0.05, 0.0), (0.05, 0.05, mover_height)),
        "target": FakeObject("target", (-half, -half, 0.0), (half, half, 0.1)),
    }


@pytest.mark.parametrize("relation", ["behind", "in_front_of", "left_of", "right_of"])
def test_directional_target_leaves_room_for_the_destination(
    tmp_path: Path, relation: str
) -> None:
    config = _directional_scene(tmp_path, relation, {"type": "random"})
    workspace = _directional_workspace()
    objects = _directional_objects(0.09)
    gap = 0.04 + (0.025 if relation in ("left_of", "right_of") else 0.0)
    room = 0.1 + gap + 2 * 0.05 + 0.03

    for seed in range(30):
        position = ConfiguredScenePlacementSampler(
            config,
            objects,
            rng=np.random.default_rng(seed),
            workspace=workspace,
            robot_yaw=0.0,
        ).sample()["target"][0]
        if relation == "behind":
            assert position[0] + 0.09 + gap + 0.1 <= 0.7874 - 0.03 + 1e-9
        elif relation == "in_front_of":
            assert position[0] - 0.09 - gap - 0.1 >= 0.38 + 0.03 - 1e-9
        elif relation == "left_of":
            assert position[1] + 0.09 + gap + 0.1 <= 0.5 - 0.03 + 1e-9
        else:
            assert position[1] - 0.09 - gap - 0.1 >= -0.5 + 0.03 - 1e-9
    assert room < 0.7874 - 0.38


def test_directional_target_without_room_is_reported(tmp_path: Path) -> None:
    config = _directional_scene(tmp_path, "behind", {"type": "random"})

    with pytest.raises(PlacementError, match="out of reach"):
        ConfiguredScenePlacementSampler(
            config,
            _directional_objects(0.15),
            rng=np.random.default_rng(0),
            workspace=_directional_workspace(),
            robot_yaw=0.0,
        ).sample()


def test_fixed_directional_target_out_of_reach_raises(tmp_path: Path) -> None:
    config = _directional_scene(
        tmp_path,
        "behind",
        {"type": "absolute", "absolute_position": [0.65, 0.0, 0.0]},
    )

    with pytest.raises(SceneConfigError, match="out of reach"):
        ConfiguredScenePlacementSampler(
            config,
            _directional_objects(0.1),
            rng=np.random.default_rng(0),
            workspace=_directional_workspace(),
            robot_yaw=0.0,
        ).sample()


def test_placement_commands_must_name_scene_objects(tmp_path: Path) -> None:
    scene = make_scene([{"name": "mover", "type": "can", "placement": "random"}])
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.38, 0.7874],
        "lateral_range": [-0.5, 0.5],
    }
    scene["placement_commands"] = [
        {"object": "mover", "relation": "behind", "target": "missing"}
    ]
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)

    with pytest.raises(SceneConfigError, match="unknown object 'missing'"):
        load_scene_config(scene_path)


def test_feasibility_reports_targets_too_deep_for_their_destination(
    tmp_path: Path,
) -> None:
    from robocasa_relations.feasibility import find_infeasible_commands

    shallow = _directional_scene(tmp_path, "behind", {"type": "random"})
    assert find_infeasible_commands(shallow, _directional_objects(0.05)) == []

    reasons = find_infeasible_commands(shallow, _directional_objects(0.16))
    assert len(reasons) == 1
    assert "mover behind target" in reasons[0]
    assert "0.320 m deep" in reasons[0]


def test_feasibility_combines_commands_on_one_target(tmp_path: Path) -> None:
    from dataclasses import replace

    from robocasa_relations.feasibility import find_infeasible_commands

    config = _directional_scene(tmp_path, "behind", {"type": "random"})
    both = replace(
        config,
        placement_commands=(
            ("mover", "behind", "target"),
            ("mover", "in_front_of", "target"),
        ),
    )
    objects = _directional_objects(0.08)

    assert find_infeasible_commands(config, objects) == []
    assert len(find_infeasible_commands(both, objects)) == 2


def test_scenes_where_a_command_already_holds_are_resampled(tmp_path: Path) -> None:
    from robocasa_relations.relations import relation_holds
    from robocasa_relations.task_config import TaskRelation

    config = _directional_scene(tmp_path, "left_of", {"type": "random"})
    objects = _directional_objects(0.05)
    rejected = 0
    for seed in range(40):
        sampler = ConfiguredScenePlacementSampler(
            config,
            objects,
            rng=np.random.default_rng(seed),
            workspace=_directional_workspace(),
            robot_yaw=0.0,
        )
        placements = sampler.sample()
        rejected += sampler.rejections["already_satisfied"]
        extents = {
            name: np.stack(
                (
                    objects[name].get_bbox_points().min(axis=0) + position,
                    objects[name].get_bbox_points().max(axis=0) + position,
                )
            )
            for name, (position, _, _) in placements.items()
        }
        assert not relation_holds(
            TaskRelation.LEFT_OF, extents["mover"], extents["target"], 0.0
        )
    assert rejected > 0


def test_a_scene_where_no_command_holds_passes_without_resampling(
    tmp_path: Path,
) -> None:
    config = _directional_scene(
        tmp_path, "left_of", {"type": "absolute", "absolute_position": [0.55, 0, 0]}
    )
    sampler = ConfiguredScenePlacementSampler(
        config,
        _directional_objects(0.05),
        rng=np.random.default_rng(0),
        workspace=_directional_workspace(),
        robot_yaw=0.0,
    )

    sampler.sample()

    assert sampler.rejections["already_satisfied"] == 0


def _lift_scene(
    tmp_path: Path, mover_position: list[float], commands: list
) -> SceneConfig:
    scene = make_scene(
        [
            {
                "name": "mover",
                "type": "can",
                "absolute_position": mover_position,
            },
            {"name": "target", "type": "bagel", "absolute_position": [0.5, -0.3, 0]},
        ]
    )
    scene["workspace"] = {
        "fixture": "island_island_group_1",
        "forward_range": [0.38, 0.7874],
        "lateral_range": [-0.5, 0.5],
        "margin": 0.03,
        "max_robot_radius": 0.82,
    }
    scene["placement_commands"] = commands
    scene_path = tmp_path / "scene.json"
    write_scene(scene_path, scene)
    return load_scene_config(scene_path)


def _sample_lift_scene(config: SceneConfig, mover_height: float = 0.15) -> None:
    ConfiguredScenePlacementSampler(
        config,
        _directional_objects(0.05, mover_height),
        rng=np.random.default_rng(0),
        workspace=_directional_workspace_with_radius(),
        robot_yaw=0.0,
    ).sample()


def _directional_workspace_with_radius() -> PlacementWorkspace:
    from dataclasses import replace

    return replace(_directional_workspace(), max_robot_radius=0.82)


def test_a_moved_object_must_start_within_the_lift_reach(tmp_path: Path) -> None:
    far = [0.64, 0.35, 0.0]
    moved = _lift_scene(
        tmp_path, far, [{"object": "mover", "relation": "on", "target": "target"}]
    )

    with pytest.raises(SceneConfigError, match="radial reach is 0.7200"):
        _sample_lift_scene(moved)


def test_a_short_moved_object_keeps_the_full_reach(tmp_path: Path) -> None:
    far = [0.64, 0.35, 0.0]
    moved = _lift_scene(
        tmp_path, far, [{"object": "mover", "relation": "on", "target": "target"}]
    )

    _sample_lift_scene(moved, mover_height=0.10)


def test_an_object_no_command_moves_keeps_the_full_reach(tmp_path: Path) -> None:
    far = [0.64, 0.35, 0.0]
    unmoved = _lift_scene(tmp_path, far, [])

    _sample_lift_scene(unmoved)


def test_the_lift_limit_applies_to_destinations_of_objects_moved_twice() -> None:
    from robocasa_relations.utils.scene_config_placement import (
        get_reach_violation,
        reach_radius_limit,
    )

    workspace = _directional_workspace_with_radius()
    points = np.array([[0.7, 0.3]])

    assert reach_radius_limit(workspace, will_be_lifted=False) == 0.82
    assert reach_radius_limit(workspace, will_be_lifted=True) == 0.72
    assert get_reach_violation(points, workspace) is None
    assert "0.7200" in get_reach_violation(points, workspace, will_be_lifted=True)


def test_rotated_corners_are_cached_per_object_and_rotation() -> None:
    class CountingObject(FakeObject):
        calls = 0

        def get_bbox_points(self) -> np.ndarray:
            type(self).calls += 1
            return super().get_bbox_points()

    box = CountingObject("box", (-0.1, -0.2, 0.0), (0.1, 0.2, 0.3))
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    quarter_turn = yaw_rotation_quaternion_wxyz(np.pi / 2)

    first = _rotated_local_points(box, identity)
    again = _rotated_local_points(box, identity)
    turned = _rotated_local_points(box, quarter_turn)

    assert CountingObject.calls == 2
    assert np.array_equal(first, again)
    assert np.allclose(turned[:, 0].max(), 0.2)
