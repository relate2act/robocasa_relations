import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import robocasa  # noqa: F401 - imports and registers RoboCasa environments
import robosuite
import yaml
from robocasa.environments.kitchen.kitchen import Kitchen
from robosuite.controllers import load_composite_controller_config
from robosuite.utils.transform_utils import convert_quat, quat2mat

from robocasa_relations.camera_rig import ISLANDS
from robocasa_relations.environments.kitchen.configured_kitchen import (
    ConfiguredKitchen,
)
from robocasa_relations.example_env import make_scene_env
from robocasa_relations.scene_config import SceneConfig, load_scene_config

RELOAD_SEED = 4107000
RELOAD_SCENE = Path(__file__).parent / "data" / "model_reload_scene.yaml"


def test_configured_kitchen_headless_reset() -> None:
    scene_path = (
        Path(__file__).parents[1]
        / "src"
        / "robocasa_relations"
        / "scene_configs"
        / "1step_apple_in_basket_easy_scene.yaml"
    )
    config = load_scene_config(scene_path)
    env = robosuite.make(
        env_name=config.environment,
        robots=config.robot,
        controller_configs=load_composite_controller_config(
            controller=config.controller, robot=config.robot
        ),
        scene_config=config,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        seed=0,
    )

    try:
        env.reset()
        first_model_paths = {
            object_name: obj.mjcf_path for object_name, obj in env.objects.items()
        }
        island = env.fixtures[config.robot_base_fixture]
        p0, px, py, _ = island.get_ext_sites(relative=False)
        island_corners = np.asarray([p0, px, py, px + py - p0])
        island_minimum = island_corners[:, :2].min(axis=0)
        island_maximum = island_corners[:, :2].max(axis=0)

        assert set(env.objects) == {obj.name for obj in config.objects}
        for object_name, obj in env.objects.items():
            position = env.sim.data.get_body_xpos(obj.root_body)
            assert np.isfinite(position).all()

            initial_position, initial_quaternion, _ = env.object_placements[object_name]
            rotation = quat2mat(convert_quat(initial_quaternion, to="xyzw"))
            initial_bounds = (
                np.asarray(obj.get_bbox_points()) @ rotation.T + initial_position
            )
            assert np.all(initial_bounds[:, :2].min(axis=0) >= island_minimum)
            assert np.all(initial_bounds[:, :2].max(axis=0) <= island_maximum)

        assert env.init_robot_base_ref == config.robot_base_fixture
        assert env.init_robot_base_pos[0] > island_maximum[0]

        random_position, random_quaternion, random_object = env.object_placements[
            "apple"
        ]
        random_rotation = quat2mat(convert_quat(random_quaternion, to="xyzw"))
        random_points = (
            np.asarray(random_object.get_bbox_points()) @ random_rotation.T
            + random_position
        )
        robot_yaw = env.init_robot_base_ori[2]
        robot_rotation = np.asarray(
            [
                [np.cos(robot_yaw), -np.sin(robot_yaw)],
                [np.sin(robot_yaw), np.cos(robot_yaw)],
            ]
        )
        robot_local_points = (
            random_points[:, :2] - env.init_robot_base_pos[:2]
        ) @ robot_rotation
        assert config.workspace is not None
        assert np.all(
            robot_local_points[:, 0]
            >= config.workspace.forward_range[0] + config.workspace.margin
        )
        assert np.all(
            robot_local_points[:, 0]
            <= config.workspace.forward_range[1] - config.workspace.margin
        )
        assert np.all(
            robot_local_points[:, 1]
            >= config.workspace.lateral_range[0] + config.workspace.margin
        )
        assert np.all(
            robot_local_points[:, 1]
            <= config.workspace.lateral_range[1] - config.workspace.margin
        )

        env.reset()
        second_model_paths = {
            object_name: obj.mjcf_path for object_name, obj in env.objects.items()
        }
        assert second_model_paths == first_model_paths
    finally:
        env.close()


def test_scene_gym_environment_observations() -> None:
    env = make_scene_env("1step_apple_in_basket_easy_scene", horizon=2)

    try:
        observation, info = env.reset(seed=0)

        assert env.observation_space.contains(observation)
        assert env.action_space.shape == (12,)
        assert info["scene_config"].layout_id == 48
        np.testing.assert_allclose(
            observation["robot0_joint_pos"], env.config.robot_start_joints, atol=0.02
        )
        np.testing.assert_allclose(
            observation["robot0_eef_pos"], [1.68, -3.76, 1.21], atol=0.02
        )
        eef_rotation = quat2mat(observation["robot0_eef_quat"])
        np.testing.assert_allclose(eef_rotation[:, 2], [0.0, 0.0, -1.0], atol=0.01)
        for camera_name in env.config.cameras.names:
            assert observation[f"{camera_name}_image"].shape == (480, 640, 3)
            assert observation[f"{camera_name}_depth"].shape == (480, 640, 1)
            assert np.all(observation[f"{camera_name}_depth"] > 0)
        assert observation["robot0_joint_pos"].shape == (7,)
        assert observation["robot0_joint_vel"].shape == (7,)
        assert observation["robot0_base_pos"].shape == (3,)
        assert observation["robot0_eef_pos"].shape == (3,)
        for object_config in env.config.objects:
            assert observation[f"{object_config.name}_pos"].shape == (3,)
            assert observation[f"{object_config.name}_quat"].shape == (4,)

        next_observation, _, _, _, _ = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert env.observation_space.contains(next_observation)
        _, _, terminated, truncated, _ = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        assert terminated is False
        assert truncated is True
        assert env.render().shape == (480, 640, 3)
        for calibration in env.get_camera_calibration().values():
            assert calibration["intrinsics"].shape == (3, 3)
            assert calibration["camera_to_world"].shape == (4, 4)
    finally:
        env.close()


def test_upstream_kitchen_still_builds_placement_through_env_utils() -> None:
    """ConfiguredKitchen._load_model relies on this upstream call being inline."""
    source = inspect.getsource(Kitchen._load_model)
    assert "EnvUtils._get_placement_initializer(" in source


def test_load_model_routes_placement_to_override_and_restores_upstream(
    monkeypatch,
) -> None:
    import robocasa.utils.env_utils as env_utils

    sentinel = object()
    upstream = env_utils._get_placement_initializer
    monkeypatch.setattr(
        env_utils, "_get_placement_initializer", lambda *args, **kwargs: "upstream"
    )
    wrapped_upstream = env_utils._get_placement_initializer

    def fake_super_load_model(self, attempt_num=1):
        assert env_utils._get_placement_initializer(self, self.object_cfgs) is sentinel
        assert env_utils._get_placement_initializer(self, [{"other": 1}]) == "upstream"
        assert env_utils._get_placement_initializer(object(), self.object_cfgs) == (
            "upstream"
        )

    monkeypatch.setattr(Kitchen, "_load_model", fake_super_load_model)
    kitchen = object.__new__(ConfiguredKitchen)
    kitchen.object_cfgs = [{"name": "apple"}]
    monkeypatch.setattr(
        ConfiguredKitchen, "_get_placement_initializer", lambda self: sentinel
    )

    kitchen._load_model()

    assert env_utils._get_placement_initializer is wrapped_upstream
    assert upstream is not None


def test_base_offset_shifts_along_the_robot_left_axis() -> None:
    kitchen = object.__new__(ConfiguredKitchen)
    kitchen.scene_config = type("Scene", (), {"robot_base_offset": 0.5})()

    shifted = kitchen._offset_base_position(
        np.array([1.0, 2.0, 0.0]), np.array([0.0, 0.0, np.pi])
    )

    np.testing.assert_allclose(shifted, [1.0, 1.5, 0.0], atol=1e-12)


SINK_LAYOUTS = [15, 24, 29, 56, 2, 7]
SAMPLED_SEEDS = 100


@pytest.mark.parametrize("layout", SINK_LAYOUTS)
def test_sink_layout_objects_are_sampled_on_free_counter_top(layout: int) -> None:
    from robocasa.models.fixtures import Sink
    from robocasa.utils.object_utils import get_pos_after_rel_offset

    from robocasa_relations.suite import SEED_BASE, build_demo_configs
    from robocasa_relations.utils.scene_config_placement import (
        ConfiguredScenePlacementSampler,
    )

    scene_data, _ = build_demo_configs(
        "1step_apple_in_basket_easy", f"t_L{layout}", layout, 41, SEED_BASE
    )
    env = make_scene_env(SceneConfig.from_dict(scene_data), horizon=2)
    try:
        kitchen = env.env
        workspace = kitchen._get_placement_workspace()
        sink_bounds = []
        for fixture in kitchen.fixtures.values():
            if not isinstance(fixture, Sink):
                continue
            for region in fixture.get_reset_regions(kitchen).values():
                offset, (size_x, size_y) = np.array(region["offset"]), region["size"]
                corners = np.array(
                    [
                        get_pos_after_rel_offset(
                            fixture,
                            offset + [sx * size_x / 2, sy * size_y / 2, 0.0],
                        )[:2]
                        for sx in (-1, 1)
                        for sy in (-1, 1)
                    ]
                )
                sink_bounds.append((corners.min(axis=0), corners.max(axis=0)))
        assert sink_bounds

        for seed in range(SAMPLED_SEEDS):
            sampler = ConfiguredScenePlacementSampler(
                kitchen.scene_config,
                kitchen.objects,
                rng=np.random.default_rng(seed),
                workspace=workspace,
                robot_yaw=kitchen._get_robot_yaw(),
            )
            for position, quaternion, obj in sampler.sample().values():
                rotation = quat2mat(convert_quat(quaternion, to="xyzw"))
                points = np.asarray(obj.get_bbox_points()) @ rotation.T + position
                low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
                for sink_low, sink_high in sink_bounds:
                    assert not (np.all(low < sink_high) and np.all(sink_low < high))
    finally:
        env.close()


@pytest.mark.parametrize("layout", sorted(ISLANDS))
def test_workspace_centre_table_matches_the_simulator(layout: int) -> None:
    from robocasa_relations.camera_rig import ROBOT_FORWARD_SIGN, WORKSPACE_CENTRES
    from robocasa_relations.scripts.render_layout_views import (
        _make_env,
        workspace_from_env,
    )
    from robocasa_relations.suite import SEED_BASE, build_demo_configs

    scene_data, _ = build_demo_configs(
        "1step_apple_in_basket_easy", f"c_L{layout}", layout, 41, SEED_BASE
    )
    env = _make_env(scene_data)
    try:
        centre, forward_sign = workspace_from_env(env, layout)
    finally:
        env.close()

    assert forward_sign == ROBOT_FORWARD_SIGN
    assert centre == pytest.approx(WORKSPACE_CENTRES[layout], abs=0.01)


def test_reloaded_model_keeps_the_base_where_the_sampler_assumed_it() -> None:
    """Layout 56 needs model reloads for this seed; each used to shift the base."""
    scene_data = yaml.safe_load(RELOAD_SCENE.read_text())
    scene = replace(SceneConfig.from_dict(scene_data), seed=RELOAD_SEED)
    env = robosuite.make(
        env_name=scene.environment,
        robots=scene.robot,
        controller_configs=load_composite_controller_config(
            controller=scene.controller, robot=scene.robot
        ),
        scene_config=scene,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        seed=RELOAD_SEED,
    )
    try:
        env.reset()
        expected, _ = env._robot_base_pose(scene.robot_base_fixture)
        yaw = float(env.init_robot_base_ori[2])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        base = np.asarray(env.init_robot_base_pos[:2])

        assert np.allclose(base, expected[:2], atol=1e-3)
        for name in env.objects:
            body = env.sim.data.body_xpos[env.obj_body_id[name]][:2]
            forward, lateral = (body - base) @ rotation
            assert 0.3 < forward < 0.9, name
            assert abs(lateral) < 0.6, name
    finally:
        env.close()
