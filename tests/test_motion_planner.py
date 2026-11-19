"""Focused tests for motion-planner configuration search."""

import numpy as np

from robocasa_relations.oracles.motion_planner import MujocoCollisionWorld


def test_ik_restarts_search_near_current_configuration_first() -> None:
    world = MujocoCollisionWorld.__new__(MujocoCollisionWorld)
    world.joint_limits = np.tile(np.asarray([-2.0, 2.0]), (7, 1))
    initial = np.zeros(7)

    seeds = world._get_ik_seeds(initial, 8, np.random.default_rng(7))

    np.testing.assert_array_equal(seeds[0], initial)
    assert len(seeds) == 8
    assert all(np.linalg.norm(seed) < 2.5 for seed in seeds[1:5])
    assert any(np.linalg.norm(seed) >= 2.5 for seed in seeds[5:])
