from types import SimpleNamespace

import numpy as np
import pytest

from robocasa_relations import example_env
from robocasa_relations.example_env import SceneGymEnv


def make_env(fresh_depth: np.ndarray) -> SceneGymEnv:
    env = object.__new__(SceneGymEnv)
    env.depth_retries = 0
    env.env = SimpleNamespace(
        sim=object(),
        _get_observations=lambda force_update=False: {"cam_depth": fresh_depth},
    )
    return env


def test_a_corrupt_read_is_retried_once_and_counted(monkeypatch) -> None:
    calls = []

    def fake_real_depth(sim, depth):
        calls.append(float(depth.max()))
        assert depth.max() < 1.0, "corrupt"
        return depth * 2

    monkeypatch.setattr(example_env, "get_real_depth_map", fake_real_depth)
    env = make_env(np.full((2, 2, 1), 0.5))

    depth = env._read_depth("cam", "cam_depth", np.full((2, 2, 1), 1e36))

    assert env.depth_retries == 1
    assert calls == [1e36, 0.5]
    np.testing.assert_allclose(depth, 1.0)


def test_a_second_corrupt_read_fails_the_attempt(monkeypatch) -> None:
    def fake_real_depth(sim, depth):
        raise AssertionError("corrupt")

    monkeypatch.setattr(example_env, "get_real_depth_map", fake_real_depth)
    env = make_env(np.full((2, 2, 1), 1e36))

    with pytest.raises(ValueError, match="Invalid raw depth from camera cam"):
        env._read_depth("cam", "cam_depth", np.full((2, 2, 1), 1e36))
    assert env.depth_retries == 1
