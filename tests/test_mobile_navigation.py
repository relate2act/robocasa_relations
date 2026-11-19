"""Tests for separate mobile-base goal scoring."""

import numpy as np

from robocasa_relations.oracles import mobile_navigation


def test_navigation_score_wraps_yaw_at_pi(monkeypatch) -> None:
    monkeypatch.setattr(
        mobile_navigation,
        "_target_pose",
        lambda env, fixture: (np.asarray([2.0, -3.0]), -np.pi + 0.01),
    )
    monkeypatch.setattr(
        mobile_navigation,
        "_base_pose",
        lambda env: (np.asarray([2.0, -3.15]), np.pi - 0.01),
    )

    score = mobile_navigation.score_navigation(object(), "station")

    assert score.success
    assert np.isclose(score.position_error_m, 0.15)
    assert np.isclose(score.yaw_error_rad, 0.02)


def test_navigation_score_rejects_position_outside_tolerance(monkeypatch) -> None:
    monkeypatch.setattr(
        mobile_navigation,
        "_target_pose",
        lambda env, fixture: (np.asarray([2.0, -3.0]), 0.0),
    )
    monkeypatch.setattr(
        mobile_navigation,
        "_base_pose",
        lambda env: (np.asarray([2.201, -3.0]), 0.0),
    )

    score = mobile_navigation.score_navigation(object(), "station")

    assert not score.success
    assert score.position_error_m > 0.20
