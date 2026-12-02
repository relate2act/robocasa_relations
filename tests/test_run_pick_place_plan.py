"""Regression coverage for the public YAML skill runner."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from robocasa_relations.scripts import run_pick_place_plan


def test_mobile_runner_reports_navigation_then_manipulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEnv:
        def reset(self, seed: int) -> tuple[dict[str, object], dict[str, object]]:
            return {}, {}

        def close(self) -> None:
            pass

    class FakeNavigation:
        def __init__(self, env: FakeEnv) -> None:
            pass

        def navigate(self, observation: object, command: object, index: int):
            assert index == 0
            score = SimpleNamespace(success=True, to_dict=lambda: {"success": True})
            outcome = SimpleNamespace(
                score=score, executed_steps=10, base_xy_translation_m=0.8
            )
            return observation, outcome

    class FakePickPlace:
        def __init__(self, env: FakeEnv, observation: object, seed: int) -> None:
            self.observation = observation
            self.motion = SimpleNamespace(
                metrics=SimpleNamespace(to_dict=lambda control_freq: {})
            )

        def pick_and_place(self, source: str, relation: object, target: str):
            assert (source, target) == ("can", "bowl")
            return self.observation, SimpleNamespace(
                success=True, executed_steps=20, failure=None
            )

    monkeypatch.setattr(run_pick_place_plan, "SceneGymEnv", FakeEnv)
    monkeypatch.setattr(
        run_pick_place_plan, "make_scene_env", lambda *args, **kwargs: FakeEnv()
    )
    monkeypatch.setattr(run_pick_place_plan, "NavigationSkill", FakeNavigation)
    monkeypatch.setattr(run_pick_place_plan, "PickPlaceSkill", FakePickPlace)

    result = run_pick_place_plan.run_pick_place_plan("mobile_can_in_bowl", 1)

    assert result["success"] is True
    assert [step["success"] for step in result["steps"]] == [True, True]
    assert result["steps"][0]["navigation_score"] == {"success": True}


def test_mobile_task_is_accepted_by_authoring_static_checks() -> None:
    from robocasa_relations.scripts.author_task import _static_checks
    from robocasa_relations.task_config import load_task_config

    path = Path("src/robocasa_relations/task_configs/mobile_can_in_bowl.yaml")
    assert _static_checks(load_task_config(path), path) == []
