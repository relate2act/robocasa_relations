"""Tests of the trial evaluator: summary, asset paths and replayed demonstrations.

The replay test needs the dataset (its root in the environment variable
``ROBOCASA_RELATIONS_ROOT``, with the ``base/test_id`` and ``order`` groups including
``extras/``) and is skipped without it.
Expected outcome: replaying the recorded actions of a ``test_id`` episode completes its
commands in order (the open-loop replays of the published demonstrations succeed in
about 98 % of the scenes; these two do), and the same replay judged in a held-out
order fails, because the first command it completes leaves the second one's object
already placed and never grasped again.
"""

import os
from pathlib import Path

import pytest

from robocasa_relations import trial_evaluation

RELEASE_ROOT = Path(os.environ.get("ROBOCASA_RELATIONS_ROOT", "/nonexistent"))


def _record(commands: int, success: bool, fraction: float) -> dict:
    return {
        "commands": [{}] * commands,
        "success": success,
        "subtask_fraction": fraction,
    }


def test_summary_reports_rates_overall_and_per_command_count() -> None:
    records = [_record(1, True, 1.0), _record(1, False, 0.0), _record(3, False, 2 / 3)]
    summary = trial_evaluation.summarize(records)
    assert summary["all"]["trials"] == 3
    assert summary["all"]["success_rate"] == pytest.approx(1 / 3)
    assert summary["by_command_count"]["1"]["success_rate"] == 0.5
    assert summary["by_command_count"]["3"]["subtask_success"] == pytest.approx(2 / 3)


def test_asset_roots_resolve_the_placeholder_and_recorded_package_paths() -> None:
    roots = trial_evaluation.parse_asset_roots(["robocasa=/opt/robocasa"])
    xml = (
        '<mesh file="$PKG_ROOT/robocasa/models/assets/a.obj"/>'
        '<mesh file="/recorded/prefix/robocasa/models/assets/b.obj"/>'
        '<mesh file="$PKG_ROOT/robosuite/models/assets/c.stl"/>'
    )
    assert trial_evaluation.remap_asset_paths(xml, roots) == (
        '<mesh file="/opt/robocasa/models/assets/a.obj"/>'
        '<mesh file="/opt/robocasa/models/assets/b.obj"/>'
        '<mesh file="$PKG_ROOT/robosuite/models/assets/c.stl"/>'
    )
    with pytest.raises(ValueError):
        trial_evaluation.parse_asset_roots(["mujoco=/opt"])


@pytest.mark.skipif(
    not RELEASE_ROOT.exists(), reason="set ROBOCASA_RELATIONS_ROOT to the dataset root"
)
def test_replayed_demonstrations_succeed_and_a_held_out_order_fails(
    tmp_path: Path,
) -> None:
    policy = trial_evaluation.ReplayPolicy(root=RELEASE_ROOT)
    roots = trial_evaluation.parse_asset_roots(["auto"])
    summary = trial_evaluation.evaluate_split(
        RELEASE_ROOT,
        "test_id",
        policy,
        tmp_path,
        asset_roots=roots,
        trial_names=[
            "1step_apple_in_basket_easy__d060",
            "2step_ketchup_scale_onion_pot_easy__d060",
        ],
    )
    assert summary["all"]["successes"] == 2
    held_out = trial_evaluation.evaluate_split(
        RELEASE_ROOT,
        "order",
        policy,
        tmp_path,
        asset_roots=roots,
        trial_names=["2step_ketchup_scale_onion_pot_easy__heldout_10__d060"],
    )
    assert held_out["all"]["successes"] == 0
