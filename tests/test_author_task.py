"""Focused tests for the two-YAML authoring workflow."""

import json
from pathlib import Path

import pytest
import yaml

from robocasa_relations.scripts import author_task

STARTER = (
    Path(__file__).parents[1] / "src/robocasa_relations/examples/authoring/task.yaml"
)


def test_starter_pair_loads_and_has_no_static_relation_errors() -> None:
    task = author_task.load_task_config(STARTER)

    assert len(task.commands) == 2
    assert author_task._static_checks(task, STARTER) == []


def test_in_relation_rejects_non_receptacle_target(tmp_path: Path) -> None:
    raw = yaml.safe_load(STARTER.read_text(encoding="utf-8"))
    raw["scene_name"] = str(STARTER.parent / "scene.yaml")
    raw["commands"][0]["target"] = "boxed_drink"
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    report = author_task.validate_task(task_path, 1)

    assert report["success"] is False
    assert report["diagnostics"][0]["kind"] == "relation_incompatibility"
    assert report["diagnostics"][0]["field"] == "commands[0].target"
    assert report["preflight"] is None


def test_schema_error_includes_command_context(tmp_path: Path) -> None:
    raw = yaml.safe_load(STARTER.read_text(encoding="utf-8"))
    raw["scene_name"] = str(STARTER.parent / "scene.yaml")
    raw["commands"][0]["relation"] = "diagonal"
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    report = author_task.validate_task(task_path, 1)

    assert report["success"] is False
    assert report["diagnostics"][0]["field"] == "commands[0]"
    assert "Unsupported relation" in report["diagnostics"][0]["message"]


def test_unknown_field_names_the_field(tmp_path: Path) -> None:
    raw = yaml.safe_load(STARTER.read_text(encoding="utf-8"))
    raw["surprise"] = True
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    report = author_task.validate_task(task_path, 1)

    assert report["diagnostics"][0]["field"] == "surprise"


def test_invalid_scene_error_points_to_scene_file(tmp_path: Path) -> None:
    scene = yaml.safe_load((STARTER.parent / "scene.yaml").read_text(encoding="utf-8"))
    scene["objects"][0]["type"] = "unknown_category"
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(yaml.safe_dump(scene), encoding="utf-8")
    task_path = tmp_path / "task.yaml"
    task_path.write_text(STARTER.read_text(encoding="utf-8"), encoding="utf-8")

    report = author_task.validate_task(task_path, 1)

    assert report["success"] is False
    assert report["diagnostics"][0]["file"] == str(scene_path)
    assert report["diagnostics"][0]["field"] == "objects.can"


def test_preflight_and_oracle_failures_are_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        author_task,
        "_preflight",
        lambda task, seed, preview_path: {
            "success": True,
            "seed": seed,
            "contacts": [],
            "invisible_objects": [],
        },
    )
    monkeypatch.setattr(
        author_task,
        "run_pick_place_plan",
        lambda task, seed: {
            "success": False,
            "steps": [
                {
                    "success": False,
                    "failure": {"stage": "planning", "reason": "unreachable"},
                }
            ],
        },
    )

    report = author_task.validate_task(STARTER, 2, probe=True)

    assert report["preflight"]["success"] is True
    assert report["oracle_probe"]["success"] is False
    assert report["diagnostics"][0]["kind"] == "oracle_reachability"
    assert report["timings_seconds"]["oracle_probe"] >= 0


def test_workspace_failure_skips_oracle_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        author_task,
        "_preflight",
        lambda task, seed, preview_path: {
            "success": False,
            "seed": seed,
            "error": "Object is outside the configured workspace",
        },
    )
    report = author_task.validate_task(STARTER, 2, probe=True)

    assert report["diagnostics"][0]["kind"] == "workspace"
    assert report["oracle_probe"] is None


def test_run_writes_bundle_and_records_accepted_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        author_task,
        "validate_task",
        lambda task, seed, preview_path, probe: {"success": True, "seed": seed},
    )

    def collect(
        task: Path, output: Path, count: int, seed: int, **kwargs: object
    ) -> int:
        assert author_task.load_task_config(task).scene_name == "scene.yaml"
        output.mkdir()
        Path(kwargs["attempt_log"]).write_text(
            json.dumps({"seed": seed, "success": True}) + "\n",
            encoding="utf-8",
        )
        return count

    monkeypatch.setattr(author_task, "collect_task_demos", collect)
    bundle = tmp_path / "bundle"

    manifest = author_task.run_workflow(STARTER, bundle, 7, 1)

    assert manifest["status"] == "complete"
    assert manifest["accepted_seeds"] == [7]
    assert (bundle / "scene.yaml").is_file()
    assert (bundle / "task.yaml").is_file()
    assert "replay_task_demo" in (bundle / "REPLAY.md").read_text(encoding="utf-8")
