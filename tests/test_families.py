"""Order, train-added and composition families."""

from pathlib import Path

import pytest
import yaml

from robocasa_relations.families import (
    COMPOSITION_FAMILY,
    ORDER_FAMILY,
    all_family_tasks,
    build_family_demo_configs,
    composition_tasks,
    family_manifest,
    held_out_orders,
    order_family_tasks,
    train_added_tasks,
    trained_orders,
)
from robocasa_relations.manifest import validate_manifest
from robocasa_relations.scene_config import SceneConfig
from robocasa_relations.seed_indices import TASK_SEED_INDICES
from robocasa_relations.suite import (
    generate_task,
    list_base_tasks,
)
from robocasa_relations.task_config import load_task_config


def test_family_sizes_match_the_task_list() -> None:
    assert len(order_family_tasks()) == 11
    assert len(train_added_tasks()) == 2
    assert len(composition_tasks()) == 16
    assert len({task.name for task in all_family_tasks()}) == len(all_family_tasks())


def test_order_task_reorders_the_source_commands() -> None:
    task = next(
        task
        for task in order_family_tasks()
        if task.name == "3step_apple_place_setting__order_120"
    )
    source = yaml.safe_load(
        (
            Path("src/robocasa_relations/task_configs")
            / "3step_apple_place_setting.yaml"
        ).read_text()
    )["commands"]

    assert list(task.commands) == [source[1], source[2], source[0]]


def test_held_out_orders_exclude_trained_ones() -> None:
    assert trained_orders("3step_unpack_groceries") == ["102"]
    assert set(held_out_orders("3step_unpack_groceries")) == {"120", "201", "210"}
    assert held_out_orders("2step_ketchup_scale_onion_pot_easy") == ["10"]
    assert held_out_orders("1step_apple_in_basket_easy") == []


def test_cooking_prep_has_held_out_orders_and_no_trained_order() -> None:
    assert trained_orders("3step_cooking_prep") == []
    assert held_out_orders("3step_cooking_prep") == ["021", "120", "201", "210"]


def test_manifest_lists_held_out_orders_and_composition_triples() -> None:
    rows = {row["name"]: row for row in family_manifest()}

    assert rows["3step_apple_place_setting__order_120"]["held_out_orders"]
    assert rows["comp_can_in_pot"]["triple"] == ["can", "in", "pot"]
    assert rows["comp_can_in_pot"]["object_swap"] is True
    assert rows["3step_fruit_in_bowl_easy"]["family"] == "order_eval"


def test_seed_indices_cover_every_task_and_are_fixed() -> None:
    assert TASK_SEED_INDICES["comp_can_in_pot"] == 125
    assert set(TASK_SEED_INDICES) == {
        *list_base_tasks(),
        *(task.name for task in all_family_tasks()),
    }


@pytest.mark.parametrize("task", all_family_tasks(), ids=lambda task: task.name)
def test_every_family_task_builds_a_valid_demo(task, tmp_path: Path) -> None:
    scene, task_config = build_family_demo_configs(task, "stem", 12, 20, 5)
    (tmp_path / "stem_scene.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    (tmp_path / "stem.yaml").write_text(yaml.safe_dump(task_config, sort_keys=False))

    config = load_task_config(tmp_path / "stem.yaml")

    assert [command.object for command in config.commands] == [
        command["object"] for command in task.commands
    ]
    SceneConfig.from_dict(scene)


def test_composition_demos_are_eval_only_with_ten_scenes(tmp_path: Path) -> None:
    task = composition_tasks()[0]
    entries = generate_task(
        task.name,
        TASK_SEED_INDICES[task.name],
        tmp_path,
        family=COMPOSITION_FAMILY,
        build=lambda stem, layout, style, seed: build_family_demo_configs(
            task, stem, layout, style, seed
        ),
    )

    assert [entry.split for entry in entries] == ["composition"] * 10
    assert validate_manifest(entries) == []


def test_order_demos_have_train_and_val_only(tmp_path: Path) -> None:
    task = order_family_tasks()[0]
    entries = generate_task(
        task.name,
        TASK_SEED_INDICES[task.name],
        tmp_path,
        family=ORDER_FAMILY,
        build=lambda stem, layout, style, seed: build_family_demo_configs(
            task, stem, layout, style, seed
        ),
    )

    assert sum(entry.split == "train" for entry in entries) == 50
    assert sum(entry.split == "val" for entry in entries) == 10
    assert validate_manifest(entries) == []
