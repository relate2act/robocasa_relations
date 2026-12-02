"""Typed loading and validation for frozen task suites."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from robocasa_relations.task_config import TaskConfig, TaskConfigError, load_task_config

TASK_SUITE_DIRECTORY = Path(__file__).parent / "task_suites"
SUPPORTED_SUFFIXES = {".yaml", ".yml"}


class TaskSuiteConfigError(ValueError):
    """Raised when a task-suite manifest is malformed or inconsistent."""


class TaskTier(str, Enum):
    """Validation tiers supported by a task-suite manifest."""

    CORE = "core"
    STRETCH = "stretch"


@dataclass(frozen=True)
class TaskSuiteEntry:
    """One task and its validation tier within a frozen suite."""

    task: str
    tier: TaskTier
    task_config: TaskConfig


@dataclass(frozen=True)
class TaskSuiteConfig:
    """A validated ordered collection of bundled task configurations."""

    name: str
    tasks: tuple[TaskSuiteEntry, ...]

    def select(self, tier: TaskTier | None = None) -> tuple[TaskSuiteEntry, ...]:
        """Return every entry or only entries in the requested tier."""
        if tier is None:
            return self.tasks
        return tuple(entry for entry in self.tasks if entry.tier is tier)


def resolve_task_suite(suite: str | Path) -> Path:
    """Resolve an existing path or a bundled task-suite manifest name."""
    path = Path(suite).expanduser()
    if path.is_file():
        return path
    if path.parent != Path("."):
        raise TaskSuiteConfigError(f"Task-suite manifest does not exist: '{path}'")

    candidates = (
        [TASK_SUITE_DIRECTORY / path.name]
        if path.suffix
        else [
            TASK_SUITE_DIRECTORY / f"{path.name}{suffix}"
            for suffix in (".yaml", ".yml")
        ]
    )
    matches = [candidate for candidate in candidates if candidate.is_file()]
    if not matches:
        raise TaskSuiteConfigError(
            f"Unknown task suite '{suite}'. Expected a path or a manifest name in "
            f"'{TASK_SUITE_DIRECTORY}'"
        )
    return matches[0]


def load_task_suite(suite: str | Path) -> TaskSuiteConfig:
    """Load a YAML manifest and validate every referenced task."""
    path = resolve_task_suite(suite)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise TaskSuiteConfigError(
            f"Unsupported task-suite extension '{path.suffix}'. Expected YAML"
        )
    try:
        with path.open(encoding="utf-8") as suite_file:
            raw_manifest = yaml.safe_load(suite_file)
    except (OSError, yaml.YAMLError) as error:
        raise TaskSuiteConfigError(
            f"Could not load task-suite manifest '{path}': {error}"
        ) from error
    return _parse_task_suite(raw_manifest)


def _parse_task_suite(data: Any) -> TaskSuiteConfig:
    if not isinstance(data, dict):
        raise TaskSuiteConfigError("Task-suite manifest must contain a mapping")
    _reject_unknown_keys(data, {"name", "tasks"}, "task-suite manifest")
    name = _require_nonempty_string(data, "name", "task-suite manifest")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise TaskSuiteConfigError("task-suite field 'tasks' must be a non-empty list")

    entries: list[TaskSuiteEntry] = []
    seen_tasks: set[str] = set()
    for index, raw_entry in enumerate(raw_tasks):
        context = f"task-suite entry at index {index}"
        if not isinstance(raw_entry, dict):
            raise TaskSuiteConfigError(f"{context} must be a mapping")
        _reject_unknown_keys(raw_entry, {"task", "tier"}, context)
        task = _require_nonempty_string(raw_entry, "task", context)
        if task in seen_tasks:
            raise TaskSuiteConfigError(f"Duplicate task-suite task: '{task}'")
        raw_tier = _require_nonempty_string(raw_entry, "tier", context)
        try:
            tier = TaskTier(raw_tier)
        except ValueError as error:
            supported = ", ".join(item.value for item in TaskTier)
            raise TaskSuiteConfigError(
                f"Unsupported tier {raw_tier!r} in {context}. Expected: {supported}"
            ) from error
        try:
            task_config = load_task_config(task)
        except TaskConfigError as error:
            raise TaskSuiteConfigError(
                f"Invalid task reference '{task}' in {context}: {error}"
            ) from error
        if task_config.name != task:
            raise TaskSuiteConfigError(
                f"Task reference '{task}' loads config named '{task_config.name}'"
            )
        entries.append(TaskSuiteEntry(task, tier, task_config))
        seen_tasks.add(task)
    return TaskSuiteConfig(name=name, tasks=tuple(entries))


def _reject_unknown_keys(data: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(data).difference(allowed))
    if unknown:
        raise TaskSuiteConfigError(
            f"Unknown field(s) in {context}: {', '.join(unknown)}"
        )


def _require_nonempty_string(data: dict[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TaskSuiteConfigError(
            f"{context} field '{key}' must be a non-empty string"
        )
    return value
