"""Refuse to run against anything but the pinned public robosuite and robocasa.

Both libraries must be git checkouts at the pinned commits (README, Install). Another
version or a modified fork would silently change scenes, so the package checks which
commit each library resolves to before anything is built.
"""

from __future__ import annotations

import importlib.util
import subprocess
from collections.abc import Callable
from pathlib import Path

REQUIRED_COMMITS = {"robosuite": "5ce6643f", "robocasa": "4f8a298"}


def locate_checkout(package: str) -> Path:
    """Return the repository root of an importable package without importing it."""
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        raise ImportError(f"{package} is not importable")
    return Path(spec.origin).resolve().parent.parent


def read_head(checkout: Path) -> str:
    """Return the commit hash a checkout is at, or "" for a non-git install."""
    if not (checkout / ".git").exists():
        return ""
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def check_environment(
    locate: Callable[[str], Path] = locate_checkout,
    head: Callable[[Path], str] = read_head,
) -> None:
    """Raise ImportError unless robosuite and robocasa are the pinned public ones."""
    problems = []
    for package, commit in REQUIRED_COMMITS.items():
        checkout = locate(package)
        found = head(checkout)
        if not found:
            problems.append(f"{package} resolves to {checkout}, not a git checkout")
        elif not found.startswith(commit):
            problems.append(f"{package} at {checkout} is {found[:8]}, not {commit}")
    if problems:
        raise ImportError(
            "robocasa_relations needs robosuite and robocasa installed from git "
            "checkouts at the pinned commits (README, Install): " + "; ".join(problems)
        )
