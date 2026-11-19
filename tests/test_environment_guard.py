from pathlib import Path

import pytest

from robocasa_relations.environment_guard import REQUIRED_COMMITS, check_environment

ROOT = Path("/envs")


def locate_pinned(package: str) -> Path:
    return ROOT / f"{package}_upstream"


def head_pinned(checkout: Path) -> str:
    package = checkout.name.removesuffix("_upstream")
    return REQUIRED_COMMITS[package] + "0" * 32


def test_pinned_public_checkouts_pass() -> None:
    check_environment(locate_pinned, head_pinned)


def test_a_package_that_is_not_a_git_checkout_is_rejected() -> None:
    def head(checkout: Path) -> str:
        return "" if checkout.name == "robocasa_upstream" else head_pinned(checkout)

    with pytest.raises(ImportError, match="robocasa resolves to .* not a git checkout"):
        check_environment(locate_pinned, head)


def test_a_checkout_at_another_commit_is_rejected() -> None:
    def head(checkout: Path) -> str:
        return "deadbeef" + "0" * 32

    with pytest.raises(ImportError, match="robosuite at .* is deadbeef, not 5ce6643f"):
        check_environment(locate_pinned, head)
