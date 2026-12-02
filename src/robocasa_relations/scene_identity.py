"""Stable identifiers shared by dataset geometry and scene graph labels."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def scene_identifier(scene: Mapping[str, Any]) -> str:
    """Hash a validated scene mapping, excluding only its episode seed."""
    identity = {key: value for key, value in scene.items() if key != "seed"}
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
