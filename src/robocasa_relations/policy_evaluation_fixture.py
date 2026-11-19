"""Checkpoint-backed constant policy for evaluation-interface smoke tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class ConstantCheckpointPolicy:
    """Emit a fixed native action; this is not a learned-policy baseline."""

    def __init__(self, input_spec: dict[str, Any], action: np.ndarray):
        """Hold the declared input contract and fixed checkpoint action."""
        self.input_spec = input_spec
        self.action = action

    @classmethod
    def load_checkpoint(cls, path: Path) -> ConstantCheckpointPolicy:
        """Load the JSON checkpoint once for deterministic inference."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            input_spec=payload["input_spec"],
            action=np.asarray(payload["action"], dtype=np.float32),
        )

    def reset_episode(self) -> None:
        """A constant policy has no recurrent state."""

    def act(self, observation: dict[str, Any]) -> np.ndarray:
        """Return the checkpoint action without inspecting task state."""
        return self.action.copy()
