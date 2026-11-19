"""Failure classes of collection attempts, read from worker events and slot logs.

A failed attempt ends its slot-log segment with "Collected 0/1 successful
demonstrations", so the k-th such terminator belongs to the slot's k-th failed event
and the last error line before it names the failure.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any

ALREADY_SATISFIED = "already_satisfied"
GRASP = "grasp"
PLANNING_PLACEMENT = "planning_placement"
PLANNING_LIFT = "planning_lift"
TIMEOUT = "timeout"
INVALID_DEPTH = "invalid_depth"
PLACEMENT = "placement"
POSTCONDITION = "postcondition"
COMPLETION_CHECK = "completion_check"
NOT_VISIBLE = "not_visible"
PRECONDITION_REACH = "precondition_reach"
OTHER = "other"
FAILURE_CLASSES = (
    ALREADY_SATISFIED,
    GRASP,
    PLANNING_PLACEMENT,
    PLANNING_LIFT,
    PLACEMENT,
    POSTCONDITION,
    COMPLETION_CHECK,
    NOT_VISIBLE,
    PRECONDITION_REACH,
    TIMEOUT,
    INVALID_DEPTH,
    OTHER,
)
ERROR_LINE = re.compile(
    r"^(?:[\w.]*(?:Error|Exception|Failure)): .*$|^RuntimeError: .*$", re.M
)
TERMINATOR = "Collected 0/1 successful"
PLACEMENT_STAGES = (
    "constrained placement",
    "planned transport",
    "align above target",
    "constrained retreat",
)


def classify(text: str, timed_out: bool = False) -> str:
    """Map an attempt's error text (and timeout flag) to a failure class."""
    if timed_out:
        return TIMEOUT
    if "already satisfied" in text:
        return ALREADY_SATISFIED
    if "Invalid raw depth" in text:
        return INVALID_DEPTH
    if "slipped" in text or "grasp" in text or "'close gripper'" in text:
        return GRASP
    if "constrained lift" in text:
        return PLANNING_LIFT
    if any(stage in text for stage in PLACEMENT_STAGES):
        return PLANNING_PLACEMENT
    if "Destination is out of the robot's reach" in text:
        return PRECONDITION_REACH
    if "is false at completion state" in text:
        return COMPLETION_CHECK
    if "is not visible in any" in text:
        return NOT_VISIBLE
    if "Postcondition failed" in text:
        return POSTCONDITION
    if "Could not find" in text or "outside the" in text:
        return PLACEMENT
    return OTHER


def attempt_records(run_root: Path) -> list[dict[str, Any]]:
    """One record per finished attempt: its event plus ``error`` and ``failure_class``.

    Successful attempts have an empty error and class.
    """
    events: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for path in glob.glob(str(run_root / "events/*.jsonl")):
        with open(path) as stream:
            for line in stream:
                event = json.loads(line)
                events.setdefault((event["worker"], event["slot"]), []).append(event)
    records = []
    for (worker, slot), slot_events in events.items():
        log_path = run_root / f"logs/{worker}_slot{slot}.log"
        log = log_path.read_text(errors="replace") if log_path.is_file() else ""
        chunks = log.split(TERMINATOR)[:-1]
        failed = [
            event
            for event in sorted(slot_events, key=lambda item: item["ts"])
            if not event["success"] and event["return_code"] == 1
        ]
        texts = {}
        for event, chunk in zip(failed, chunks):
            errors = [
                line
                for line in ERROR_LINE.findall(chunk)
                if line.split(": ", 1)[-1].strip()
            ]
            texts[id(event)] = errors[-1] if errors else ""
        for event in slot_events:
            text = texts.get(id(event), "")
            failure = ""
            if not event["success"]:
                failure = classify(text, bool(event.get("timed_out")))
            records.append({**event, "error": text, "failure_class": failure})
    return records
