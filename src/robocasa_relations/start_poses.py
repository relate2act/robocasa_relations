"""Named robot start poses for the generated scenes."""

from __future__ import annotations

RETRACTED_START_JOINTS: tuple[float, ...] = (
    -0.131111,
    -0.877129,
    -0.124383,
    -1.672431,
    -0.132905,
    0.803615,
    0.377359,
)
"""Panda joints with the gripper raised and pulled back over the base.

Derived on 2026-10-28 by damped-least-squares inverse kinematics from the configured
start joints
``(-0.085558, 0.231276, -0.066809, -1.315765, 0.015312, 1.546556, 0.530547)`` to a
gripper position 0.10 m ahead of the robot base and 0.50 m above the counter top
(forward 0.10, lateral -0.09, up 1.42 m from the base) with the gripper pointing
straight down and the configured gripper yaw. The target is met within 0.1 mm, the
joints are inside their limits and the robot has no penetrating contacts in the
layout-12 kitchen.
The configured start puts the gripper 0.62 m ahead and 0.29 m above the counter, over
the near part of the placement box; this pose takes it out of the box. The oracle's
first command succeeds from it on the three smoke tasks (apple in basket, can on
digital scale, apple on plate; layout 12), at about 100 more control steps (5 s) per
command than from the configured start.
"""

RETRACTED_TILTED_START_JOINTS: tuple[float, ...] = (
    -0.230118,
    -1.279748,
    -0.224775,
    -2.050566,
    0.135928,
    1.396574,
    0.406871,
)
"""Retracted pose whose wrist camera looks at the placement box. UNUSABLE.

Do not use as a start pose: the oracle captures its gripper reference orientation from
the start pose and keeps the gripper within 20 degrees of it for the whole episode, so
the 40 degree tilt is locked in. Every command then pays the extra planning cost (3-step
episode: 2017 steps vs 865 from the configured start) and every grasp is tilted. Kept
only to document the experiment.

Derived on 2026-10-28 by the same inverse kinematics, aiming the wrist camera, with the
gripper at the same place as :data:`RETRACTED_START_JOINTS` (0.10 m ahead of the base,
0.50 m above the counter top) but with the wrist camera's optical axis aimed at the
counter at the placement box centre (0.5837 m ahead of the base): the axis hits it at
(0.584, 0.000) m from the base, 40.4 degrees from vertical, with the camera 0.61 m above
the counter. The gripper axis is tilted the same 40 degrees forward. Target met within
0.04 mm, joints inside their limits, no penetrating contacts (layout-12 kitchen). The
straight-down pose points the wrist camera at the robot's own base, which ruins the
recorded wrist view; this one shows the box.
"""

EDGE_DOWN_START_JOINTS: tuple[float, ...] = (
    -0.107849,
    -0.477824,
    -0.083674,
    -1.942342,
    -0.038645,
    1.465959,
    0.494537,
)
"""Hand at the box's near edge, low, pointing straight down.

Derived on 2026-10-28 by the same inverse kinematics (height 0.35, forward 0.38):
gripper 0.38 m ahead of the base (the near edge of the placement box), 0.35 m
above the counter top, pointing straight down, configured gripper yaw. Target met within
0.1 mm, joints inside their limits, no penetrating contacts (layout-12 kitchen). The
wrist camera (0.45 m above the counter) gives a close top-down view of the near part of
the box, and the arm stays at the box's near edge instead of over it.
"""

START_POSES: dict[str, tuple[float, ...] | None] = {
    "configured": None,
    "retracted": RETRACTED_START_JOINTS,
    "retracted_tilted": RETRACTED_TILTED_START_JOINTS,
    "edge_down": EDGE_DOWN_START_JOINTS,
}
