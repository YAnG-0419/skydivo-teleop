from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

ArmSide = Literal["left", "right"]
ArmState = Literal["idle", "clutched", "aligning", "engaged", "paused"]
SessionPhase = Literal["idle", "running", "paused", "stopped"]
AcquireMode = Literal["exclusive", "handoff", "takeover"]
EpisodeOutcome = Literal["success", "fail", "aborted", "discard"]
TriggerKind = Literal[
    "clutch_hold",
    "clutch_release",
    "clutch_toggle",
    "episode_start",
    "episode_success",
    "episode_discard",
    "takeover",
    "stop",
    "mode_next",
]


@dataclass(frozen=True, slots=True)
class Pose:
    """Rigid-body 3D pose with xyzw unit quaternion convention."""

    frame_id: str
    x: float
    y: float
    z: float
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def quaternion_xyzw(self) -> np.ndarray:
        return np.array([self.qx, self.qy, self.qz, self.qw], dtype=np.float64)

    def is_valid(self) -> bool:
        vals = (self.x, self.y, self.z, self.qx, self.qy, self.qz, self.qw)
        if not self.frame_id or not all(math.isfinite(v) for v in vals):
            return False
        norm = math.sqrt(
            self.qx * self.qx
            + self.qy * self.qy
            + self.qz * self.qz
            + self.qw * self.qw
        )
        return norm >= 1e-12

    @classmethod
    def from_arrays(cls, frame_id: str, pos: np.ndarray, quat_xyzw: np.ndarray) -> Pose:
        return cls(
            frame_id=frame_id,
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            qx=float(quat_xyzw[0]),
            qy=float(quat_xyzw[1]),
            qz=float(quat_xyzw[2]),
            qw=float(quat_xyzw[3]),
        )


@dataclass(frozen=True, slots=True)
class ArmInputSample:
    """Single read-only arm controller reading in operator coordinates."""

    side: ArmSide
    pose: Pose
    gripped: bool
    stamp_s: float
    raw_grip: float | None = None


@dataclass(frozen=True, slots=True)
class HandInputSample:
    """Single read-only dexterous hand reading in radians."""

    side: ArmSide
    joint_names: tuple[str, ...]
    positions: tuple[float, ...]
    stamp_s: float


@dataclass(frozen=True, slots=True)
class TriggerEvent:
    """Discrete operator command emitted by a foot pedal, keyboard, VR button, or UI."""

    kind: TriggerKind
    stamp_s: float
    side: ArmSide | None = None
    source: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))


@dataclass(frozen=True, slots=True)
class RobotStateSnapshot:
    """Minimal read-only robot state needed by TeleopSession for clutch anchoring."""

    arm_poses: Mapping[str, Pose] = field(default_factory=dict)
    hand_positions: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    stamp_s: float = 0.0


@dataclass(frozen=True, slots=True)
class TeleopCommand:
    """Single heterogeneous robot-space servo target dispatched to a ControlSink."""

    arm_poses: Mapping[str, Pose] = field(default_factory=dict)
    hand_joints: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    ttl_s: float = 0.15
    max_linear_step_m: float | None = None
    max_angular_step_rad: float | None = None
    max_joint_step_rad: float | None = None

    def is_empty(self) -> bool:
        return not self.arm_poses and not self.hand_joints
