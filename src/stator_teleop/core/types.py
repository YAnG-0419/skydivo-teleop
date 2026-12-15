from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

ArmSide = Literal["left", "right"]
ArmControlSpace = Literal["cartesian", "joint"]
JointMappingMode = Literal["absolute", "relative"]
HandUnit = Literal["rad", "normalized"]
ArmState = Literal["idle", "clutched", "aligning", "engaged", "paused"]
SessionPhase = Literal["idle", "connecting", "running", "paused", "stopped"]
ConnectionState = Literal["disconnected", "connecting", "connected", "reconnecting"]
AcquireMode = Literal["exclusive", "handoff", "takeover"]
EpisodeOutcome = Literal["success", "fail", "aborted", "discard"]
EpisodeKind = Literal["nominal", "recovery", "intervention", "calibration"]
RetentionPolicy = Literal["standard", "retain_recovery", "quarantine"]
FaultSeverity = Literal["info", "warn", "error", "critical"]
TriggerKind = Literal[
    "clutch_hold",
    "clutch_release",
    "clutch_toggle",
    "left_clutch_toggle",
    "right_clutch_toggle",
    "hand_clutch_toggle",
    "record_toggle",
    "episode_start",
    "episode_success",
    "episode_discard",
    "takeover",
    "stop",
    "mode_next",
    "recover_arms",
    "teach_toggle",
    "reconnect",
    "hold_toggle",
    "home_hold",
    "home_release",
]

MANUS_25_KEYPOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_metacarpal",
    "thumb_proximal",
    "thumb_distal",
    "thumb_tip",
    "index_metacarpal",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_metacarpal",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "ring_metacarpal",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "pinky_metacarpal",
    "pinky_proximal",
    "pinky_intermediate",
    "pinky_distal",
    "pinky_tip",
)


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
class ArmJointSample:
    """Single read-only joint-space leader arm reading in radians."""

    side: ArmSide
    positions: tuple[float, ...]
    gripped: bool
    stamp_s: float
    joint_names: tuple[str, ...] = ()
    gripper: float | None = None

    def is_valid(self) -> bool:
        if not self.positions or not math.isfinite(self.stamp_s):
            return False
        if self.joint_names and len(self.joint_names) != len(self.positions):
            return False
        if self.gripper is not None and not math.isfinite(self.gripper):
            return False
        return all(math.isfinite(v) for v in self.positions)


ArmInputFrame = ArmInputSample | ArmJointSample


@dataclass(frozen=True, slots=True)
class HandInputSample:
    """Single read-only dexterous hand reading in radians or normalized units."""

    side: ArmSide
    joint_names: tuple[str, ...]
    positions: tuple[float, ...]
    stamp_s: float


@dataclass(frozen=True, slots=True)
class HumanHandFrame:
    """Read-only 3D human hand skeleton frame aligned to MANUS_SHARPA_25_SCHEMA."""

    side: ArmSide
    positions: np.ndarray
    stamp_s: float
    keypoint_names: tuple[str, ...] = MANUS_25_KEYPOINT_NAMES
    orientations_xyzw: np.ndarray | None = None
    schema_id: str = "manus_sharpa_25_v1"
    frame_id: str = "wrist"

    def __post_init__(self) -> None:
        pos = np.array(self.positions, dtype=np.float64, copy=True)
        pos.flags.writeable = False
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "keypoint_names", tuple(self.keypoint_names))
        if self.orientations_xyzw is not None:
            ori = np.array(self.orientations_xyzw, dtype=np.float64, copy=True)
            ori.flags.writeable = False
            object.__setattr__(self, "orientations_xyzw", ori)

    def is_valid(self) -> bool:
        if not math.isfinite(self.stamp_s):
            return False
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            return False
        n = self.positions.shape[0]
        if n == 0 or n != len(self.keypoint_names):
            return False
        if not bool(np.all(np.isfinite(self.positions))):
            return False
        if self.orientations_xyzw is not None:
            if self.orientations_xyzw.shape != (n, 4):
                return False
            if not bool(np.all(np.isfinite(self.orientations_xyzw))):
                return False
        return True


HandInputFrame = HandInputSample | HumanHandFrame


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
class AcquisitionStateEvent:
    """Observed workcell DataAcquisitionService active_acquisition state."""

    run_id: str | None = None
    state: str = "idle"
    episode_uuid: str | None = None


_NON_BLOCKING_FAULT_SEVERITIES: frozenset[str] = frozenset({"info", "warn", "warning"})
_BLOCKING_FAULT_SEVERITIES: frozenset[str] = frozenset({"error", "critical", "fatal"})


@dataclass(frozen=True, slots=True)
class ActiveFault:
    """Structured active fault entry preserving severity for control-plane filtering."""

    alarm_id: str
    severity: FaultSeverity
    origin: str = ""
    title: str = ""

    @property
    def is_blocking(self) -> bool:
        return self.severity in ("error", "critical")

    def format(self) -> str:
        return f"{self.severity}:{self.alarm_id}" if self.severity else self.alarm_id


def is_blocking_fault_string(fault: str) -> bool:
    """Return True unless a formatted fault string explicitly has INFO or WARN severity."""
    text = fault.strip()
    if not text:
        return False
    prefix, sep, _ = text.partition(":")
    if sep:
        sev = prefix.strip().lower()
        if sev in _NON_BLOCKING_FAULT_SEVERITIES:
            return False
        if sev in _BLOCKING_FAULT_SEVERITIES:
            return True
    return True


@dataclass(frozen=True, slots=True)
class RobotStateSnapshot:
    """Minimal read-only robot state needed by TeleopSession for clutch anchoring."""

    arm_poses: Mapping[str, Pose] = field(default_factory=dict)
    hand_positions: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    stamp_s: float = 0.0
    arm_joints: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    server_monotonic_ns: int = 0
    active_faults: tuple[str, ...] = ()
    active_fault_records: tuple[ActiveFault, ...] = ()
    active_run_id: str | None = None

    def blocking_faults(self) -> tuple[str, ...]:
        """Return only ERROR/CRITICAL faults that must block or abort motion (e.g. homing)."""
        if self.active_fault_records:
            return tuple(
                record.format()
                for record in self.active_fault_records
                if record.is_blocking
            )
        return tuple(
            fault for fault in self.active_faults if is_blocking_fault_string(fault)
        )


@dataclass(frozen=True, slots=True)
class TeleopCommand:
    """Single heterogeneous robot-space servo target dispatched to a ControlSink."""

    arm_poses: Mapping[str, Pose] = field(default_factory=dict)
    hand_joints: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    ttl_s: float = 0.15
    max_linear_step_m: float | None = None
    max_angular_step_rad: float | None = None
    max_joint_step_rad: float | None = None
    arm_joints: Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not self.arm_poses and not self.arm_joints and not self.hand_joints
