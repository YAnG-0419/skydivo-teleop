from __future__ import annotations

from collections.abc import Sequence
import math

from stator_teleop.core import (
    SHARPA_UNPREFIXED_JOINTS,
    ArmInputSample,
    ArmSide,
    HandInputSample,
    HumanHandFrame,
    Pose,
)
from stator_teleop.mapping import make_synthetic_human_hand_frame

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_SHARPA_FLEX_MASK: tuple[float, ...] = tuple(
    0.0 if joint.endswith("_AA") else 1.0 for joint in SHARPA_UNPREFIXED_JOINTS
)


def _validate_sides(sides: Sequence[ArmSide]) -> tuple[ArmSide, ...]:
    validated: list[ArmSide] = []
    for side in sides:
        if side not in _VALID_SIDES:
            raise ValueError(f"Unknown side {side!r}; expected one of {_VALID_SIDES!r}")
        if side not in validated:
            validated.append(side)
    return tuple(validated)


class SyntheticArmInput:
    """Deterministic read-only circular figure-of-motion arm input for testing and sim."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        radius: float = 0.03,
        period_s: float = 6.0,
        yaw: float = 0.15,
        frame_id: str = "torso",
        gripped: bool = True,
    ) -> None:
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("radius must be finite and >= 0.0")
        if not math.isfinite(period_s) or period_s <= 0.0:
            raise ValueError("period_s must be finite and > 0.0")
        if not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        if not frame_id:
            raise ValueError("frame_id must be non-empty")

        self._sides = _validate_sides(sides)
        self._radius = float(radius)
        self._period_s = float(period_s)
        self._yaw = float(yaw)
        self._frame_id = frame_id
        self._gripped = bool(gripped)
        self._t0: float | None = None

    @property
    def name(self) -> str:
        return "synthetic_arm"

    def start(self) -> None:
        self._t0 = None

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        if not math.isfinite(now_s):
            return {}
        now_f = float(now_s)
        if self._t0 is None:
            self._t0 = now_f

        elapsed = max(0.0, now_f - self._t0)
        phase = 2.0 * math.pi * elapsed / self._period_s
        yaw_t = self._yaw * math.sin(phase)
        pose = Pose(
            frame_id=self._frame_id,
            x=self._radius * math.cos(phase),
            y=0.0,
            z=self._radius * math.sin(phase),
            qx=0.0,
            qy=0.0,
            qz=math.sin(0.5 * yaw_t),
            qw=math.cos(0.5 * yaw_t),
        )
        raw_grip = 1.0 if self._gripped else 0.0
        return {
            side: ArmInputSample(
                side=side,
                pose=pose,
                gripped=self._gripped,
                stamp_s=now_f,
                raw_grip=raw_grip,
            )
            for side in self._sides
        }

    def close(self) -> None:
        self._t0 = None


class SyntheticHandInput:
    """Deterministic read-only smooth flexion wave hand input across 22 Sharpa joints."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        amplitude: float = 0.35,
        period_s: float = 4.0,
    ) -> None:
        if not math.isfinite(amplitude) or amplitude < 0.0:
            raise ValueError("amplitude must be finite and >= 0.0")
        if not math.isfinite(period_s) or period_s <= 0.0:
            raise ValueError("period_s must be finite and > 0.0")

        self._sides = _validate_sides(sides)
        self._amplitude = float(amplitude)
        self._period_s = float(period_s)
        self._t0: float | None = None

    @property
    def name(self) -> str:
        return "synthetic_hand"

    def start(self) -> None:
        self._t0 = None

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        if not math.isfinite(now_s):
            return {}
        now_f = float(now_s)
        if self._t0 is None:
            self._t0 = now_f

        elapsed = max(0.0, now_f - self._t0)
        wave = (
            0.5
            * self._amplitude
            * (1.0 - math.cos(2.0 * math.pi * elapsed / self._period_s))
        )
        positions = tuple(scale * wave for scale in _SHARPA_FLEX_MASK)
        return {
            side: HandInputSample(
                side=side,
                joint_names=SHARPA_UNPREFIXED_JOINTS,
                positions=positions,
                stamp_s=now_f,
            )
            for side in self._sides
        }

    def close(self) -> None:
        self._t0 = None


class SyntheticSkeletonHandInput:
    """Deterministic read-only 25-keypoint HumanHandFrame wave for skeleton retargeters."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        max_curl: float = 0.75,
        period_s: float = 4.0,
    ) -> None:
        if not math.isfinite(max_curl) or not (0.0 <= max_curl <= 1.0):
            raise ValueError("max_curl must be finite and in [0.0, 1.0]")
        if not math.isfinite(period_s) or period_s <= 0.0:
            raise ValueError("period_s must be finite and > 0.0")
        self._sides = _validate_sides(sides)
        self._max_curl = float(max_curl)
        self._period_s = float(period_s)
        self._t0: float | None = None

    @property
    def name(self) -> str:
        return "synthetic_skeleton_hand"

    def start(self) -> None:
        self._t0 = None

    def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
        if not math.isfinite(now_s):
            return {}
        now_f = float(now_s)
        if self._t0 is None:
            self._t0 = now_f
        elapsed = max(0.0, now_f - self._t0)
        curl = (
            0.5
            * self._max_curl
            * (1.0 - math.cos(2.0 * math.pi * elapsed / self._period_s))
        )
        return {
            side: make_synthetic_human_hand_frame(side, curl=curl, stamp_s=now_f)
            for side in self._sides
        }

    def close(self) -> None:
        self._t0 = None
