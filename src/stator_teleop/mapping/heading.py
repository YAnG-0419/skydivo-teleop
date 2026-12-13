from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import numpy as np

from stator_teleop.core.types import Pose

from .se3 import quat_multiply, quat_normalize, quat_rotate_vec

HeadingCalibrationState = Literal["uncalibrated", "awaiting_release", "ready"]
HeadingCalibrationKey = Literal["A", "B"]
HeadingCalibrationEvent = Literal[
    "first_a_required",
    "a_held_at_start",
    "grips_held",
    "invalid_head",
    "captured_release_button",
    "ready",
    "recalibrating",
]

_FORWARD_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float64)


class PicoHeadingCalibrator:
    """Pure yaw-only heading alignment state machine for PICO headset/controllers.

    Initial calibration captures headset yaw on a rising edge of button ``A`` once
    grips are neutral, then becomes ``ready`` after ``A`` is released. While ``ready``,
    a rising edge of button ``B`` clears the yaw transform and enters recalibration,
    which captures on the next rising edge of ``B`` and resumes ``ready`` on release.
    """

    def __init__(
        self,
        *,
        grip_neutral_threshold: float = 0.35,
        min_horizontal_forward: float = 0.25,
    ) -> None:
        if not math.isfinite(grip_neutral_threshold) or grip_neutral_threshold < 0.0:
            raise ValueError("grip_neutral_threshold must be finite and >= 0.0")
        if (
            not math.isfinite(min_horizontal_forward)
            or min_horizontal_forward <= 0.0
            or min_horizontal_forward > 1.0
        ):
            raise ValueError("min_horizontal_forward must be finite and in (0.0, 1.0]")

        self._grip_neutral_threshold = float(grip_neutral_threshold)
        self._min_horizontal_forward = float(min_horizontal_forward)
        self._state: HeadingCalibrationState = "uncalibrated"
        self._active_key: HeadingCalibrationKey = "A"
        self._rotation_xyzw: np.ndarray | None = None
        self._first_frame = True
        self._prev_a = False
        self._prev_b = False

    @property
    def state(self) -> HeadingCalibrationState:
        return self._state

    @property
    def ready(self) -> bool:
        return self._state == "ready" and self._rotation_xyzw is not None

    @property
    def active_key(self) -> HeadingCalibrationKey:
        return self._active_key

    @property
    def rotation_xyzw(self) -> tuple[float, float, float, float] | None:
        if self._rotation_xyzw is None:
            return None
        return (
            float(self._rotation_xyzw[0]),
            float(self._rotation_xyzw[1]),
            float(self._rotation_xyzw[2]),
            float(self._rotation_xyzw[3]),
        )

    def reset(self) -> None:
        self._state = "uncalibrated"
        self._active_key = "A"
        self._rotation_xyzw = None
        self._first_frame = True
        self._prev_a = False
        self._prev_b = False

    def _grips_neutral(self, grips: Sequence[float]) -> bool:
        for raw in grips:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return False
            if (
                not math.isfinite(val)
                or val < 0.0
                or val > self._grip_neutral_threshold
            ):
                return False
        return True

    def _capture_yaw_quaternion(
        self, head_orientation_xyzw: Sequence[float] | None
    ) -> np.ndarray | None:
        if head_orientation_xyzw is None:
            return None
        try:
            q_head = quat_normalize(np.asarray(head_orientation_xyzw, dtype=np.float64))
        except (TypeError, ValueError):
            return None

        fwd = quat_rotate_vec(q_head, _FORWARD_AXIS)
        hx = float(fwd[0])
        hy = float(fwd[1])
        horiz_norm = math.hypot(hx, hy)
        if not math.isfinite(horiz_norm) or horiz_norm < self._min_horizontal_forward:
            return None

        yaw = math.atan2(hy, hx)
        half = -0.5 * yaw
        return np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)

    def observe(
        self,
        a_down: bool,
        b_down: bool,
        grips: Sequence[float],
        head_orientation_xyzw: Sequence[float] | None,
    ) -> HeadingCalibrationEvent | None:
        """Advance calibration state machine from current button, grip, and head state."""
        a = bool(a_down)
        b = bool(b_down)

        if self._first_frame:
            self._first_frame = False
            self._prev_a = a
            self._prev_b = b
            if a:
                return "a_held_at_start"
            if b:
                return "first_a_required"
            return None

        a_rising = a and not self._prev_a
        b_rising = b and not self._prev_b
        self._prev_a = a
        self._prev_b = b

        if self._state == "ready":
            if b_rising:
                self._rotation_xyzw = None
                self._active_key = "B"
                self._state = "uncalibrated"
                return "recalibrating"
            return None

        if self._state == "awaiting_release":
            active_down = a if self._active_key == "A" else b
            if not active_down and self._grips_neutral(grips):
                self._state = "ready"
                self._active_key = "B"
                return "ready"
            return None

        # self._state == "uncalibrated"
        if self._active_key == "A":
            if a_rising:
                return self._try_capture(grips, head_orientation_xyzw)
            if b_rising:
                return "first_a_required"
            return None

        # Recalibrating with B
        if b_rising:
            return self._try_capture(grips, head_orientation_xyzw)
        return None

    def _try_capture(
        self,
        grips: Sequence[float],
        head_orientation_xyzw: Sequence[float] | None,
    ) -> HeadingCalibrationEvent:
        if not self._grips_neutral(grips):
            return "grips_held"
        yaw_q = self._capture_yaw_quaternion(head_orientation_xyzw)
        if yaw_q is None:
            return "invalid_head"
        self._rotation_xyzw = yaw_q
        self._state = "awaiting_release"
        return "captured_release_button"

    def transform_pose(self, pose: Pose) -> Pose:
        """Rotate a pose's position and orientation by the calibrated yaw quaternion.

        Raises ``RuntimeError`` when heading calibration is not ready.
        """
        if not self.ready or self._rotation_xyzw is None:
            raise RuntimeError("PicoHeadingCalibrator is not ready")
        pos = quat_rotate_vec(self._rotation_xyzw, pose.position())
        quat = quat_normalize(
            quat_multiply(self._rotation_xyzw, pose.quaternion_xyzw())
        )
        return Pose.from_arrays(pose.frame_id, pos, quat)
