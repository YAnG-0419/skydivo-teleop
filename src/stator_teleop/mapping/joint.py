from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from stator_teleop.core.config import JointArmMappingConfig
from stator_teleop.core.types import ArmJointSample, ArmState

from .one_euro import OneEuroVectorFilter


class JointArmMapper:
    """Direct joint-space leader-to-follower mapper with engagement alignment guard."""

    def __init__(
        self,
        config: JointArmMappingConfig,
        dof: int,
        joint_limits: Sequence[tuple[float, float]] = (),
    ) -> None:
        if dof <= 0:
            raise ValueError("JointArmMapper requires dof > 0")
        if (
            not math.isfinite(config.start_align_tol_rad)
            or config.start_align_tol_rad < 0.0
        ):
            raise ValueError("start_align_tol_rad must be finite and >= 0")
        if not math.isfinite(config.slew_rate_rad_s) or config.slew_rate_rad_s < 0.0:
            raise ValueError("slew_rate_rad_s must be finite and >= 0")
        if not math.isfinite(config.input_timeout_s) or config.input_timeout_s <= 0.0:
            raise ValueError("input_timeout_s must be finite and > 0")

        self._limits_low: np.ndarray | None = None
        self._limits_high: np.ndarray | None = None
        if joint_limits:
            if len(joint_limits) != dof:
                raise ValueError(
                    f"joint_limits length {len(joint_limits)} must match dof {dof}"
                )
            lows: list[float] = []
            highs: list[float] = []
            for lo, hi in joint_limits:
                lo_f = float(lo)
                hi_f = float(hi)
                if not math.isfinite(lo_f) or not math.isfinite(hi_f) or lo_f > hi_f:
                    raise ValueError(
                        f"Invalid joint limit pair ({lo!r}, {hi!r}): must be finite with lo <= hi"
                    )
                lows.append(lo_f)
                highs.append(hi_f)
            self._limits_low = np.asarray(lows, dtype=np.float64)
            self._limits_high = np.asarray(highs, dtype=np.float64)

        self.config = config
        self._dof = dof
        self._filter = OneEuroVectorFilter(config.one_euro, dim=dof)
        self._state: ArmState = "clutched"
        self._last_align_error_rad: float | None = None
        self._slew_q: np.ndarray | None = None
        self._last_slew_now_s: float | None = None
        self._last_sample_stamp_s: float | None = None
        self._last_now_s: float | None = None
        self._last_raw_positions: tuple[float, ...] | None = None
        self._last_filtered_q: np.ndarray | None = None

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def state(self) -> ArmState:
        return self._state

    @property
    def last_align_error_rad(self) -> float | None:
        return self._last_align_error_rad

    def _clear_tracking(self) -> None:
        self._last_align_error_rad = None
        self._slew_q = None
        self._last_slew_now_s = None
        self._last_sample_stamp_s = None
        self._last_now_s = None
        self._last_raw_positions = None
        self._last_filtered_q = None
        self._filter.reset()

    def reset(self) -> None:
        self._clear_tracking()
        self._state = "clutched"

    def set_clutched(self) -> None:
        self._clear_tracking()
        self._state = "clutched"

    def set_paused(self) -> None:
        self._clear_tracking()
        self._state = "paused"

    def begin_align(self) -> None:
        self._clear_tracking()
        self._state = "aligning"

    def _clamp(self, q: np.ndarray) -> np.ndarray:
        if self._limits_low is None or self._limits_high is None:
            return q
        return np.clip(q, self._limits_low, self._limits_high)

    def _to_tuple(self, q: np.ndarray) -> tuple[float, ...]:
        clamped = self._clamp(q)
        return tuple(float(v) for v in clamped)

    def _is_sample_valid(self, sample: ArmJointSample | None, now_s: float) -> bool:
        if (
            sample is None
            or not math.isfinite(now_s)
            or not math.isfinite(sample.stamp_s)
        ):
            return False
        age = now_s - sample.stamp_s
        if age < 0.0 or age > self.config.input_timeout_s:
            return False
        if not sample.is_valid():
            return False
        return len(sample.positions) == self._dof

    def _filter_sample(
        self, sample: ArmJointSample, raw_q: np.ndarray, now_s: float
    ) -> np.ndarray:
        if self._last_sample_stamp_s is None or self._last_filtered_q is None:
            filtered = self._filter.filter(raw_q, 0.0)
        elif (
            sample.stamp_s == self._last_sample_stamp_s
            and sample.positions == self._last_raw_positions
        ):
            filtered = self._last_filtered_q
        else:
            dt = sample.stamp_s - self._last_sample_stamp_s
            if dt <= 0.0 and self._last_now_s is not None:
                dt = max(0.0, now_s - self._last_now_s)
            filtered = self._filter.filter(raw_q, dt)

        self._last_sample_stamp_s = float(sample.stamp_s)
        self._last_now_s = float(now_s)
        self._last_raw_positions = sample.positions
        self._last_filtered_q = filtered
        return filtered

    def _engage_at(
        self,
        seed_q: np.ndarray,
        sample: ArmJointSample,
        now_s: float,
    ) -> tuple[float, ...]:
        seeded = self._filter.seed(seed_q)
        self._slew_q = None
        self._last_slew_now_s = None
        self._last_sample_stamp_s = float(sample.stamp_s)
        self._last_now_s = float(now_s)
        self._last_raw_positions = sample.positions
        self._last_filtered_q = seeded
        self._state = "engaged"
        return self._to_tuple(seeded)

    def step(
        self,
        sample: ArmJointSample | None,
        robot_joints: Sequence[float] | None,
        now_s: float,
    ) -> tuple[float, ...] | None:
        if self._state not in ("aligning", "engaged"):
            return None

        if not self._is_sample_valid(sample, now_s):
            self.set_paused()
            return None

        assert sample is not None
        raw_q = np.asarray(sample.positions, dtype=np.float64)

        if self._state == "aligning":
            if robot_joints is None or len(robot_joints) != self._dof:
                return None
            robot_q = np.asarray(robot_joints, dtype=np.float64)
            if not bool(np.all(np.isfinite(robot_q))):
                return None

            if self._slew_q is None:
                max_err = float(np.max(np.abs(raw_q - robot_q)))
                self._last_align_error_rad = max_err
                if max_err <= self.config.start_align_tol_rad:
                    return self._engage_at(raw_q, sample, now_s)
                if self.config.slew_rate_rad_s <= 0.0:
                    return None
                self._slew_q = robot_q.copy()
                self._last_slew_now_s = float(now_s)
                return self._to_tuple(self._slew_q)

            target_q = self._clamp(raw_q)
            dt = (
                max(0.0, float(now_s) - self._last_slew_now_s)
                if self._last_slew_now_s is not None
                else 0.0
            )
            max_step = self.config.slew_rate_rad_s * dt
            diff = target_q - self._slew_q
            self._slew_q = self._slew_q + np.clip(diff, -max_step, max_step)
            self._last_slew_now_s = float(now_s)

            rem_err = float(np.max(np.abs(target_q - self._slew_q)))
            self._last_align_error_rad = rem_err
            if rem_err <= self.config.start_align_tol_rad:
                return self._engage_at(self._slew_q, sample, now_s)
            return self._to_tuple(self._slew_q)

        filtered = self._filter_sample(sample, raw_q, now_s)
        return self._to_tuple(filtered)
