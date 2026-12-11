from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from stator_teleop.core.config import JointArmMappingConfig
from stator_teleop.core.types import ArmJointSample, ArmState

from .one_euro import OneEuroVectorFilter


class JointArmMapper:
    """Direct or relative incremental joint-space leader-to-follower mapper."""

    def __init__(
        self,
        config: JointArmMappingConfig,
        dof: int,
        joint_limits: Sequence[tuple[float, float]] = (),
    ) -> None:
        if dof <= 0:
            raise ValueError("JointArmMapper requires dof > 0")
        if config.mode not in ("absolute", "relative"):
            raise ValueError(
                f"Unknown JointArmMappingConfig.mode {config.mode!r}; "
                "expected 'absolute' or 'relative'"
            )
        if (
            not math.isfinite(config.start_align_tol_rad)
            or config.start_align_tol_rad < 0.0
        ):
            raise ValueError("start_align_tol_rad must be finite and >= 0")
        if not math.isfinite(config.slew_rate_rad_s) or config.slew_rate_rad_s < 0.0:
            raise ValueError("slew_rate_rad_s must be finite and >= 0")
        if not math.isfinite(config.input_timeout_s) or config.input_timeout_s <= 0.0:
            raise ValueError("input_timeout_s must be finite and > 0")
        if (
            not math.isfinite(config.max_target_velocity_rad_s)
            or config.max_target_velocity_rad_s < 0.0
        ):
            raise ValueError("max_target_velocity_rad_s must be finite and >= 0")

        self._max_target_velocities: np.ndarray | None = None
        if config.max_target_velocities_rad_s is not None:
            if len(config.max_target_velocities_rad_s) != dof:
                raise ValueError(
                    f"max_target_velocities_rad_s length "
                    f"{len(config.max_target_velocities_rad_s)} must match dof {dof}"
                )
            vel_vals = [float(v) for v in config.max_target_velocities_rad_s]
            if not all(math.isfinite(v) and v >= 0.0 for v in vel_vals):
                raise ValueError(
                    "max_target_velocities_rad_s entries must be finite and >= 0"
                )
            self._max_target_velocities = np.asarray(vel_vals, dtype=np.float64)
        elif config.max_target_velocity_rad_s > 0.0:
            self._max_target_velocities = np.full(
                dof, float(config.max_target_velocity_rad_s), dtype=np.float64
            )
        self._vel_clamp_active: np.ndarray | None = None
        if self._max_target_velocities is not None:
            active_mask = self._max_target_velocities > 0.0
            if bool(np.any(active_mask)):
                self._vel_clamp_active = active_mask

        self._joint_sensitivity: np.ndarray | None = None
        if config.joint_sensitivity is not None:
            if len(config.joint_sensitivity) != dof:
                raise ValueError(
                    f"joint_sensitivity length {len(config.joint_sensitivity)} "
                    f"must match dof {dof}"
                )
            sens_vals = [float(v) for v in config.joint_sensitivity]
            if not all(math.isfinite(v) and v >= 0.0 for v in sens_vals):
                raise ValueError("joint_sensitivity entries must be finite and >= 0")
            self._joint_sensitivity = np.asarray(sens_vals, dtype=np.float64)

        self._max_relative_delta: np.ndarray | None = None
        if config.max_relative_delta_rad is not None:
            if len(config.max_relative_delta_rad) != dof:
                raise ValueError(
                    f"max_relative_delta_rad length {len(config.max_relative_delta_rad)} "
                    f"must match dof {dof}"
                )
            delta_vals = [float(v) for v in config.max_relative_delta_rad]
            if not all(math.isfinite(v) and v >= 0.0 for v in delta_vals):
                raise ValueError(
                    "max_relative_delta_rad entries must be finite and >= 0"
                )
            self._max_relative_delta = np.asarray(delta_vals, dtype=np.float64)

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
        self._filter: OneEuroVectorFilter | None
        if config.one_euro is None:
            self._filter = None
        elif not math.isfinite(config.one_euro.min_cutoff):
            raise ValueError("OneEuroConfig.min_cutoff must be finite")
        elif config.one_euro.min_cutoff <= 0.0:
            self._filter = None
        else:
            self._filter = OneEuroVectorFilter(config.one_euro, dim=dof)
        self._state: ArmState = "clutched"
        self._last_align_error_rad: float | None = None
        self._slew_q: np.ndarray | None = None
        self._last_slew_now_s: float | None = None
        self._leader_anchor: np.ndarray | None = None
        self._robot_anchor: np.ndarray | None = None
        self._last_target_q: np.ndarray | None = None
        self._last_vel_now_s: float | None = None
        self._last_sample_stamp_s: float | None = None
        self._last_now_s: float | None = None
        self._last_raw_positions: tuple[float, ...] | None = None
        self._last_filtered_q: np.ndarray | None = None
        self._last_target_positions: tuple[float, ...] = ()
        self._last_delta_max_rad: float | None = None
        self._clamped_limits: bool = False
        self._slew_clamped: bool = False
        self._delta_clamped: bool = False

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def state(self) -> ArmState:
        return self._state

    @property
    def last_align_error_rad(self) -> float | None:
        return self._last_align_error_rad

    @property
    def last_target_positions(self) -> tuple[float, ...]:
        return self._last_target_positions

    @property
    def last_delta_max_rad(self) -> float | None:
        return self._last_delta_max_rad

    @property
    def clamped_limits(self) -> bool:
        return self._clamped_limits

    @property
    def slew_clamped(self) -> bool:
        return self._slew_clamped

    @property
    def delta_clamped(self) -> bool:
        return self._delta_clamped

    def _clear_tracking(self) -> None:
        self._last_align_error_rad = None
        self._slew_q = None
        self._last_slew_now_s = None
        self._leader_anchor = None
        self._robot_anchor = None
        self._last_target_q = None
        self._last_vel_now_s = None
        self._last_sample_stamp_s = None
        self._last_now_s = None
        self._last_raw_positions = None
        self._last_filtered_q = None
        self._last_target_positions = ()
        self._last_delta_max_rad = None
        self._clamped_limits = False
        self._slew_clamped = False
        self._delta_clamped = False
        if self._filter is not None:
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

    def _escape_clamp(self, q: np.ndarray, ref_q: np.ndarray | None) -> np.ndarray:
        if self._limits_low is None or self._limits_high is None:
            return q
        if ref_q is None:
            return np.clip(q, self._limits_low, self._limits_high)
        eff_lo = np.minimum(self._limits_low, ref_q)
        eff_hi = np.maximum(self._limits_high, ref_q)
        return np.clip(q, eff_lo, eff_hi)

    def _apply_velocity_slew(self, target_q: np.ndarray, now_s: float) -> np.ndarray:
        if (
            self._max_target_velocities is None
            or self._vel_clamp_active is None
            or self._last_target_q is None
        ):
            out = target_q.copy()
            self._slew_clamped = False
        else:
            dt = (
                max(0.0, float(now_s) - self._last_vel_now_s)
                if self._last_vel_now_s is not None
                else 0.0
            )
            max_step = self._max_target_velocities * dt
            diff = target_q - self._last_target_q
            clipped = np.where(
                self._vel_clamp_active, np.clip(diff, -max_step, max_step), diff
            )
            self._slew_clamped = bool(
                np.any(self._vel_clamp_active & (np.abs(diff) > max_step + 1e-12))
            )
            out = self._last_target_q + clipped
        self._last_target_q = out.copy()
        self._last_vel_now_s = float(now_s)
        return out

    def _to_tuple(self, q: np.ndarray) -> tuple[float, ...]:
        clamped = self._clamp(q)
        if bool(np.any(clamped != q)):
            self._clamped_limits = True
        out = tuple(float(v) for v in clamped)
        self._last_target_positions = out
        return out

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
        self, sample: ArmJointSample, value_q: np.ndarray, now_s: float
    ) -> np.ndarray:
        if self._filter is None:
            filtered = value_q.copy()
        elif self._last_sample_stamp_s is None or self._last_filtered_q is None:
            filtered = self._filter.filter(value_q, 0.0)
        elif (
            sample.stamp_s == self._last_sample_stamp_s
            and sample.positions == self._last_raw_positions
        ):
            filtered = self._last_filtered_q
        else:
            dt = sample.stamp_s - self._last_sample_stamp_s
            if dt <= 0.0 and self._last_now_s is not None:
                dt = max(0.0, now_s - self._last_now_s)
            filtered = self._filter.filter(value_q, dt)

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
        *,
        clamp_output: bool = True,
    ) -> tuple[float, ...]:
        seeded = (
            self._filter.seed(seed_q) if self._filter is not None else seed_q.copy()
        )
        self._slew_q = None
        self._last_slew_now_s = None
        self._last_sample_stamp_s = float(sample.stamp_s)
        self._last_now_s = float(now_s)
        self._last_raw_positions = sample.positions
        self._last_filtered_q = seeded
        self._state = "engaged"
        out_q = self._clamp(seeded) if clamp_output else seeded
        self._clamped_limits = clamp_output and bool(np.any(out_q != seeded))
        self._slew_clamped = False
        self._delta_clamped = False
        self._last_delta_max_rad = 0.0
        self._last_target_q = out_q.copy()
        self._last_vel_now_s = float(now_s)
        out = tuple(float(v) for v in out_q)
        self._last_target_positions = out
        return out

    def _parse_robot_joints(
        self, robot_joints: Sequence[float] | None
    ) -> np.ndarray | None:
        if robot_joints is None or len(robot_joints) != self._dof:
            return None
        robot_q = np.asarray(robot_joints, dtype=np.float64)
        if not bool(np.all(np.isfinite(robot_q))):
            return None
        return robot_q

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
            self._clamped_limits = False
            self._slew_clamped = False
            self._delta_clamped = False
            robot_q = self._parse_robot_joints(robot_joints)
            if robot_q is None:
                return None

            if self.config.mode == "relative":
                self._leader_anchor = raw_q.copy()
                self._robot_anchor = robot_q.copy()
                self._last_align_error_rad = 0.0
                return self._engage_at(robot_q, sample, now_s, clamp_output=False)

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
            self._clamped_limits = bool(np.any(target_q != raw_q))
            dt = (
                max(0.0, float(now_s) - self._last_slew_now_s)
                if self._last_slew_now_s is not None
                else 0.0
            )
            max_step = self.config.slew_rate_rad_s * dt
            diff = target_q - self._slew_q
            self._slew_clamped = bool(np.any(np.abs(diff) > max_step + 1e-12))
            self._slew_q = self._slew_q + np.clip(diff, -max_step, max_step)
            self._last_slew_now_s = float(now_s)

            rem_err = float(np.max(np.abs(target_q - self._slew_q)))
            self._last_align_error_rad = rem_err
            if rem_err <= self.config.start_align_tol_rad:
                return self._engage_at(self._slew_q, sample, now_s)
            return self._to_tuple(self._slew_q)

        self._clamped_limits = False
        self._slew_clamped = False
        self._delta_clamped = False

        if self.config.mode == "relative":
            if self._leader_anchor is None or self._robot_anchor is None:
                self.begin_align()
                return None
            raw_delta = raw_q - self._leader_anchor
            scaled = (
                raw_delta * self._joint_sensitivity
                if self._joint_sensitivity is not None
                else raw_delta
            )
            if self._max_relative_delta is not None:
                delta = np.clip(
                    scaled, -self._max_relative_delta, self._max_relative_delta
                )
                self._delta_clamped = bool(np.any(delta != scaled))
            else:
                delta = scaled
                self._delta_clamped = False
            self._last_delta_max_rad = float(np.max(np.abs(delta)))
            desired = self._robot_anchor + delta
            robot_q = self._parse_robot_joints(robot_joints)
            ref_q = robot_q if robot_q is not None else self._last_target_q
            desired_clamped = self._escape_clamp(desired, ref_q)
            clamped_desired = bool(np.any(desired_clamped != desired))
            filtered = self._filter_sample(sample, desired_clamped, now_s)
            filtered_clamped = self._escape_clamp(filtered, ref_q)
            self._clamped_limits = clamped_desired or bool(
                np.any(filtered_clamped != filtered)
            )
            slewed = self._apply_velocity_slew(filtered_clamped, now_s)
            out = tuple(float(v) for v in slewed)
            self._last_target_positions = out
            return out

        prev_target_q = self._last_target_q
        filtered = self._filter_sample(sample, raw_q, now_s)
        clamped = self._clamp(filtered)
        self._clamped_limits = bool(np.any(clamped != filtered))
        slewed = self._apply_velocity_slew(clamped, now_s)
        out = self._to_tuple(slewed)
        if prev_target_q is not None:
            self._last_delta_max_rad = float(np.max(np.abs(slewed - prev_target_q)))
        else:
            self._last_delta_max_rad = 0.0
        return out
