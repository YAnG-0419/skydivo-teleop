from __future__ import annotations

import math

import numpy as np

from stator_teleop.core.config import ArmMappingConfig
from stator_teleop.core.types import ArmInputSample, ArmState, Pose

from .one_euro import OneEuroPoseFilter
from .se3 import quat_conjugate, quat_multiply, quat_normalize, quat_rotate_vec


class GripHysteresis:
    """Two-threshold grip clutch hysteresis with stale-timeout reset."""

    def __init__(
        self,
        low: float = 0.35,
        high: float = 0.65,
        stale_timeout_s: float = 0.2,
    ) -> None:
        if (
            not math.isfinite(low)
            or not math.isfinite(high)
            or not math.isfinite(stale_timeout_s)
        ):
            raise ValueError("GripHysteresis parameters must be finite")
        if not (0.0 <= low < high <= 1.0):
            raise ValueError("GripHysteresis requires 0.0 <= low < high <= 1.0")
        if stale_timeout_s <= 0.0:
            raise ValueError("GripHysteresis requires stale_timeout_s > 0.0")
        self.low = float(low)
        self.high = float(high)
        self.stale_timeout_s = float(stale_timeout_s)
        self.gripped: bool = False
        self.grip_released: bool = False
        self._last_stamp_s: float | None = None

    def reset(self) -> None:
        self.gripped = False
        self.grip_released = False
        self._last_stamp_s = None

    def mark_stale(self) -> None:
        self.gripped = False
        self.grip_released = False
        self._last_stamp_s = None

    def update(self, value: float, stamp_s: float) -> bool:
        if not math.isfinite(stamp_s):
            self.mark_stale()
            return False

        stamp_f = float(stamp_s)
        if self._last_stamp_s is not None:
            gap = stamp_f - self._last_stamp_s
            if gap < 0.0 or gap > self.stale_timeout_s:
                self.gripped = False
                self.grip_released = False

        self._last_stamp_s = stamp_f

        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            self.gripped = False
            self.grip_released = False
        elif value <= self.low:
            self.gripped = False
            self.grip_released = True
        elif value >= self.high:
            self.gripped = self.grip_released

        return self.gripped


class IncrementalArmMapper:
    """SE(3) incremental clutch-and-align arm pose mapper."""

    def __init__(self, config: ArmMappingConfig, base_frame: str) -> None:
        if not base_frame:
            raise ValueError("base_frame must be non-empty")
        if not math.isfinite(config.position_scale) or config.position_scale < 0.0:
            raise ValueError("position_scale must be finite and >= 0")
        if not math.isfinite(config.input_timeout_s) or config.input_timeout_s <= 0.0:
            raise ValueError("input_timeout_s must be finite and > 0")

        self.config = config
        self.base_frame = base_frame
        self._base_rotation: np.ndarray = quat_normalize(
            np.asarray(config.base_rotation_xyzw, dtype=np.float64)
        )
        self._base_rotation_inv: np.ndarray = quat_conjugate(self._base_rotation)
        self._filter = OneEuroPoseFilter(config.one_euro)
        self._state: ArmState = "clutched"
        self._operator_ref: Pose | None = None
        self._robot_ref: Pose | None = None
        self._last_sample_stamp_s: float | None = None
        self._last_now_s: float | None = None
        self._last_raw_pose: Pose | None = None
        self._last_filtered_pose: Pose | None = None
        self._last_target_pose: Pose | None = None
        self._last_align_error_rad: float | None = None
        self._last_delta_pos_m: float | None = None
        self._last_delta_rot_rad: float | None = None

    @property
    def state(self) -> ArmState:
        return self._state

    @property
    def is_anchored(self) -> bool:
        return self._operator_ref is not None and self._robot_ref is not None

    @property
    def last_target_pose(self) -> Pose | None:
        return self._last_target_pose

    @property
    def last_align_error_rad(self) -> float | None:
        return self._last_align_error_rad

    @property
    def last_delta_pos_m(self) -> float | None:
        return self._last_delta_pos_m

    @property
    def last_delta_rot_rad(self) -> float | None:
        return self._last_delta_rot_rad

    def _clear_tracking(self) -> None:
        self._operator_ref = None
        self._robot_ref = None
        self._last_sample_stamp_s = None
        self._last_now_s = None
        self._last_raw_pose = None
        self._last_filtered_pose = None
        self._last_target_pose = None
        self._last_align_error_rad = None
        self._last_delta_pos_m = None
        self._last_delta_rot_rad = None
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

    def _is_sample_valid(self, sample: ArmInputSample | None, now_s: float) -> bool:
        if (
            sample is None
            or not math.isfinite(now_s)
            or not math.isfinite(sample.stamp_s)
        ):
            return False
        age = now_s - sample.stamp_s
        if age < 0.0 or age > self.config.input_timeout_s:
            return False
        if not sample.pose.is_valid():
            return False
        return sample.pose.frame_id == self.config.operator_frame

    def _filter_sample(self, sample: ArmInputSample, now_s: float) -> Pose:
        if self._last_sample_stamp_s is None or self._last_filtered_pose is None:
            filtered = self._filter.filter(sample.pose, 0.0)
        elif (
            sample.stamp_s == self._last_sample_stamp_s
            and sample.pose == self._last_raw_pose
        ):
            filtered = self._last_filtered_pose
        else:
            dt = sample.stamp_s - self._last_sample_stamp_s
            if dt <= 0.0 and self._last_now_s is not None:
                dt = max(0.0, now_s - self._last_now_s)
            filtered = self._filter.filter(sample.pose, dt)

        self._last_sample_stamp_s = float(sample.stamp_s)
        self._last_now_s = float(now_s)
        self._last_raw_pose = sample.pose
        self._last_filtered_pose = filtered
        return filtered

    def step(
        self,
        sample: ArmInputSample | None,
        robot_pose: Pose | None,
        now_s: float,
    ) -> Pose | None:
        if self._state not in ("aligning", "engaged"):
            return None

        if not self._is_sample_valid(sample, now_s):
            self.set_paused()
            return None

        assert sample is not None
        op_pose = self._filter_sample(sample, now_s)

        if self._state == "aligning":
            if robot_pose is None or not robot_pose.is_valid():
                return None
            robot_ref = Pose.from_arrays(
                self.base_frame,
                robot_pose.position(),
                quat_normalize(robot_pose.quaternion_xyzw()),
            )
            self._operator_ref = op_pose
            self._robot_ref = robot_ref
            self._state = "engaged"
            self._last_align_error_rad = 0.0
            self._last_delta_pos_m = 0.0
            self._last_delta_rot_rad = 0.0
            self._last_target_pose = robot_ref
            return robot_ref

        assert self._operator_ref is not None
        assert self._robot_ref is not None

        dp = op_pose.position() - self._operator_ref.position()
        dq = quat_multiply(
            quat_normalize(op_pose.quaternion_xyzw()),
            quat_conjugate(quat_normalize(self._operator_ref.quaternion_xyzw())),
        )
        p_target = (
            self._robot_ref.position()
            + self.config.position_scale * quat_rotate_vec(self._base_rotation, dp)
        )
        dq_base = quat_multiply(
            quat_multiply(self._base_rotation, dq),
            self._base_rotation_inv,
        )
        q_target = quat_normalize(
            quat_multiply(dq_base, self._robot_ref.quaternion_xyzw())
        )
        target = Pose.from_arrays(self.base_frame, p_target, q_target)
        self._last_target_pose = target
        self._last_delta_pos_m = float(np.linalg.norm(self.config.position_scale * dp))
        self._last_delta_rot_rad = float(2.0 * math.acos(min(1.0, abs(float(dq[3])))))
        return target
