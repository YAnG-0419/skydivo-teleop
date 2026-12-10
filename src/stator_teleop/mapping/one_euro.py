from __future__ import annotations

import math

import numpy as np

from stator_teleop.core.config import OneEuroConfig
from stator_teleop.core.types import Pose

from .se3 import quat_normalize, quat_slerp


class OneEuroPoseFilter:
    """SE(3) One-Euro filter for noisy operator teleop input poses."""

    def __init__(self, config: OneEuroConfig) -> None:
        if (
            not math.isfinite(config.min_cutoff)
            or not math.isfinite(config.beta)
            or not math.isfinite(config.d_cutoff)
        ):
            raise ValueError("OneEuroConfig parameters must be finite")
        if config.min_cutoff > 0.0 and (config.beta < 0.0 or config.d_cutoff <= 0.0):
            raise ValueError(
                "OneEuroPoseFilter requires beta >= 0 and d_cutoff > 0 when enabled"
            )
        self.config = config
        self._pos: np.ndarray | None = None
        self._quat: np.ndarray | None = None
        self._vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._ang_speed: float = 0.0

    def reset(self) -> None:
        self._pos = None
        self._quat = None
        self._vel = np.zeros(3, dtype=np.float64)
        self._ang_speed = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def filter(self, pose: Pose, dt: float) -> Pose:
        if self.config.min_cutoff <= 0.0:
            return pose

        pos = pose.position()
        quat = quat_normalize(pose.quaternion_xyzw())

        if (
            self._pos is None
            or self._quat is None
            or not math.isfinite(dt)
            or dt <= 0.0
        ):
            self._pos = pos.copy()
            self._quat = quat.copy()
            self._vel = np.zeros(3, dtype=np.float64)
            self._ang_speed = 0.0
            return Pose.from_arrays(pose.frame_id, self._pos, self._quat)

        dt_f = float(dt)
        d_alpha = self._alpha(self.config.d_cutoff, dt_f)

        dp = pos - self._pos
        self._vel = self._vel + d_alpha * (dp / dt_f - self._vel)
        p_alpha = self._alpha(
            self.config.min_cutoff
            + self.config.beta * float(np.linalg.norm(self._vel)),
            dt_f,
        )
        new_p = self._pos + p_alpha * dp

        q_prev = self._quat
        dot = float(np.clip(abs(float(np.dot(q_prev, quat))), 0.0, 1.0))
        angle = 2.0 * math.acos(dot)
        self._ang_speed += d_alpha * (angle / dt_f - self._ang_speed)
        q_alpha = self._alpha(
            self.config.min_cutoff + self.config.beta * self._ang_speed,
            dt_f,
        )
        new_q = quat_slerp(q_prev, quat, q_alpha)

        self._pos = new_p
        self._quat = new_q
        return Pose.from_arrays(pose.frame_id, new_p, new_q)


class OneEuroVectorFilter:
    """Vectorized per-joint One-Euro low-pass filter."""

    def __init__(self, config: OneEuroConfig, dim: int) -> None:
        if dim <= 0:
            raise ValueError("OneEuroVectorFilter requires dim > 0")
        if (
            not math.isfinite(config.min_cutoff)
            or not math.isfinite(config.beta)
            or not math.isfinite(config.d_cutoff)
        ):
            raise ValueError("OneEuroConfig parameters must be finite")
        if config.min_cutoff > 0.0 and (config.beta < 0.0 or config.d_cutoff <= 0.0):
            raise ValueError(
                "OneEuroVectorFilter requires beta >= 0 and d_cutoff > 0 when enabled"
            )
        self.config = config
        self.dim = dim
        self._x: np.ndarray | None = None
        self._dx: np.ndarray = np.zeros(dim, dtype=np.float64)

    def reset(self) -> None:
        self._x = None
        self._dx = np.zeros(self.dim, dtype=np.float64)

    def seed(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {arr.shape}")
        self._x = arr.copy()
        self._dx = np.zeros(self.dim, dtype=np.float64)
        return self._x.copy()

    def filter(self, values: np.ndarray, dt: float) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {arr.shape}")
        if self.config.min_cutoff <= 0.0:
            return arr.copy()

        if self._x is None or not math.isfinite(dt) or dt <= 0.0:
            return self.seed(arr)

        dt_f = float(dt)
        d_alpha = OneEuroPoseFilter._alpha(self.config.d_cutoff, dt_f)
        dx = (arr - self._x) / dt_f
        self._dx = self._dx + d_alpha * (dx - self._dx)

        cutoff = self.config.min_cutoff + self.config.beta * np.abs(self._dx)
        alpha = 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt_f))
        self._x = self._x + alpha * (arr - self._x)
        return self._x.copy()
