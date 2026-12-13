"""Per-arm encoder tick conversion, unwrapping, glitch rejection, and gripper mapping."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math

from stator_teleop.core import ArmJointSample

from .config import DYNAMIXEL_TICKS_PER_REV, GelloArmConfig

logger = logging.getLogger(__name__)


def _ticks_to_radians(raw_ticks: int) -> float:
    ticks = int(raw_ticks)
    if ticks > 0x7FFFFFFF:
        ticks -= 0x100000000
    return (ticks / (DYNAMIXEL_TICKS_PER_REV / 2.0)) * math.pi


def _wrap_delta(delta: float) -> float:
    return ((delta + math.pi) % (2.0 * math.pi)) - math.pi


class _ArmSignalProcessor:
    """Stateful per-arm unwrapping, glitch rejection, 2pi alignment, and gripper mapping."""

    def __init__(self, cfg: GelloArmConfig) -> None:
        self._cfg = cfg
        self._dof = len(cfg.joint_ids)
        self._expected_len = self._dof + (1 if cfg.gripper is not None else 0)
        self._effective_offsets: list[float] = list(cfg.joint_offsets_rad)
        self._prev_unwrapped_raw: tuple[float, ...] | None = None
        self._glitch_count: int = 0
        self._dropped_count: int = 0

    @property
    def glitch_count(self) -> int:
        return self._glitch_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def process(
        self, raw: Sequence[float] | None, *, gripped: bool
    ) -> ArmJointSample | None:
        if raw is None:
            return None
        if len(raw) != self._expected_len:
            self._dropped_count += 1
            logger.warning(
                "Dropping GELLO reading for %s: expected %d values, got %d",
                self._cfg.side,
                self._expected_len,
                len(raw),
            )
            return None

        validated: list[float] = []
        for idx, val in enumerate(raw):
            if isinstance(val, bool) or not isinstance(val, int | float):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-numeric value at index %d",
                    self._cfg.side,
                    idx,
                )
                return None
            val_f = float(val)
            if not math.isfinite(val_f):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-finite value at index %d",
                    self._cfg.side,
                    idx,
                )
                return None
            validated.append(val_f)

        raw_joints = tuple(validated[: self._dof])
        eff_signs = self._cfg.effective_joint_signs
        if self._prev_unwrapped_raw is None:
            unwrapped = raw_joints
            if self._cfg.start_joints:
                for idx in range(self._dof):
                    sign = eff_signs[idx]
                    mapped_i = sign * (unwrapped[idx] - self._effective_offsets[idx])
                    rev = round(
                        (-self._cfg.start_joints[idx] + mapped_i) / (2.0 * math.pi)
                    )
                    self._effective_offsets[idx] += (2.0 * math.pi) * rev * sign
        else:
            unwrapped = tuple(
                prev + _wrap_delta(curr - prev)
                for prev, curr in zip(self._prev_unwrapped_raw, raw_joints, strict=True)
            )
            if self._cfg.max_joint_jump_rad is not None:
                max_jump = max(
                    abs(curr - prev)
                    for prev, curr in zip(
                        self._prev_unwrapped_raw, unwrapped, strict=True
                    )
                )
                if max_jump > self._cfg.max_joint_jump_rad:
                    self._glitch_count += 1
                    logger.warning(
                        "Rejecting GELLO glitch jump for %s: max_jump=%.3f rad > %.3f rad",
                        self._cfg.side,
                        max_jump,
                        self._cfg.max_joint_jump_rad,
                    )
                    return None

        mapped: list[float] = []
        for idx, (val_f, sign, offset) in enumerate(
            zip(unwrapped, eff_signs, self._effective_offsets, strict=True)
        ):
            q = sign * (val_f - offset)
            if not math.isfinite(q):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-finite mapped angle at joint %d",
                    self._cfg.side,
                    idx,
                )
                return None
            mapped.append(q)

        gripper_norm: float | None = None
        if self._cfg.gripper is not None:
            gripper_norm = self._cfg.gripper.normalize_rad(validated[self._dof])

        self._prev_unwrapped_raw = unwrapped
        return ArmJointSample(
            side=self._cfg.side,
            positions=tuple(mapped),
            gripped=gripped,
            stamp_s=0.0,
            joint_names=self._cfg.joint_names,
            gripper=gripper_norm,
        )
