"""Geometric 25-keypoint hand skeleton retargeting for 16-DOF Linker G20 hands."""

from __future__ import annotations

from stator_teleop.core.profiles import LINKER_G20_UNPREFIXED_JOINTS, HandGroupProfile
from stator_teleop.core.types import HandInputFrame

from .palm_frame import (
    FingerAngles,
    apply_hand_limits,
    clamp,
    extract_angles_if_valid,
)

_LINKER_FLEX_NORM_RAD = 1.4
_LINKER_ABD_MAX_RAD = 0.35

_LINKER_G20_SAFE_LIMITS: tuple[tuple[float, float], ...] = ((0.0, 1.0),) * len(
    LINKER_G20_UNPREFIXED_JOINTS
)


class LinkerG20Retargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 16-DOF Linker G20 targets in [0.0, 1.0]."""

    name: str = "linker_g20-skeleton"
    supported_models: tuple[str, ...] = ("linker_g20",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        angles = extract_angles_if_valid(sample)
        if angles is None:
            return None

        def _norm_flex(rad: float) -> float:
            return clamp(rad / _LINKER_FLEX_NORM_RAD, 0.0, 1.0)

        def _norm_abd(rad: float) -> float:
            return clamp(
                (rad + _LINKER_ABD_MAX_RAD) / (2.0 * _LINKER_ABD_MAX_RAD), 0.0, 1.0
            )

        def _norm_tip(finger: FingerAngles) -> float:
            return _norm_flex(0.5 * (finger.pip_flex + finger.dip_flex))

        raw = (
            # Base flexion (5): thumb, index, middle, ring, pinky
            _norm_flex(angles.thumb.mcp_flex),
            _norm_flex(angles.index.mcp_flex),
            _norm_flex(angles.middle.mcp_flex),
            _norm_flex(angles.ring.mcp_flex),
            _norm_flex(angles.pinky.mcp_flex),
            # Abduction (5): neutral 0.0 rad -> 0.5
            _norm_abd(angles.thumb.cmc_abd),
            _norm_abd(angles.index.mcp_abd),
            _norm_abd(angles.middle.mcp_abd),
            _norm_abd(angles.ring.mcp_abd),
            _norm_abd(angles.pinky.mcp_abd),
            # Thumb horizontal abduction / opposition (1)
            _norm_flex(angles.thumb.cmc_flex),
            # Tip flexion (5): thumb IP, 4 fingers avg(PIP, DIP)
            _norm_flex(angles.thumb.ip_flex),
            _norm_tip(angles.index),
            _norm_tip(angles.middle),
            _norm_tip(angles.ring),
            _norm_tip(angles.pinky),
        )
        assert len(raw) == len(LINKER_G20_UNPREFIXED_JOINTS)
        return apply_hand_limits(raw, _LINKER_G20_SAFE_LIMITS, profile)

    def reset(self) -> None:
        return None


__all__ = ["LinkerG20Retargeter"]
