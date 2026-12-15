"""Geometric 25-keypoint hand skeleton retargeting for 20-DOF Wuji hands."""

from __future__ import annotations

from stator_teleop.core.profiles import WUJI_UNPREFIXED_JOINTS, HandGroupProfile
from stator_teleop.core.types import HandInputFrame

from .palm_frame import (
    SAFE_ABD_LIMITS,
    SAFE_FLEX_LIMITS,
    apply_hand_limits,
    extract_angles_if_valid,
)

_WUJI_SAFE_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0, 1.291),  # thumb_cmc_flex (Wuji Hand 2 URDF upper limit)
    SAFE_ABD_LIMITS,  # thumb_cmc_abd
    SAFE_FLEX_LIMITS,  # thumb_mcp
    SAFE_FLEX_LIMITS,  # thumb_ip
    SAFE_FLEX_LIMITS,  # index_finger_mcp_flex
    SAFE_ABD_LIMITS,  # index_finger_mcp_abd
    SAFE_FLEX_LIMITS,  # index_finger_pip
    SAFE_FLEX_LIMITS,  # index_finger_dip
    SAFE_FLEX_LIMITS,  # middle_finger_mcp_flex
    SAFE_ABD_LIMITS,  # middle_finger_mcp_abd
    SAFE_FLEX_LIMITS,  # middle_finger_pip
    SAFE_FLEX_LIMITS,  # middle_finger_dip
    SAFE_FLEX_LIMITS,  # ring_finger_mcp_flex
    SAFE_ABD_LIMITS,  # ring_finger_mcp_abd
    SAFE_FLEX_LIMITS,  # ring_finger_pip
    SAFE_FLEX_LIMITS,  # ring_finger_dip
    SAFE_FLEX_LIMITS,  # pinky_mcp_flex
    SAFE_ABD_LIMITS,  # pinky_mcp_abd
    SAFE_FLEX_LIMITS,  # pinky_pip
    SAFE_FLEX_LIMITS,  # pinky_dip
)


class WujiHandRetargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 20-DOF Wuji hand joint angles (rad)."""

    name: str = "wuji-skeleton"
    supported_models: tuple[str, ...] = ("wuji",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        angles = extract_angles_if_valid(sample)
        if angles is None:
            return None

        # Wuji Hand 2 URDF sets axis (0, 1, 0) on every *_abd joint for both hands,
        # so positive *_abd moves every digit ulnar (-e_radial), opposite to anatomical +abd (+e_radial).
        raw = (
            angles.thumb.cmc_flex,
            -angles.thumb.cmc_abd,
            angles.thumb.mcp_flex,
            angles.thumb.ip_flex,
            angles.index.mcp_flex,
            -angles.index.mcp_abd,
            angles.index.pip_flex,
            angles.index.dip_flex,
            angles.middle.mcp_flex,
            -angles.middle.mcp_abd,
            angles.middle.pip_flex,
            angles.middle.dip_flex,
            angles.ring.mcp_flex,
            -angles.ring.mcp_abd,
            angles.ring.pip_flex,
            angles.ring.dip_flex,
            angles.pinky.mcp_flex,
            -angles.pinky.mcp_abd,
            angles.pinky.pip_flex,
            angles.pinky.dip_flex,
        )
        assert len(raw) == len(WUJI_UNPREFIXED_JOINTS)
        return apply_hand_limits(raw, _WUJI_SAFE_LIMITS, profile)

    def reset(self) -> None:
        return None


__all__ = ["WujiHandRetargeter"]
