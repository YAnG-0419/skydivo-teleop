"""Geometric 25-keypoint hand skeleton retargeting for 22-DOF Sharpa Wave SE hands."""

from __future__ import annotations

import math

import numpy as np

from stator_teleop.core.profiles import (
    SHARPA_UNPREFIXED_JOINTS,
    SHARPA_WAVE_JOINT_LIMITS,
    HandGroupProfile,
)
from stator_teleop.core.types import HandInputFrame, HumanHandFrame

from .palm_frame import (
    FOUR_FINGER_CHAINS,
    THUMB_CHAIN,
    THUMB_NEUTRAL_RADIAL_RAD,
    FingerAngles,
    angle_between,
    apply_hand_limits,
    build_palm_frame,
    clamp,
    decompose_flex_abd,
    extract_ordered_keypoints,
    unit_or_none,
)

# Sharpa Wave URDF thumb_MC link sits ~9.0 deg palmar at q=0 (xyz=(0.065, -0.006, +-0.010392)).
_SHARPA_THUMB_MC_REST_ELEV_RAD: float = 0.1578
# Real Manus keypoint 2 is collinear within < 0.012 rad (~0.7 deg); ramp smoothly to non-degenerate skeletons.
_SHARPA_DEGEN_MCP_FULL_RAD: float = 0.015
_SHARPA_DEGEN_MCP_CLEAR_RAD: float = 0.05
_SHARPA_DISTAL_TO_MCP_COUPLING: float = 0.65
_SHARPA_PINKY_CMC_COUPLING: float = 0.25


def _extract_sharpa_thumb_angles(
    pts: np.ndarray,
    e_fwd: np.ndarray,
    e_radial: np.ndarray,
    e_palmar: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Return `(CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP)` aligned to Sharpa Wave URDF axes.

    In `{left,right}_sharpa_wave.urdf`:
    - `thumb_CMC_FE` rolls the thumb out of the palm plane toward `+e_palmar`.
    - `thumb_CMC_AA` is zero at 45 deg (`pi/4`) radial and `+AA` moves inward (`-e_radial`).
    - `thumb_MCP_FE` and `thumb_IP` flex inward (`-e_radial`) and palmarly (`+e_palmar`).
    """
    _, t_mc, t_prox, t_dist, t_tip = THUMB_CHAIN
    u12 = unit_or_none(pts[t_prox] - pts[t_mc])
    u23 = unit_or_none(pts[t_dist] - pts[t_prox])
    u34 = unit_or_none(pts[t_tip] - pts[t_dist])
    if u12 is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    f12 = float(np.dot(u12, e_fwd))
    r12 = float(np.dot(u12, e_radial))
    p12 = float(np.dot(u12, e_palmar))

    # Exact URDF cone angle around e_fwd decouples CMC_AA from CMC_FE opposition roll.
    alpha = math.atan2(math.hypot(r12, p12), f12)
    cmc_aa = THUMB_NEUTRAL_RADIAL_RAD - alpha

    # Palmar elevation with deadband over the URDF resting metacarpal elevation prevents
    # false +0.3..+0.6 rad CMC_FE bias on relaxed/abducted poses while keeping flat poses at 0.
    palmar_elev = math.atan2(p12, math.hypot(f12, r12))
    if palmar_elev > _SHARPA_THUMB_MC_REST_ELEV_RAD:
        cmc_fe = palmar_elev - _SHARPA_THUMB_MC_REST_ELEV_RAD
    elif palmar_elev < 0.0:
        cmc_fe = palmar_elev
    else:
        cmc_fe = 0.0
    if r12 < 0.0 and p12 > 0.0:
        cmc_fe += math.atan2(-r12, math.hypot(f12, p12))

    raw_mcp = angle_between(u12, u23)
    raw_ip = angle_between(u23, u34)

    # Real Manus MetaGlove skeletons emit keypoint 2 nearly collinear with p1->p3 (< 0.7 deg).
    # Continuously blend in signed distal-vs-metacarpal flexion when raw_mcp is degenerate,
    # while preserving exact raw_mcp and raw_ip on non-degenerate articulated skeletons.
    degen_blend = clamp(
        (_SHARPA_DEGEN_MCP_CLEAR_RAD - raw_mcp)
        / (_SHARPA_DEGEN_MCP_CLEAR_RAD - _SHARPA_DEGEN_MCP_FULL_RAD),
        0.0,
        1.0,
    )
    u_prox = u23 if u23 is not None else u12
    flex_hint = unit_or_none(-e_radial + e_palmar)
    flex_dir = (
        unit_or_none(flex_hint - float(np.dot(flex_hint, u_prox)) * u_prox)
        if flex_hint is not None
        else None
    )

    if u34 is not None and flex_dir is not None:
        d34_perp = u34 - float(np.dot(u34, u_prox)) * u_prox
        signed_distal = math.atan2(
            float(np.dot(d34_perp, flex_dir)),
            float(np.dot(u34, u_prox)),
        )
    else:
        signed_distal = raw_ip

    mcp_fe = raw_mcp + degen_blend * (_SHARPA_DISTAL_TO_MCP_COUPLING * signed_distal)
    mcp_aa = 0.0
    ip_fe = ((1.0 - degen_blend) * raw_ip) + (degen_blend * max(0.0, signed_distal))

    return (cmc_fe, cmc_aa, mcp_fe, mcp_aa, ip_fe)


class SharpaSkeletonRetargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 22-DOF Sharpa Wave SE angles (rad)."""

    name: str = "sharpa-skeleton"
    supported_models: tuple[str, ...] = ("sharpa",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HumanHandFrame) or not sample.is_valid():
            return None
        if sample.side not in ("left", "right"):
            return None
        try:
            pts = extract_ordered_keypoints(sample)
        except ValueError:
            return None

        e_fwd, e_radial, e_palmar = build_palm_frame(
            wrist=pts[0],
            index_prox=pts[6],
            middle_prox=pts[11],
            pinky_prox=pts[21],
            side=sample.side,
        )

        thumb_cmc_fe, thumb_cmc_aa, thumb_mcp_fe, thumb_mcp_aa, thumb_ip = (
            _extract_sharpa_thumb_angles(pts, e_fwd, e_radial, e_palmar)
        )

        fingers: dict[str, FingerAngles] = {}
        for finger_name, (_, prox, inter, dist, tip) in FOUR_FINGER_CHAINS:
            u_prox = unit_or_none(pts[inter] - pts[prox])
            u_inter = unit_or_none(pts[dist] - pts[inter])
            u_dist = unit_or_none(pts[tip] - pts[dist])
            mcp_flex, mcp_abd = decompose_flex_abd(u_prox, e_fwd, e_radial, e_palmar)
            fingers[finger_name] = FingerAngles(
                mcp_flex=mcp_flex,
                mcp_abd=mcp_abd,
                pip_flex=angle_between(u_prox, u_inter),
                dip_flex=angle_between(u_inter, u_dist),
            )

        # In Sharpa Wave URDF, +MCP_AA moves every finger ulnar (-e_radial) on both hands,
        # which is opposite to anatomical +mcp_abd (+e_radial).
        raw = (
            # Thumb (5): CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP
            thumb_cmc_fe,
            thumb_cmc_aa,
            thumb_mcp_fe,
            thumb_mcp_aa,
            thumb_ip,
            # Index (4)
            fingers["index"].mcp_flex,
            -fingers["index"].mcp_abd,
            fingers["index"].pip_flex,
            fingers["index"].dip_flex,
            # Middle (4)
            fingers["middle"].mcp_flex,
            -fingers["middle"].mcp_abd,
            fingers["middle"].pip_flex,
            fingers["middle"].dip_flex,
            # Ring (4)
            fingers["ring"].mcp_flex,
            -fingers["ring"].mcp_abd,
            fingers["ring"].pip_flex,
            fingers["ring"].dip_flex,
            # Pinky (5): CMC, MCP_FE, MCP_AA, PIP, DIP
            _SHARPA_PINKY_CMC_COUPLING * fingers["pinky"].mcp_flex,
            fingers["pinky"].mcp_flex,
            -fingers["pinky"].mcp_abd,
            fingers["pinky"].pip_flex,
            fingers["pinky"].dip_flex,
        )
        assert len(raw) == len(SHARPA_UNPREFIXED_JOINTS)
        return apply_hand_limits(raw, SHARPA_WAVE_JOINT_LIMITS, profile)

    def reset(self) -> None:
        return None


__all__ = [
    "SHARPA_WAVE_JOINT_LIMITS",
    "SharpaSkeletonRetargeter",
]
