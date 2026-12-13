from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from stator_teleop.core.profiles import (
    LINKER_G20_UNPREFIXED_JOINTS,
    SHARPA_UNPREFIXED_JOINTS,
    WUJI_UNPREFIXED_JOINTS,
    HandGroupProfile,
)
from stator_teleop.core.types import (
    MANUS_25_KEYPOINT_NAMES,
    ArmSide,
    HandInputFrame,
    HumanHandFrame,
)

_EPS = 1e-9
_ABD_PROJECTION_FLOOR = 0.15
_MAX_ABD_RAD = 0.5
_THUMB_NEUTRAL_RADIAL_RAD = 0.55

_SAFE_FLEX_LIMITS = (0.0, 1.5)
_SAFE_ABD_LIMITS = (-0.35, 0.35)
_LINKER_FLEX_NORM_RAD = 1.4
_LINKER_ABD_MAX_RAD = 0.35
_SHARPA_PINKY_CMC_COUPLING = 0.25

_FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
_FOUR_FINGER_CHAINS: tuple[tuple[str, tuple[int, int, int, int, int]], ...] = (
    ("index", (5, 6, 7, 8, 9)),
    ("middle", (10, 11, 12, 13, 14)),
    ("ring", (15, 16, 17, 18, 19)),
    ("pinky", (20, 21, 22, 23, 24)),
)
_THUMB_CHAIN: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4)

_WUJI_SAFE_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0, 1.291),  # thumb_cmc_flex (Wuji Hand 2 URDF upper limit)
    _SAFE_ABD_LIMITS,  # thumb_cmc_abd
    _SAFE_FLEX_LIMITS,  # thumb_mcp
    _SAFE_FLEX_LIMITS,  # thumb_ip
    _SAFE_FLEX_LIMITS,  # index_finger_mcp_flex
    _SAFE_ABD_LIMITS,  # index_finger_mcp_abd
    _SAFE_FLEX_LIMITS,  # index_finger_pip
    _SAFE_FLEX_LIMITS,  # index_finger_dip
    _SAFE_FLEX_LIMITS,  # middle_finger_mcp_flex
    _SAFE_ABD_LIMITS,  # middle_finger_mcp_abd
    _SAFE_FLEX_LIMITS,  # middle_finger_pip
    _SAFE_FLEX_LIMITS,  # middle_finger_dip
    _SAFE_FLEX_LIMITS,  # ring_finger_mcp_flex
    _SAFE_ABD_LIMITS,  # ring_finger_mcp_abd
    _SAFE_FLEX_LIMITS,  # ring_finger_pip
    _SAFE_FLEX_LIMITS,  # ring_finger_dip
    _SAFE_FLEX_LIMITS,  # pinky_mcp_flex
    _SAFE_ABD_LIMITS,  # pinky_mcp_abd
    _SAFE_FLEX_LIMITS,  # pinky_pip
    _SAFE_FLEX_LIMITS,  # pinky_dip
)

_SHARPA_SAFE_LIMITS: tuple[tuple[float, float], ...] = (
    _SAFE_FLEX_LIMITS,  # thumb_CMC_FE
    _SAFE_ABD_LIMITS,  # thumb_CMC_AA
    _SAFE_FLEX_LIMITS,  # thumb_MCP_FE
    _SAFE_ABD_LIMITS,  # thumb_MCP_AA
    _SAFE_FLEX_LIMITS,  # thumb_IP
    _SAFE_FLEX_LIMITS,  # index_MCP_FE
    _SAFE_ABD_LIMITS,  # index_MCP_AA
    _SAFE_FLEX_LIMITS,  # index_PIP
    _SAFE_FLEX_LIMITS,  # index_DIP
    _SAFE_FLEX_LIMITS,  # middle_MCP_FE
    _SAFE_ABD_LIMITS,  # middle_MCP_AA
    _SAFE_FLEX_LIMITS,  # middle_PIP
    _SAFE_FLEX_LIMITS,  # middle_DIP
    _SAFE_FLEX_LIMITS,  # ring_MCP_FE
    _SAFE_ABD_LIMITS,  # ring_MCP_AA
    _SAFE_FLEX_LIMITS,  # ring_PIP
    _SAFE_FLEX_LIMITS,  # ring_DIP
    _SAFE_FLEX_LIMITS,  # pinky_CMC
    _SAFE_FLEX_LIMITS,  # pinky_MCP_FE
    _SAFE_ABD_LIMITS,  # pinky_MCP_AA
    _SAFE_FLEX_LIMITS,  # pinky_PIP
    _SAFE_FLEX_LIMITS,  # pinky_DIP
)

_LINKER_G20_SAFE_LIMITS: tuple[tuple[float, float], ...] = ((0.0, 1.0),) * len(
    LINKER_G20_UNPREFIXED_JOINTS
)


@dataclass(frozen=True, slots=True)
class ThumbAngles:
    """Extracted anatomical joint angles (rad) for the human thumb."""

    cmc_flex: float
    cmc_abd: float
    mcp_flex: float
    ip_flex: float


@dataclass(frozen=True, slots=True)
class FingerAngles:
    """Extracted anatomical joint angles (rad) for a 3-phalanx human finger."""

    mcp_flex: float
    mcp_abd: float
    pip_flex: float
    dip_flex: float


@dataclass(frozen=True, slots=True)
class HumanFingerAngles:
    """Pure geometric finger and thumb joint angles extracted from a 25-keypoint hand."""

    side: ArmSide
    thumb: ThumbAngles
    index: FingerAngles
    middle: FingerAngles
    ring: FingerAngles
    pinky: FingerAngles


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def _unit_or_none(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < _EPS:
        return None
    return vec / norm


def _angle_between(u: np.ndarray | None, v: np.ndarray | None) -> float:
    if u is None or v is None:
        return 0.0
    cross_norm = float(np.linalg.norm(np.cross(u, v)))
    dot_val = float(np.dot(u, v))
    return float(math.atan2(cross_norm, dot_val))


def _fallback_orthogonal(axis: np.ndarray) -> np.ndarray:
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(axis[2])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    ortho = np.cross(axis, ref)
    norm = float(np.linalg.norm(ortho))
    if norm < _EPS:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return ortho / norm


def _build_palm_frame(
    wrist: np.ndarray,
    index_prox: np.ndarray,
    middle_prox: np.ndarray,
    pinky_prox: np.ndarray,
    side: ArmSide,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal `(e_fwd, e_radial, e_palmar)` built from a right-handed palm frame.

    `e_fwd` points from wrist toward fingers, `e_radial` points across the palm from
    pinky toward index/thumb, and `e_palmar` points out of the palm (flexion direction).
    """
    e_fwd = _unit_or_none(middle_prox - wrist)
    if e_fwd is None:
        e_fwd = _unit_or_none(0.5 * ((index_prox - wrist) + (pinky_prox - wrist)))
    if e_fwd is None:
        e_fwd = _unit_or_none(index_prox - wrist)
    if e_fwd is None:
        e_fwd = _unit_or_none(pinky_prox - wrist)
    if e_fwd is None:
        e_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    e_radial: np.ndarray | None = None
    for candidate in (
        index_prox - pinky_prox,
        index_prox - middle_prox,
        middle_prox - pinky_prox,
    ):
        projected = candidate - float(np.dot(candidate, e_fwd)) * e_fwd
        e_radial = _unit_or_none(projected)
        if e_radial is not None:
            break

    if e_radial is None:
        e_radial = _fallback_orthogonal(e_fwd)

    # Right-handed frame (e_fwd, e_y, e_dorsal): e_dorsal = e_fwd x e_y, e_palmar = -e_dorsal.
    # On a right hand held palm-down, pinky->index is +Y (radial), so e_palmar = e_radial x e_fwd.
    # On a left hand held palm-down, pinky->index is -Y (radial), so e_palmar = e_fwd x e_radial.
    e_y = e_radial if side == "right" else -e_radial
    e_dorsal = np.cross(e_fwd, e_y)
    e_dorsal_unit = _unit_or_none(e_dorsal)
    if e_dorsal_unit is None:
        e_dorsal_unit = _fallback_orthogonal(e_fwd)
    e_palmar = -e_dorsal_unit
    return e_fwd, e_radial, e_palmar


def _extract_ordered_keypoints(frame: HumanHandFrame) -> np.ndarray:
    if not frame.is_valid():
        raise ValueError("HumanHandFrame is invalid")
    if frame.keypoint_names == MANUS_25_KEYPOINT_NAMES:
        return frame.positions

    index_by_name = {name: idx for idx, name in enumerate(frame.keypoint_names)}
    missing = [name for name in MANUS_25_KEYPOINT_NAMES if name not in index_by_name]
    if missing:
        raise ValueError(
            f"HumanHandFrame missing required Manus-25 keypoints: {missing}"
        )
    indices = [index_by_name[name] for name in MANUS_25_KEYPOINT_NAMES]
    return frame.positions[indices]


def _decompose_flex_abd(
    bone_unit: np.ndarray | None,
    e_ref: np.ndarray,
    e_lat: np.ndarray,
    e_palmar: np.ndarray,
) -> tuple[float, float]:
    """Decompose a unit bone vector into `(flex_rad, abd_rad)` in `(e_ref, e_lat, e_palmar)`."""
    if bone_unit is None:
        return 0.0, 0.0

    ref_comp = float(np.dot(bone_unit, e_ref))
    lat_comp = float(np.dot(bone_unit, e_lat))
    palmar_comp = float(np.dot(bone_unit, e_palmar))

    plane_norm = math.hypot(ref_comp, lat_comp)
    signed_plane = math.copysign(plane_norm, ref_comp) if abs(ref_comp) > 1e-6 else 0.0
    flex = max(0.0, float(math.atan2(palmar_comp, signed_plane)))

    if plane_norm < 1e-4:
        abd = 0.0
    else:
        raw_abd = (
            math.atan2(lat_comp, ref_comp)
            if ref_comp >= 0.0
            else math.atan2(-lat_comp, -ref_comp)
        )
        weight = min(1.0, plane_norm / _ABD_PROJECTION_FLOOR)
        abd = _clamp(weight * raw_abd, -_MAX_ABD_RAD, _MAX_ABD_RAD)

    return flex, abd


def extract_human_finger_angles(frame: HumanHandFrame) -> HumanFingerAngles:
    """Extract physiological finger and thumb angles from a 25-keypoint `HumanHandFrame`."""
    if frame.side not in ("left", "right"):
        raise ValueError(f"Unknown hand side: {frame.side!r}")

    pts = _extract_ordered_keypoints(frame)
    e_fwd, e_radial, e_palmar = _build_palm_frame(
        wrist=pts[0],
        index_prox=pts[6],
        middle_prox=pts[11],
        pinky_prox=pts[21],
        side=frame.side,
    )

    # Thumb: (wrist=0, mc=1, prox=2, dist=3, tip=4)
    _, t_mc, t_prox, t_dist, t_tip = _THUMB_CHAIN
    u_tmc = _unit_or_none(pts[t_prox] - pts[t_mc])
    u_tprox = _unit_or_none(pts[t_dist] - pts[t_prox])
    u_tdist = _unit_or_none(pts[t_tip] - pts[t_dist])

    cos_t = math.cos(_THUMB_NEUTRAL_RADIAL_RAD)
    sin_t = math.sin(_THUMB_NEUTRAL_RADIAL_RAD)
    e_thumb_neutral = cos_t * e_fwd + sin_t * e_radial
    e_thumb_abd = -sin_t * e_fwd + cos_t * e_radial

    t_cmc_flex, t_cmc_abd = _decompose_flex_abd(
        u_tmc, e_thumb_neutral, e_thumb_abd, e_palmar
    )
    thumb = ThumbAngles(
        cmc_flex=t_cmc_flex,
        cmc_abd=t_cmc_abd,
        mcp_flex=_angle_between(u_tmc, u_tprox),
        ip_flex=_angle_between(u_tprox, u_tdist),
    )

    extracted: dict[str, FingerAngles] = {}
    for finger_name, (_, prox, inter, dist, tip) in _FOUR_FINGER_CHAINS:
        u_prox = _unit_or_none(pts[inter] - pts[prox])
        u_inter = _unit_or_none(pts[dist] - pts[inter])
        u_dist = _unit_or_none(pts[tip] - pts[dist])

        mcp_flex, mcp_abd = _decompose_flex_abd(u_prox, e_fwd, e_radial, e_palmar)
        extracted[finger_name] = FingerAngles(
            mcp_flex=mcp_flex,
            mcp_abd=mcp_abd,
            pip_flex=_angle_between(u_prox, u_inter),
            dip_flex=_angle_between(u_inter, u_dist),
        )

    return HumanFingerAngles(
        side=frame.side,
        thumb=thumb,
        index=extracted["index"],
        middle=extracted["middle"],
        ring=extracted["ring"],
        pinky=extracted["pinky"],
    )


def _resolve_finger_curls(curl: float | Mapping[str, float]) -> dict[str, float]:
    if isinstance(curl, Mapping):
        unknown = [key for key in curl if key not in _FINGER_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown finger name(s) in curl mapping: {unknown}; "
                f"expected subset of {_FINGER_NAMES}"
            )
        curls: dict[str, float] = {}
        for name in _FINGER_NAMES:
            raw = float(curl.get(name, 0.0))
            if not math.isfinite(raw):
                raise ValueError(f"Non-finite curl for {name!r}: {raw!r}")
            curls[name] = _clamp(raw, 0.0, 1.0)
        return curls

    val = float(curl)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite curl value: {curl!r}")
    clamped = _clamp(val, 0.0, 1.0)
    return {name: clamped for name in _FINGER_NAMES}


def make_synthetic_human_hand_frame(
    side: ArmSide,
    *,
    curl: float | Mapping[str, float] = 0.0,
    spread: float = 0.0,
    stamp_s: float = 0.0,
) -> HumanHandFrame:
    """Build a kinematically realistic 25-keypoint wrist-relative `HumanHandFrame`.

    `curl=0.0` produces a flat open hand (all flexion angles ~0 rad); `curl=1.0` produces
    a closed fist (flexion angles ~1.2-1.45 rad). `curl` may also be a per-finger mapping
    with keys from `("thumb", "index", "middle", "ring", "pinky")` for pinch poses.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Unknown hand side: {side!r}")
    if not math.isfinite(stamp_s):
        raise ValueError(f"Non-finite stamp_s: {stamp_s!r}")
    spread_val = float(spread)
    if not math.isfinite(spread_val):
        raise ValueError(f"Non-finite spread: {spread!r}")
    spread_clamped = _clamp(spread_val, -1.0, 1.0)

    curls = _resolve_finger_curls(curl)

    radial_sign = 1.0 if side == "right" else -1.0
    e_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_radial = np.array([0.0, radial_sign, 0.0], dtype=np.float64)
    e_palmar = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    pts = np.zeros((len(MANUS_25_KEYPOINT_NAMES), 3), dtype=np.float64)
    pts[0] = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # Thumb chain (wrist=0, mc=1, prox=2, dist=3, tip=4)
    c_thumb = curls["thumb"]
    t_cmc_flex = 1.20 * c_thumb
    t_cmc_abd = 0.25 * spread_clamped
    t_mcp_flex = 1.25 * c_thumb
    t_ip_flex = 1.30 * c_thumb

    t_plane_angle = _THUMB_NEUTRAL_RADIAL_RAD + t_cmc_abd
    e_thumb_plane = math.cos(t_plane_angle) * e_fwd + math.sin(t_plane_angle) * e_radial

    pts[1] = np.array([0.025, 0.028 * radial_sign, 0.0], dtype=np.float64)
    theta_1 = t_cmc_flex
    theta_2 = theta_1 + t_mcp_flex
    theta_3 = theta_2 + t_ip_flex
    pts[2] = pts[1] + 0.042 * (
        math.cos(theta_1) * e_thumb_plane + math.sin(theta_1) * e_palmar
    )
    pts[3] = pts[2] + 0.032 * (
        math.cos(theta_2) * e_thumb_plane + math.sin(theta_2) * e_palmar
    )
    pts[4] = pts[3] + 0.026 * (
        math.cos(theta_3) * e_thumb_plane + math.sin(theta_3) * e_palmar
    )

    # Index, middle, ring, pinky geometry: (chain, mc_xy, prox_xy, bone_lengths, spread_scale)
    finger_specs: tuple[
        tuple[
            str,
            tuple[int, int, int, int, int],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float, float],
            float,
        ],
        ...,
    ] = (
        (
            "index",
            (5, 6, 7, 8, 9),
            (0.030, 0.015),
            (0.090, 0.024),
            (0.042, 0.026, 0.020),
            0.22,
        ),
        (
            "middle",
            (10, 11, 12, 13, 14),
            (0.030, 0.000),
            (0.095, 0.000),
            (0.046, 0.029, 0.021),
            0.0,
        ),
        (
            "ring",
            (15, 16, 17, 18, 19),
            (0.030, -0.014),
            (0.090, -0.022),
            (0.043, 0.027, 0.020),
            -0.14,
        ),
        (
            "pinky",
            (20, 21, 22, 23, 24),
            (0.028, -0.026),
            (0.082, -0.042),
            (0.034, 0.020, 0.018),
            -0.26,
        ),
    )

    for (
        finger_name,
        (mc_i, prox_i, inter_i, dist_i, tip_i),
        (mc_x, mc_y),
        (prox_x, prox_y),
        (l_prox, l_inter, l_dist),
        abd_scale,
    ) in finger_specs:
        c = curls[finger_name]
        mcp_flex = 1.30 * c
        pip_flex = 1.45 * c
        dip_flex = 1.20 * c
        mcp_abd = abd_scale * spread_clamped

        e_finger_plane = math.cos(mcp_abd) * e_fwd + math.sin(mcp_abd) * e_radial

        pts[mc_i] = np.array([mc_x, mc_y * radial_sign, 0.0], dtype=np.float64)
        pts[prox_i] = np.array([prox_x, prox_y * radial_sign, 0.0], dtype=np.float64)

        a1 = mcp_flex
        a2 = a1 + pip_flex
        a3 = a2 + dip_flex
        pts[inter_i] = pts[prox_i] + l_prox * (
            math.cos(a1) * e_finger_plane + math.sin(a1) * e_palmar
        )
        pts[dist_i] = pts[inter_i] + l_inter * (
            math.cos(a2) * e_finger_plane + math.sin(a2) * e_palmar
        )
        pts[tip_i] = pts[dist_i] + l_dist * (
            math.cos(a3) * e_finger_plane + math.sin(a3) * e_palmar
        )

    return HumanHandFrame(
        side=side,
        positions=pts,
        stamp_s=float(stamp_s),
        keypoint_names=MANUS_25_KEYPOINT_NAMES,
    )


def _apply_limits(
    values: tuple[float, ...],
    safe_limits: tuple[tuple[float, float], ...],
    profile: HandGroupProfile,
) -> tuple[float, ...]:
    dof = len(safe_limits)
    if len(values) != dof:
        raise ValueError(f"Expected {dof} retargeted joints, got {len(values)}")

    clamped = tuple(
        _clamp(v, lo, hi) for v, (lo, hi) in zip(values, safe_limits, strict=True)
    )
    if profile.joint_limits:
        if len(profile.joint_limits) != dof:
            raise ValueError(
                f"HandGroupProfile.joint_limits length {len(profile.joint_limits)} "
                f"does not match dof {dof}"
            )
        clamped = tuple(
            _clamp(v, lo, hi)
            for v, (lo, hi) in zip(clamped, profile.joint_limits, strict=True)
        )
    return clamped


def _extract_angles_if_valid(sample: HandInputFrame) -> HumanFingerAngles | None:
    if not isinstance(sample, HumanHandFrame):
        return None
    if not sample.is_valid():
        return None
    try:
        return extract_human_finger_angles(sample)
    except ValueError:
        return None


class WujiHandRetargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 20-DOF Wuji hand joint angles (rad)."""

    name: str = "wuji-skeleton"
    supported_models: tuple[str, ...] = ("wuji",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        angles = _extract_angles_if_valid(sample)
        if angles is None:
            return None

        raw = (
            angles.thumb.cmc_flex,
            angles.thumb.cmc_abd,
            angles.thumb.mcp_flex,
            angles.thumb.ip_flex,
            angles.index.mcp_flex,
            angles.index.mcp_abd,
            angles.index.pip_flex,
            angles.index.dip_flex,
            angles.middle.mcp_flex,
            angles.middle.mcp_abd,
            angles.middle.pip_flex,
            angles.middle.dip_flex,
            angles.ring.mcp_flex,
            angles.ring.mcp_abd,
            angles.ring.pip_flex,
            angles.ring.dip_flex,
            angles.pinky.mcp_flex,
            angles.pinky.mcp_abd,
            angles.pinky.pip_flex,
            angles.pinky.dip_flex,
        )
        assert len(raw) == len(WUJI_UNPREFIXED_JOINTS)
        return _apply_limits(raw, _WUJI_SAFE_LIMITS, profile)

    def reset(self) -> None:
        return None


class LinkerG20Retargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 16-DOF Linker G20 targets in [0.0, 1.0]."""

    name: str = "linker_g20-skeleton"
    supported_models: tuple[str, ...] = ("linker_g20",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        angles = _extract_angles_if_valid(sample)
        if angles is None:
            return None

        def _norm_flex(rad: float) -> float:
            return _clamp(rad / _LINKER_FLEX_NORM_RAD, 0.0, 1.0)

        def _norm_abd(rad: float) -> float:
            return _clamp(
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
        return _apply_limits(raw, _LINKER_G20_SAFE_LIMITS, profile)

    def reset(self) -> None:
        return None


class SharpaSkeletonRetargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 22-DOF Sharpa Wave SE angles (rad)."""

    name: str = "sharpa-skeleton"
    supported_models: tuple[str, ...] = ("sharpa",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        angles = _extract_angles_if_valid(sample)
        if angles is None:
            return None

        raw = (
            # Thumb (5): CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP
            angles.thumb.cmc_flex,
            angles.thumb.cmc_abd,
            angles.thumb.mcp_flex,
            0.0,
            angles.thumb.ip_flex,
            # Index (4)
            angles.index.mcp_flex,
            angles.index.mcp_abd,
            angles.index.pip_flex,
            angles.index.dip_flex,
            # Middle (4)
            angles.middle.mcp_flex,
            angles.middle.mcp_abd,
            angles.middle.pip_flex,
            angles.middle.dip_flex,
            # Ring (4)
            angles.ring.mcp_flex,
            angles.ring.mcp_abd,
            angles.ring.pip_flex,
            angles.ring.dip_flex,
            # Pinky (5): CMC, MCP_FE, MCP_AA, PIP, DIP
            _SHARPA_PINKY_CMC_COUPLING * angles.pinky.mcp_flex,
            angles.pinky.mcp_flex,
            angles.pinky.mcp_abd,
            angles.pinky.pip_flex,
            angles.pinky.dip_flex,
        )
        assert len(raw) == len(SHARPA_UNPREFIXED_JOINTS)
        return _apply_limits(raw, _SHARPA_SAFE_LIMITS, profile)

    def reset(self) -> None:
        return None


__all__ = [
    "FingerAngles",
    "HumanFingerAngles",
    "LinkerG20Retargeter",
    "SharpaSkeletonRetargeter",
    "ThumbAngles",
    "WujiHandRetargeter",
    "extract_human_finger_angles",
    "make_synthetic_human_hand_frame",
]
