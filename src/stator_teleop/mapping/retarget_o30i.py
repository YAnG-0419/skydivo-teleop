from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from stator_teleop.core.profiles import (
    LINKER_O30I_UNPREFIXED_JOINTS,
    HandGroupProfile,
)
from stator_teleop.core.types import HandInputFrame, HumanHandFrame

from .hands.palm_frame import HumanFingerAngles, extract_human_finger_angles

_DOF = len(LINKER_O30I_UNPREFIXED_JOINTS)
_INDEX_BY_JOINT: dict[str, int] = {
    name: idx for idx, name in enumerate(LINKER_O30I_UNPREFIXED_JOINTS)
}
_SPREAD_INDICES: frozenset[int] = frozenset({0, 2, 3, 4, 5})
_FINGER_FLEX_INDICES: dict[str, tuple[int, ...]] = {
    "thumb": (1, 6, 15),
    "index": (7, 11, 16),
    "middle": (8, 12, 17),
    "ring": (9, 13, 18),
    "pinky": (10, 14, 19),
}

_DEFAULT_FLEX_OPEN_RAD = 0.0
_DEFAULT_FLEX_CLOSED_RAD = 1.4
_DEFAULT_SPREAD_MAX_RAD = 0.35
_NEUTRAL_SPREAD = 0.5
_MIN_ANGLE_SPAN_RAD = 1e-6

ENDPOINT_OPEN_THRESHOLD = 0.02
ENDPOINT_CLOSE_THRESHOLD = 0.98

_DEFAULT_OPEN_ANGLES: tuple[float, ...] = tuple(
    -_DEFAULT_SPREAD_MAX_RAD if idx in _SPREAD_INDICES else _DEFAULT_FLEX_OPEN_RAD
    for idx in range(_DOF)
)
_DEFAULT_CLOSED_ANGLES: tuple[float, ...] = tuple(
    _DEFAULT_SPREAD_MAX_RAD if idx in _SPREAD_INDICES else _DEFAULT_FLEX_CLOSED_RAD
    for idx in range(_DOF)
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def _validate_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return val


def _resolve_angle_bounds(
    spec: Sequence[float] | Mapping[str, float] | None,
    defaults: tuple[float, ...],
    label: str,
) -> tuple[float, ...]:
    if spec is None:
        return defaults

    if isinstance(spec, Mapping):
        resolved = list(defaults)
        joint_overrides: list[tuple[int, float]] = []
        for raw_key, raw_val in spec.items():
            if not isinstance(raw_key, str):
                raise ValueError(
                    f"{label} keys must be finger or joint names, got {raw_key!r}"
                )
            val = _validate_finite_float(raw_val, f"{label}[{raw_key!r}]")
            if raw_key in _FINGER_FLEX_INDICES:
                for idx in _FINGER_FLEX_INDICES[raw_key]:
                    resolved[idx] = val
            elif raw_key in _INDEX_BY_JOINT:
                joint_overrides.append((_INDEX_BY_JOINT[raw_key], val))
            else:
                raise ValueError(
                    f"Unknown {label} key {raw_key!r}; expected a finger name "
                    f"{tuple(_FINGER_FLEX_INDICES)} or canonical O30i joint name"
                )
        for idx, val in joint_overrides:
            resolved[idx] = val
        return tuple(resolved)

    if isinstance(spec, str | bytes) or not isinstance(spec, Sequence):
        raise ValueError(
            f"{label} must be a 20-element sequence, a mapping, or None; "
            f"got {type(spec).__name__}"
        )
    if len(spec) != _DOF:
        raise ValueError(f"{label} sequence must have length {_DOF}, got {len(spec)}")
    return tuple(
        _validate_finite_float(val, f"{label}[{idx}]") for idx, val in enumerate(spec)
    )


def _extract_ordered_angles(angles: HumanFingerAngles) -> tuple[float, ...]:
    """Return 20 extracted angles in exact `LINKER_O30I_UNPREFIXED_JOINTS` order."""
    return (
        # Roll / spread (indices 0, 2, 3, 4, 5) + thumb CMC opposition (index 1)
        angles.thumb.cmc_abd,
        angles.thumb.cmc_flex,
        angles.index.mcp_abd,
        angles.middle.mcp_abd,
        angles.ring.mcp_abd,
        angles.pinky.mcp_abd,
        # Root1 / MCP flexion (indices 6..10)
        angles.thumb.mcp_flex,
        angles.index.mcp_flex,
        angles.middle.mcp_flex,
        angles.ring.mcp_flex,
        angles.pinky.mcp_flex,
        # Root2 / PIP flexion (indices 11..14)
        angles.index.pip_flex,
        angles.middle.pip_flex,
        angles.ring.pip_flex,
        angles.pinky.pip_flex,
        # Tip / IP & DIP flexion (indices 15..19)
        angles.thumb.ip_flex,
        angles.index.dip_flex,
        angles.middle.dip_flex,
        angles.ring.dip_flex,
        angles.pinky.dip_flex,
    )


class LinkerO30iRetargeter:
    """Maps a 25-keypoint `HumanHandFrame` to 20-DOF Linker O30i targets in [0.0, 1.0]."""

    name: str = "linker_o30i-skeleton"
    supported_models: tuple[str, ...] = ("linker_o30i",)

    def __init__(
        self,
        *,
        open_angles: Sequence[float] | Mapping[str, float] | None = None,
        closed_angles: Sequence[float] | Mapping[str, float] | None = None,
        deadband: float = 0.0,
        freeze_spread: bool = False,
    ) -> None:
        resolved_open = _resolve_angle_bounds(
            open_angles, _DEFAULT_OPEN_ANGLES, "open_angles"
        )
        resolved_closed = _resolve_angle_bounds(
            closed_angles, _DEFAULT_CLOSED_ANGLES, "closed_angles"
        )
        for idx, (open_rad, closed_rad) in enumerate(
            zip(resolved_open, resolved_closed, strict=True)
        ):
            if abs(closed_rad - open_rad) <= _MIN_ANGLE_SPAN_RAD:
                joint_name = LINKER_O30I_UNPREFIXED_JOINTS[idx]
                raise ValueError(
                    f"closed_angles and open_angles for {joint_name!r} must differ "
                    f"by > {_MIN_ANGLE_SPAN_RAD} rad"
                )

        deadband_val = _validate_finite_float(deadband, "deadband")
        if deadband_val < 0.0 or deadband_val > 1.0:
            raise ValueError(f"deadband must be in [0.0, 1.0], got {deadband!r}")
        if not isinstance(freeze_spread, bool):
            raise ValueError(f"freeze_spread must be a bool, got {freeze_spread!r}")

        self._open_angles: tuple[float, ...] = resolved_open
        self._closed_angles: tuple[float, ...] = resolved_closed
        self._deadband: float = deadband_val
        self._freeze_spread: bool = freeze_spread
        self._last_output: list[float] | None = None

    @property
    def open_angles(self) -> tuple[float, ...]:
        return self._open_angles

    @property
    def closed_angles(self) -> tuple[float, ...]:
        return self._closed_angles

    @property
    def deadband(self) -> float:
        return self._deadband

    @property
    def freeze_spread(self) -> bool:
        return self._freeze_spread

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HumanHandFrame) or not sample.is_valid():
            return None
        try:
            angles = extract_human_finger_angles(sample)
        except ValueError:
            return None

        ordered_rad = _extract_ordered_angles(angles)
        normalized: list[float] = []
        for idx, (rad, open_rad, closed_rad) in enumerate(
            zip(ordered_rad, self._open_angles, self._closed_angles, strict=True)
        ):
            if self._freeze_spread and idx in _SPREAD_INDICES:
                val = _NEUTRAL_SPREAD
            else:
                val = _clamp((rad - open_rad) / (closed_rad - open_rad), 0.0, 1.0)
            normalized.append(val)

        if profile.joint_limits:
            if len(profile.joint_limits) != _DOF:
                raise ValueError(
                    f"HandGroupProfile.joint_limits length {len(profile.joint_limits)} "
                    f"does not match dof {_DOF}"
                )
            normalized = [
                _clamp(val, lo, hi)
                for val, (lo, hi) in zip(normalized, profile.joint_limits, strict=True)
            ]

        if self._deadband > 0.0:
            if self._last_output is None:
                self._last_output = list(normalized)
            else:
                held = self._last_output
                for idx, curr in enumerate(normalized):
                    near_endpoint = (
                        curr <= ENDPOINT_OPEN_THRESHOLD
                        or curr >= ENDPOINT_CLOSE_THRESHOLD
                    )
                    if near_endpoint or abs(curr - held[idx]) >= self._deadband:
                        held[idx] = curr
                    else:
                        normalized[idx] = held[idx]

        return tuple(normalized)

    def reset(self) -> None:
        self._last_output = None


__all__ = [
    "ENDPOINT_CLOSE_THRESHOLD",
    "ENDPOINT_OPEN_THRESHOLD",
    "LinkerO30iRetargeter",
]
