from __future__ import annotations

from collections.abc import Sequence
import math

from stator_teleop.core.profiles import SHARPA_UNPREFIXED_JOINTS
from stator_teleop.core.types import ArmSide

_SHARPA_DOF = len(SHARPA_UNPREFIXED_JOINTS)
_SHARPA_NUMBERED_JOINTS: tuple[str, ...] = tuple(
    f"joint_{i}" for i in range(_SHARPA_DOF)
)
_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")


def ordered_sharpa_positions(
    names: Sequence[str],
    angles: Sequence[float],
    side: ArmSide | None = None,
) -> tuple[float, ...]:
    """Order 22-DOF Sharpa Wave SE hand joint angles in radians with zero scaling/clamping."""
    if len(names) != _SHARPA_DOF or len(angles) != _SHARPA_DOF:
        raise ValueError(f"Expected exactly {_SHARPA_DOF} Wave SE joints")
    if side is not None and side not in _VALID_SIDES:
        raise ValueError(f"Unknown Wave SE hand side: {side!r}")

    float_angles = tuple(float(a) for a in angles)
    if not all(math.isfinite(a) for a in float_angles):
        raise ValueError("Wave SE joint angles must be finite")

    normalized = tuple(names)
    if side is not None:
        prefix = f"{side}_"
        if all(name.startswith(prefix) for name in normalized):
            normalized = tuple(name.removeprefix(prefix) for name in normalized)
    else:
        for candidate in _VALID_SIDES:
            prefix = f"{candidate}_"
            if all(name.startswith(prefix) for name in normalized):
                normalized = tuple(name.removeprefix(prefix) for name in normalized)
                break

    by_name = dict(zip(normalized, float_angles, strict=True))
    order = (
        _SHARPA_NUMBERED_JOINTS
        if set(by_name) == set(_SHARPA_NUMBERED_JOINTS)
        else SHARPA_UNPREFIXED_JOINTS
    )
    if set(by_name) != set(order):
        raise ValueError("Unexpected Wave SE joint names")

    return tuple(by_name[name] for name in order)
