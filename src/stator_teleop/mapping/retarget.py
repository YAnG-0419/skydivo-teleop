from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from stator_teleop.core.profiles import HandGroupProfile
from stator_teleop.core.types import HandInputFrame, HandInputSample

from .low_pass import FirstOrderLowPassFilter
from .sharpa import ordered_sharpa_positions

_SIDE_PREFIXES: tuple[str, ...] = ("left_", "right_", "l_", "r_")


def _strip_side_prefix(name: str) -> str:
    for prefix in _SIDE_PREFIXES:
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


@runtime_checkable
class HandRetargeter(Protocol):
    """Pure Layer 2 hand retargeting contract from HandInputFrame to canonical hand joints."""

    @property
    def name(self) -> str: ...

    @property
    def supported_models(self) -> tuple[str, ...]: ...

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None: ...

    def reset(self) -> None: ...


class SharpaDirectRetargeter:
    """Direct 22-DOF Sharpa Wave SE joint reorderer (zero scaling/clamping)."""

    name: str = "sharpa-direct"
    supported_models: tuple[str, ...] = ("sharpa",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HandInputSample):
            return None
        return ordered_sharpa_positions(
            sample.joint_names,
            sample.positions,
            side=profile.side,
        )

    def reset(self) -> None:
        return None


class DirectJointHandRetargeter:
    """Generic direct-joint reorderer matching canonical_joints or unprefixed suffixes."""

    name: str = "direct-joint"
    supported_models: tuple[str, ...] = ("*",)

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HandInputSample):
            return None

        canonical = profile.canonical_joints
        dof = len(canonical)
        if len(sample.joint_names) != dof or len(sample.positions) != dof:
            raise ValueError(
                f"Expected {dof} hand joints for group {profile.group!r}, "
                f"got {len(sample.joint_names)} names and {len(sample.positions)} positions"
            )

        float_positions = tuple(float(v) for v in sample.positions)
        if not all(math.isfinite(v) for v in float_positions):
            raise ValueError("Hand joint positions must be finite")

        by_exact = dict(zip(sample.joint_names, float_positions, strict=True))
        if set(by_exact) == set(canonical):
            ordered = tuple(by_exact[name] for name in canonical)
        else:
            canonical_unprefixed = tuple(_strip_side_prefix(name) for name in canonical)
            sample_unprefixed = tuple(
                _strip_side_prefix(name) for name in sample.joint_names
            )
            by_unprefixed = dict(zip(sample_unprefixed, float_positions, strict=True))
            numbered = tuple(f"joint_{i}" for i in range(dof))

            if len(set(canonical_unprefixed)) == dof and set(by_unprefixed) == set(
                canonical_unprefixed
            ):
                ordered = tuple(by_unprefixed[name] for name in canonical_unprefixed)
            elif set(by_exact) == set(numbered):
                ordered = tuple(by_exact[name] for name in numbered)
            else:
                raise ValueError(
                    f"Hand joint names do not match profile {profile.group!r} "
                    f"({profile.hand_model})"
                )

        if profile.joint_limits:
            if len(profile.joint_limits) != dof:
                raise ValueError(
                    f"HandGroupProfile.joint_limits length {len(profile.joint_limits)} "
                    f"does not match dof {dof}"
                )
            ordered = tuple(
                min(hi, max(lo, value))
                for value, (lo, hi) in zip(ordered, profile.joint_limits, strict=True)
            )
        return ordered

    def reset(self) -> None:
        return None


class LowPassHandRetargeter:
    """Stateful first-order low-pass filter decorator around any HandRetargeter."""

    def __init__(self, inner: HandRetargeter, alpha: float) -> None:
        self._inner = inner
        self._lpf = FirstOrderLowPassFilter(alpha)

    @property
    def inner(self) -> HandRetargeter:
        return self._inner

    @property
    def alpha(self) -> float:
        return self._lpf.alpha

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supported_models(self) -> tuple[str, ...]:
        return self._inner.supported_models

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        raw = self._inner.retarget(sample, profile)
        if raw is None:
            return None
        filtered = self._lpf.update(raw)
        return tuple(float(v) for v in filtered)

    def reset(self) -> None:
        self._lpf.reset()
        self._inner.reset()
