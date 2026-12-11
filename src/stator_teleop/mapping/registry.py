from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from stator_teleop.core.profiles import HandGroupProfile
from stator_teleop.core.types import HandInputFrame, HandInputSample, HumanHandFrame

from .low_pass import validate_lp_alpha
from .retarget import (
    DirectJointHandRetargeter,
    HandRetargeter,
    LowPassHandRetargeter,
    SharpaDirectRetargeter,
)
from .retarget_hands import (
    LinkerG20Retargeter,
    SharpaSkeletonRetargeter,
    WujiHandRetargeter,
)
from .retarget_o30i import LinkerO30iRetargeter

_HAND_RETARGETERS: dict[str, Callable[..., HandRetargeter]] = {}


def register_hand_retargeter(
    name: str,
    factory: Callable[..., HandRetargeter],
) -> None:
    """Register a Layer 2 HandRetargeter factory under a unique name."""
    if not name or name == "auto":
        raise ValueError(f"Invalid hand retargeter name: {name!r}")
    _HAND_RETARGETERS[name] = factory


def get_hand_retargeter(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
) -> HandRetargeter:
    """Instantiate a registered HandRetargeter by name with optional keyword config."""
    if name not in _HAND_RETARGETERS:
        supported = ", ".join(sorted(_HAND_RETARGETERS))
        raise KeyError(f"Unknown hand retargeter {name!r}; registered: {supported}")
    factory = _HAND_RETARGETERS[name]
    remaining_cfg = dict(config) if config else {}
    raw_lp_alpha = remaining_cfg.pop("lp_alpha", None)
    lp_alpha: float | None = None
    if raw_lp_alpha is not None:
        lp_alpha = validate_lp_alpha(raw_lp_alpha, label="lp_alpha")
    retargeter = factory(**remaining_cfg) if remaining_cfg else factory()
    if lp_alpha is not None and lp_alpha < 1.0:
        return LowPassHandRetargeter(retargeter, alpha=lp_alpha)
    return retargeter


def list_hand_retargeters() -> tuple[str, ...]:
    """Return sorted registered HandRetargeter names."""
    return tuple(sorted(_HAND_RETARGETERS))


def resolve_hand_retargeter(
    name: str,
    sample: HandInputFrame,
    profile: HandGroupProfile,
    *,
    config: Mapping[str, Any] | None = None,
) -> HandRetargeter:
    """Resolve an explicit retargeter name or auto-select by sample type and hand model."""
    if name != "auto":
        return get_hand_retargeter(name, config=config)

    if isinstance(sample, HandInputSample):
        if profile.hand_model == "sharpa" and "sharpa-direct" in _HAND_RETARGETERS:
            return get_hand_retargeter("sharpa-direct", config=config)
        return get_hand_retargeter("direct-joint", config=config)

    if isinstance(sample, HumanHandFrame):
        candidate = f"{profile.hand_model}-skeleton"
        return get_hand_retargeter(candidate, config=config)

    raise TypeError(f"Unsupported HandInputFrame type: {type(sample).__name__}")


register_hand_retargeter("sharpa-direct", SharpaDirectRetargeter)
register_hand_retargeter("direct-joint", DirectJointHandRetargeter)
register_hand_retargeter("sharpa-skeleton", SharpaSkeletonRetargeter)
register_hand_retargeter("wuji-skeleton", WujiHandRetargeter)
register_hand_retargeter("linker_g20-skeleton", LinkerG20Retargeter)
register_hand_retargeter("linker_o30i-skeleton", LinkerO30iRetargeter)
