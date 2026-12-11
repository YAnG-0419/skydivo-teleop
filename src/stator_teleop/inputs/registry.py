from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .avatar_exo import AvatarExoHandInput
from .base import ArmInputAdapter, HandInputAdapter, TriggerSource
from .gello import GelloArmInput, franka7_gello_config, ur6_gello_config
from .litchi_glove import LitchiGloveHandInput
from .manus import ManusHandInput
from .pico import PicoArmInput
from .synthetic import (
    SyntheticArmInput,
    SyntheticHandInput,
    SyntheticSkeletonHandInput,
)
from .triggers import KeyboardTriggerSource, UsbPedalTriggerSource

_ARM_INPUTS: dict[str, Callable[..., ArmInputAdapter]] = {}
_HAND_INPUTS: dict[str, Callable[..., HandInputAdapter]] = {}
_TRIGGER_SOURCES: dict[str, Callable[..., TriggerSource]] = {}


def register_arm_input(name: str, factory: Callable[..., ArmInputAdapter]) -> None:
    if not name or name == "none":
        raise ValueError(f"Invalid arm input name: {name!r}")
    _ARM_INPUTS[name] = factory


def register_hand_input(name: str, factory: Callable[..., HandInputAdapter]) -> None:
    if not name or name == "none":
        raise ValueError(f"Invalid hand input name: {name!r}")
    _HAND_INPUTS[name] = factory


def register_trigger_source(name: str, factory: Callable[..., TriggerSource]) -> None:
    if not name or name == "none":
        raise ValueError(f"Invalid trigger source name: {name!r}")
    _TRIGGER_SOURCES[name] = factory


def list_arm_inputs() -> tuple[str, ...]:
    return tuple(sorted(_ARM_INPUTS))


def list_hand_inputs() -> tuple[str, ...]:
    return tuple(sorted(_HAND_INPUTS))


def list_trigger_sources() -> tuple[str, ...]:
    return tuple(sorted(_TRIGGER_SOURCES))


def create_arm_input(name: str, **kwargs: Any) -> ArmInputAdapter | None:
    if name == "none":
        return None
    if name not in _ARM_INPUTS:
        supported = ", ".join(list_arm_inputs())
        raise KeyError(f"Unknown arm input {name!r}; registered: {supported}")
    return _ARM_INPUTS[name](**kwargs)


def create_hand_input(name: str, **kwargs: Any) -> HandInputAdapter | None:
    if name == "none":
        return None
    if name not in _HAND_INPUTS:
        supported = ", ".join(list_hand_inputs())
        raise KeyError(f"Unknown hand input {name!r}; registered: {supported}")
    return _HAND_INPUTS[name](**kwargs)


def create_trigger_source(name: str, **kwargs: Any) -> TriggerSource | None:
    if name == "none":
        return None
    if name not in _TRIGGER_SOURCES:
        supported = ", ".join(list_trigger_sources())
        raise KeyError(f"Unknown trigger source {name!r}; registered: {supported}")
    return _TRIGGER_SOURCES[name](**kwargs)


def _default_gello(**kwargs: Any) -> GelloArmInput:
    config_path = kwargs.pop("config_path", None)
    if config_path is not None:
        return GelloArmInput.from_yaml(config_path, **kwargs)
    arms = kwargs.pop("arms", None)
    if arms is not None:
        return GelloArmInput(arms, **kwargs)
    raise ValueError(
        "gello arm input requires config_path (YAML) or arms; "
        "use 'gello-franka' or 'gello-ur' for built-in defaults"
    )


def _default_gello_franka(**kwargs: Any) -> GelloArmInput:
    config_path = kwargs.pop("config_path", None)
    if config_path is not None:
        return GelloArmInput.from_yaml(config_path, **kwargs)
    left_port = str(kwargs.pop("left_port", "/dev/ttyUSB0"))
    right_port = str(kwargs.pop("right_port", "/dev/ttyUSB1"))
    return GelloArmInput(
        (
            franka7_gello_config("left", port=left_port),
            franka7_gello_config("right", port=right_port),
        ),
        **kwargs,
    )


def _default_gello_ur(**kwargs: Any) -> GelloArmInput:
    config_path = kwargs.pop("config_path", None)
    if config_path is not None:
        return GelloArmInput.from_yaml(config_path, **kwargs)
    left_port = str(kwargs.pop("left_port", "/dev/ttyUSB0"))
    right_port = str(kwargs.pop("right_port", "/dev/ttyUSB1"))
    return GelloArmInput(
        (
            ur6_gello_config("left", port=left_port),
            ur6_gello_config("right", port=right_port),
        ),
        **kwargs,
    )


register_arm_input("synthetic", SyntheticArmInput)
register_arm_input("pico", PicoArmInput)
register_arm_input("gello", _default_gello)
register_arm_input("gello-franka", _default_gello_franka)
register_arm_input("gello-ur", _default_gello_ur)

register_hand_input("synthetic", SyntheticHandInput)
register_hand_input("synthetic-skeleton", SyntheticSkeletonHandInput)
register_hand_input("avatar-exo", AvatarExoHandInput)
register_hand_input("manus", ManusHandInput)
register_hand_input("litchi-glove", LitchiGloveHandInput)

register_trigger_source("keyboard", KeyboardTriggerSource)
register_trigger_source("pedal", UsbPedalTriggerSource)
