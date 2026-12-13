from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from stator_teleop.core import ArmSide, EmbodimentProfile, get_profile

from .avatar_exo import AvatarExoHandInput
from .base import ArmInputAdapter, HandInputAdapter, TriggerSource
from .gello import (
    FRANKA7_START_JOINTS_DUO_LEFT,
    FRANKA7_START_JOINTS_DUO_RIGHT,
    FRANKA7_START_JOINTS_SINGLE,
    UR6_START_JOINTS_DEFAULT,
    GelloArmInput,
    SyntheticJointArmInput,
    franka7_gello_config,
    ur6_gello_config,
)
from .litchi_glove import LitchiGloveHandInput
from .manus import ManusHandInput
from .pico import PicoArmInput, PicoTriggerSource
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


def _resolve_profile_and_sides(
    raw_profile: Any,
    raw_sides: Any,
) -> tuple[EmbodimentProfile | None, tuple[ArmSide, ...]]:
    profile: EmbodimentProfile | None = None
    if isinstance(raw_profile, str):
        profile = get_profile(raw_profile)
    elif isinstance(raw_profile, EmbodimentProfile):
        profile = raw_profile
    elif raw_profile is not None:
        raise ValueError(
            f"profile must be a profile name, EmbodimentProfile, or None; "
            f"got {type(raw_profile).__name__}"
        )

    sides: tuple[ArmSide, ...]
    if raw_sides is not None:
        if isinstance(raw_sides, str | bytes) or not isinstance(raw_sides, Sequence):
            raise ValueError("sides must be a sequence of 'left'/'right'")
        sides = tuple(raw_sides)
        if not sides:
            raise ValueError("sides must be non-empty")
    elif profile is not None and profile.arms:
        sides = tuple(profile.arms.keys())
    else:
        sides = ("left", "right")
    return profile, sides


def _default_gello_franka(**kwargs: Any) -> GelloArmInput:
    config_path = kwargs.pop("config_path", None)
    raw_profile = kwargs.pop("profile", None)
    raw_sides = kwargs.pop("sides", None)
    left_port = kwargs.pop("left_port", None)
    right_port = kwargs.pop("right_port", None)
    if config_path is not None:
        return GelloArmInput.from_yaml(config_path, **kwargs)

    _, sides = _resolve_profile_and_sides(raw_profile, raw_sides)
    is_single = len(sides) == 1
    arms = []
    for side in sides:
        if side == "left":
            port = "/dev/ttyUSB0" if left_port is None else str(left_port)
            start_q = (
                FRANKA7_START_JOINTS_SINGLE
                if is_single
                else FRANKA7_START_JOINTS_DUO_LEFT
            )
        elif side == "right":
            default_port = "/dev/ttyUSB0" if is_single else "/dev/ttyUSB1"
            port = default_port if right_port is None else str(right_port)
            start_q = (
                FRANKA7_START_JOINTS_SINGLE
                if is_single
                else FRANKA7_START_JOINTS_DUO_RIGHT
            )
        else:
            port = "/dev/ttyUSB0"
            start_q = FRANKA7_START_JOINTS_SINGLE
        arms.append(franka7_gello_config(side, port=port, start_joints=start_q))
    return GelloArmInput(tuple(arms), **kwargs)


def _default_gello_ur(**kwargs: Any) -> GelloArmInput:
    config_path = kwargs.pop("config_path", None)
    raw_profile = kwargs.pop("profile", None)
    raw_sides = kwargs.pop("sides", None)
    left_port = kwargs.pop("left_port", None)
    right_port = kwargs.pop("right_port", None)
    if config_path is not None:
        return GelloArmInput.from_yaml(config_path, **kwargs)

    _, sides = _resolve_profile_and_sides(raw_profile, raw_sides)
    is_single = len(sides) == 1
    arms = []
    for side in sides:
        if side == "left":
            port = "/dev/ttyUSB0" if left_port is None else str(left_port)
        elif side == "right":
            default_port = "/dev/ttyUSB0" if is_single else "/dev/ttyUSB1"
            port = default_port if right_port is None else str(right_port)
        else:
            port = "/dev/ttyUSB0"
        arms.append(ur6_gello_config(side, port=port))
    return GelloArmInput(tuple(arms), **kwargs)


def _default_synthetic_joint(**kwargs: Any) -> SyntheticJointArmInput:
    if "sides_and_base" in kwargs:
        return SyntheticJointArmInput(**kwargs)

    raw_sides = kwargs.pop("sides", None)
    raw_profile = kwargs.pop("profile", None)
    num_joints = kwargs.pop("num_joints", None)
    joint_names_arg = kwargs.pop("joint_names", None)

    profile, sides = _resolve_profile_and_sides(raw_profile, raw_sides)

    sides_and_base: dict[ArmSide, tuple[float, ...]] = {}
    inferred_names: dict[ArmSide, tuple[str, ...]] = {}
    for side in sides:
        arm_prof = profile.arms.get(side) if profile is not None else None
        if (
            num_joints is None
            and arm_prof is not None
            and arm_prof.control_space == "joint"
            and arm_prof.joint_names
        ):
            dof = len(arm_prof.joint_names)
            names = arm_prof.joint_names
        else:
            dof = 7 if num_joints is None else int(num_joints)
            if dof <= 0:
                raise ValueError(f"num_joints must be > 0, got {dof}")
            names = (
                tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8))
                if dof == 7
                else tuple(f"{side}_joint{i}" for i in range(1, dof + 1))
            )

        if dof == len(FRANKA7_START_JOINTS_SINGLE):
            base_q = FRANKA7_START_JOINTS_SINGLE
        elif dof == len(UR6_START_JOINTS_DEFAULT):
            base_q = UR6_START_JOINTS_DEFAULT
        else:
            base_q = (0.0,) * dof

        sides_and_base[side] = base_q
        inferred_names[side] = names

    if "active_indices" not in kwargs and sides_and_base:
        min_dof = min(len(q) for q in sides_and_base.values())
        kwargs["active_indices"] = (0, 3) if min_dof >= 4 else (0,)

    return SyntheticJointArmInput(
        sides_and_base,
        joint_names=inferred_names if joint_names_arg is None else joint_names_arg,
        **kwargs,
    )


register_arm_input("synthetic", SyntheticArmInput)
register_arm_input("synthetic-joint", _default_synthetic_joint)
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
register_trigger_source("pico", PicoTriggerSource)
