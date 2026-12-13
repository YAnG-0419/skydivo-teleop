from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Any, Protocol

import yaml

from stator_teleop.core import (
    UR6_UNPREFIXED_JOINTS,
    ArmJointSample,
    ArmSide,
    InputHealth,
    JointMappingMode,
)
from stator_teleop.inputs.background import BackgroundPoller

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_UR6_JOINT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
_UR6_DEFAULT_SIGNS: tuple[float, ...] = (1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
UR6_START_JOINTS_DEFAULT: tuple[float, ...] = (
    0.0,
    -math.pi / 2.0,
    math.pi / 2.0,
    -math.pi / 2.0,
    -math.pi / 2.0,
    0.0,
)

_FRANKA7_JOINT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
_FRANKA7_DEFAULT_SIGNS: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
FRANKA7_START_JOINTS_SINGLE: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    -1.5707963,
    0.0,
    1.5707963,
    0.0,
)
FRANKA7_START_JOINTS_DUO_LEFT: tuple[float, ...] = (
    -1.57,
    -0.80,
    1.80,
    -3.00,
    1.40,
    1.50,
    -2.10,
)
FRANKA7_START_JOINTS_DUO_RIGHT: tuple[float, ...] = (
    1.57,
    -0.80,
    -1.80,
    -3.00,
    -1.40,
    1.50,
    2.10,
)

DYNAMIXEL_PROTOCOL_VERSION: float = 2.0
ADDR_TORQUE_ENABLE: int = 64
_TORQUE_DISABLE_VALUE: int = 0
ADDR_PRESENT_POSITION: int = 132
LEN_PRESENT_POSITION: int = 4
DYNAMIXEL_TICKS_PER_REV: float = 4096.0
DEFAULT_BAUDRATE: int = 57600
DEFAULT_STALE_TIMEOUT_S: float = 0.25
DEFAULT_MAX_JOINT_JUMP_RAD: float = 0.35
DEFAULT_POLL_INTERVAL_S: float = 0.0002
DEFAULT_SERIAL_TIMEOUT_S: float = 0.01

_ALLOWED_ARM_YAML_KEYS: frozenset[str] = frozenset(
    {
        "side",
        "port",
        "baudrate",
        "joint_ids",
        "joint_signs",
        "direction_correction",
        "joint_offsets",
        "joint_offsets_rad",
        "start_joints",
        "joint_names",
        "joint_sensitivity",
        "max_relative_delta",
        "max_target_velocity",
        "default_gripped",
        "mapping_mode",
        "stale_timeout_s",
        "max_joint_jump_rad",
        "disable_torque_on_start",
        "poll_interval_s",
        "filter_min_cutoff",
        "gripper",
    }
)
_ALLOWED_GRIPPER_YAML_KEYS: frozenset[str] = frozenset(
    {"motor_id", "open_deg", "close_deg"}
)


class DynamixelBus(Protocol):
    """Minimal read-only Dynamixel bus interface with startup torque-disable."""

    def read_raw_radians(self) -> tuple[float, ...] | None: ...

    def disable_torque(self, motor_ids: Sequence[int]) -> None: ...

    def close(self) -> None: ...


RawAngleReader = Callable[[], Sequence[float] | None]
ReaderFactory = Callable[["GelloArmConfig"], RawAngleReader]
BusFactory = Callable[["GelloArmConfig"], DynamixelBus]


def _validate_side(side: Any) -> ArmSide:
    if side not in _VALID_SIDES:
        raise ValueError(f"Unknown arm side {side!r}; expected one of {_VALID_SIDES!r}")
    return side


def _validate_real_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def _validate_signs(
    signs: Sequence[float], label: str = "joint_signs"
) -> tuple[float, ...]:
    validated: list[float] = []
    for idx, sign in enumerate(signs):
        val = _validate_real_float(sign, f"{label}[{idx}]")
        if val not in (-1.0, 1.0):
            raise ValueError(f"{label}[{idx}] must be -1.0 or +1.0, got {sign!r}")
        validated.append(val)
    return tuple(validated)


def _validate_non_negative_vector(
    values: Sequence[float], dof: int, label: str
) -> tuple[float, ...]:
    vals = tuple(values)
    if len(vals) != dof:
        raise ValueError(
            f"{label} length {len(vals)} must match joint_ids length {dof}"
        )
    validated: list[float] = []
    for idx, raw in enumerate(vals):
        v = _validate_real_float(raw, f"{label}[{idx}]")
        if v < 0.0:
            raise ValueError(f"{label}[{idx}] must be >= 0.0, got {raw!r}")
        validated.append(v)
    return tuple(validated)


def _ticks_to_radians(raw_ticks: int) -> float:
    ticks = int(raw_ticks)
    if ticks > 0x7FFFFFFF:
        ticks -= 0x100000000
    return (ticks / (DYNAMIXEL_TICKS_PER_REV / 2.0)) * math.pi


def _wrap_delta(delta: float) -> float:
    return ((delta + math.pi) % (2.0 * math.pi)) - math.pi


@dataclass(frozen=True, slots=True)
class GelloGripperConfig:
    """Optional Dynamixel gripper servo configuration on a GELLO leader arm."""

    motor_id: int
    open_deg: float
    close_deg: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.motor_id, bool)
            or not isinstance(self.motor_id, int)
            or self.motor_id < 0
        ):
            raise ValueError(
                f"gripper.motor_id must be a non-negative int, got {self.motor_id!r}"
            )
        open_d = _validate_real_float(self.open_deg, "gripper.open_deg")
        close_d = _validate_real_float(self.close_deg, "gripper.close_deg")
        if abs(close_d - open_d) <= 1e-6:
            raise ValueError(
                "gripper.close_deg and gripper.open_deg must differ by > 1e-6 deg"
            )
        object.__setattr__(self, "open_deg", open_d)
        object.__setattr__(self, "close_deg", close_d)

    def normalize_rad(self, raw_rad: float) -> float:
        """Map raw gripper servo angle (rad) into normalized [0.0=open, 1.0=closed]."""
        val = _validate_real_float(raw_rad, "raw_rad")
        deg = math.degrees(val)
        norm = (deg - self.open_deg) / (self.close_deg - self.open_deg)
        return max(0.0, min(1.0, norm))


@dataclass(frozen=True, slots=True)
class GelloArmConfig:
    """Read-only GELLO Dynamixel leader arm configuration."""

    side: ArmSide
    joint_ids: tuple[int, ...]
    joint_names: tuple[str, ...]
    joint_signs: tuple[float, ...]
    joint_offsets_rad: tuple[float, ...]
    port: str = "/dev/ttyUSB0"
    baudrate: int = DEFAULT_BAUDRATE
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S
    gripper: GelloGripperConfig | None = None
    disable_torque_on_start: bool = True
    max_joint_jump_rad: float | None = DEFAULT_MAX_JOINT_JUMP_RAD
    start_joints: tuple[float, ...] = ()
    direction_correction: tuple[float, ...] | None = None
    joint_sensitivity: tuple[float, ...] | None = None
    max_relative_delta: tuple[float, ...] | None = None
    max_target_velocity: tuple[float, ...] | None = None
    default_gripped: bool | None = None
    mapping_mode: JointMappingMode | None = None
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    filter_min_cutoff: float | None = None

    @property
    def joint_offsets(self) -> tuple[float, ...]:
        return self.joint_offsets_rad

    @property
    def effective_joint_signs(self) -> tuple[float, ...]:
        if self.direction_correction is None:
            return self.joint_signs
        return tuple(
            s * c
            for s, c in zip(self.joint_signs, self.direction_correction, strict=True)
        )

    @property
    def all_motor_ids(self) -> tuple[int, ...]:
        if self.gripper is None:
            return self.joint_ids
        return (*self.joint_ids, self.gripper.motor_id)

    def __post_init__(self) -> None:
        _validate_side(self.side)

        joint_ids = tuple(self.joint_ids)
        joint_names = tuple(self.joint_names)
        if not joint_ids:
            raise ValueError("joint_ids must be non-empty")

        dof = len(joint_ids)
        if (
            (joint_names and len(joint_names) != dof)
            or len(self.joint_signs) != dof
            or len(self.joint_offsets_rad) != dof
        ):
            raise ValueError(
                "joint_ids, joint_names, joint_signs, and joint_offsets_rad must have "
                "equal non-zero length"
            )

        seen_ids: set[int] = set()
        validated_ids: list[int] = []
        for idx, jid in enumerate(joint_ids):
            if isinstance(jid, bool) or not isinstance(jid, int) or jid < 0:
                raise ValueError(
                    f"joint_ids[{idx}] must be a non-negative int, got {jid!r}"
                )
            if jid in seen_ids:
                raise ValueError(f"Duplicate Dynamixel servo ID {jid} in joint_ids")
            seen_ids.add(jid)
            validated_ids.append(jid)

        validated_names: list[str] = []
        for idx, name in enumerate(joint_names):
            if not isinstance(name, str) or not name:
                raise ValueError(f"joint_names[{idx}] must be a non-empty string")
            validated_names.append(name)

        validated_signs = _validate_signs(self.joint_signs)
        validated_offsets = tuple(
            _validate_real_float(offset, f"joint_offsets_rad[{idx}]")
            for idx, offset in enumerate(self.joint_offsets_rad)
        )

        if not isinstance(self.port, str) or not self.port:
            raise ValueError("port must be a non-empty string")
        if (
            isinstance(self.baudrate, bool)
            or not isinstance(self.baudrate, int)
            or self.baudrate <= 0
        ):
            raise ValueError("baudrate must be a positive integer")
        stale_timeout = _validate_real_float(self.stale_timeout_s, "stale_timeout_s")
        if stale_timeout <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")

        if self.gripper is not None:
            if not isinstance(self.gripper, GelloGripperConfig):
                raise ValueError(
                    f"gripper must be a GelloGripperConfig or None, got {self.gripper!r}"
                )
            if self.gripper.motor_id in seen_ids:
                raise ValueError(
                    f"gripper.motor_id {self.gripper.motor_id} conflicts with joint_ids"
                )

        if not isinstance(self.disable_torque_on_start, bool):
            raise ValueError(
                "disable_torque_on_start must be a bool, "
                f"got {self.disable_torque_on_start!r}"
            )

        max_jump: float | None
        if self.max_joint_jump_rad is None:
            max_jump = None
        else:
            max_jump = _validate_real_float(
                self.max_joint_jump_rad, "max_joint_jump_rad"
            )
            if max_jump <= 0.0:
                raise ValueError("max_joint_jump_rad must be finite and > 0.0")

        start_joints_tuple = tuple(self.start_joints)
        if start_joints_tuple and len(start_joints_tuple) != dof:
            raise ValueError(
                f"start_joints length {len(start_joints_tuple)} must match "
                f"joint_ids length {dof}"
            )
        validated_start_joints = tuple(
            _validate_real_float(q, f"start_joints[{idx}]")
            for idx, q in enumerate(start_joints_tuple)
        )

        validated_dir_corr: tuple[float, ...] | None = None
        if self.direction_correction is not None:
            dir_tuple = tuple(self.direction_correction)
            if len(dir_tuple) != dof:
                raise ValueError(
                    f"direction_correction length {len(dir_tuple)} must match "
                    f"joint_ids length {dof}"
                )
            validated_dir_corr = _validate_signs(
                dir_tuple, label="direction_correction"
            )

        validated_sensitivity: tuple[float, ...] | None = None
        if self.joint_sensitivity is not None:
            validated_sensitivity = _validate_non_negative_vector(
                self.joint_sensitivity, dof, "joint_sensitivity"
            )

        validated_max_delta: tuple[float, ...] | None = None
        if self.max_relative_delta is not None:
            validated_max_delta = _validate_non_negative_vector(
                self.max_relative_delta, dof, "max_relative_delta"
            )

        validated_max_vel: tuple[float, ...] | None = None
        if self.max_target_velocity is not None:
            validated_max_vel = _validate_non_negative_vector(
                self.max_target_velocity, dof, "max_target_velocity"
            )

        if self.default_gripped is not None and not isinstance(
            self.default_gripped, bool
        ):
            raise ValueError(
                f"default_gripped must be a bool or None, got {self.default_gripped!r}"
            )

        if self.mapping_mode is not None and self.mapping_mode not in (
            "absolute",
            "relative",
        ):
            raise ValueError(
                f"mapping_mode must be 'absolute', 'relative', or None, "
                f"got {self.mapping_mode!r}"
            )

        poll_interval = _validate_real_float(self.poll_interval_s, "poll_interval_s")
        if poll_interval < 0.0:
            raise ValueError("poll_interval_s must be finite and >= 0.0")

        filter_cutoff: float | None
        if self.filter_min_cutoff is None:
            filter_cutoff = None
        else:
            filter_cutoff = _validate_real_float(
                self.filter_min_cutoff, "filter_min_cutoff"
            )
            if filter_cutoff < 0.0:
                raise ValueError("filter_min_cutoff must be finite and >= 0.0")

        object.__setattr__(self, "joint_ids", tuple(validated_ids))
        object.__setattr__(self, "joint_names", tuple(validated_names))
        object.__setattr__(self, "joint_signs", validated_signs)
        object.__setattr__(self, "joint_offsets_rad", validated_offsets)
        object.__setattr__(self, "stale_timeout_s", stale_timeout)
        object.__setattr__(self, "max_joint_jump_rad", max_jump)
        object.__setattr__(self, "start_joints", validated_start_joints)
        object.__setattr__(self, "direction_correction", validated_dir_corr)
        object.__setattr__(self, "joint_sensitivity", validated_sensitivity)
        object.__setattr__(self, "max_relative_delta", validated_max_delta)
        object.__setattr__(self, "max_target_velocity", validated_max_vel)
        object.__setattr__(self, "poll_interval_s", poll_interval)
        object.__setattr__(self, "filter_min_cutoff", filter_cutoff)


def ur6_gello_config(
    side: ArmSide = "left",
    *,
    port: str = "/dev/ttyUSB0",
    joint_offsets_rad: Sequence[float] | None = None,
    joint_signs: Sequence[float] | None = None,
    baudrate: int = DEFAULT_BAUDRATE,
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
    gripper: GelloGripperConfig | None = None,
    start_joints: Sequence[float] | None = None,
    disable_torque_on_start: bool = True,
    max_joint_jump_rad: float | None = DEFAULT_MAX_JOINT_JUMP_RAD,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    filter_min_cutoff: float | None = None,
    max_target_velocity: Sequence[float] | None = None,
) -> GelloArmConfig:
    """Create a 6-DOF UR GELLO leader arm configuration."""
    _validate_side(side)
    signs = _UR6_DEFAULT_SIGNS if joint_signs is None else tuple(joint_signs)
    offsets = (
        (0.0,) * len(_UR6_JOINT_IDS)
        if joint_offsets_rad is None
        else tuple(joint_offsets_rad)
    )
    start_q = () if start_joints is None else tuple(start_joints)
    return GelloArmConfig(
        side=side,
        joint_ids=_UR6_JOINT_IDS,
        joint_names=tuple(f"{side}_{j}" for j in UR6_UNPREFIXED_JOINTS),
        joint_signs=signs,
        joint_offsets_rad=offsets,
        port=port,
        baudrate=baudrate,
        stale_timeout_s=stale_timeout_s,
        gripper=gripper,
        disable_torque_on_start=disable_torque_on_start,
        max_joint_jump_rad=max_joint_jump_rad,
        start_joints=start_q,
        poll_interval_s=poll_interval_s,
        filter_min_cutoff=filter_min_cutoff,
        max_target_velocity=(
            None if max_target_velocity is None else tuple(max_target_velocity)
        ),
    )


def franka7_gello_config(
    side: ArmSide = "left",
    *,
    port: str = "/dev/ttyUSB0",
    joint_offsets_rad: Sequence[float] | None = None,
    joint_signs: Sequence[float] | None = None,
    baudrate: int = DEFAULT_BAUDRATE,
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S,
    gripper: GelloGripperConfig | None = None,
    start_joints: Sequence[float] | None = None,
    disable_torque_on_start: bool = True,
    max_joint_jump_rad: float | None = DEFAULT_MAX_JOINT_JUMP_RAD,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    filter_min_cutoff: float | None = None,
    max_target_velocity: Sequence[float] | None = None,
) -> GelloArmConfig:
    """Create a 7-DOF Franka FR3 GELLO leader arm configuration."""
    _validate_side(side)
    signs = _FRANKA7_DEFAULT_SIGNS if joint_signs is None else tuple(joint_signs)
    offsets = (
        (0.0,) * len(_FRANKA7_JOINT_IDS)
        if joint_offsets_rad is None
        else tuple(joint_offsets_rad)
    )
    start_q = () if start_joints is None else tuple(start_joints)
    return GelloArmConfig(
        side=side,
        joint_ids=_FRANKA7_JOINT_IDS,
        joint_names=tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
        joint_signs=signs,
        joint_offsets_rad=offsets,
        port=port,
        baudrate=baudrate,
        stale_timeout_s=stale_timeout_s,
        gripper=gripper,
        disable_torque_on_start=disable_torque_on_start,
        max_joint_jump_rad=max_joint_jump_rad,
        start_joints=start_q,
        poll_interval_s=poll_interval_s,
        filter_min_cutoff=filter_min_cutoff,
        max_target_velocity=(
            None if max_target_velocity is None else tuple(max_target_velocity)
        ),
    )


def calibrate_gello_offsets(
    raw_angles_rad: Sequence[float],
    reference_robot_q: Sequence[float],
    joint_signs: Sequence[float],
) -> tuple[float, ...]:
    """Compute exact zero offsets so ``sign_i * (raw_i - offset_i) == ref_i``."""
    dof = len(raw_angles_rad)
    if dof == 0:
        raise ValueError("calibrate_gello_offsets requires at least one joint")
    if len(reference_robot_q) != dof or len(joint_signs) != dof:
        raise ValueError(
            "raw_angles_rad, reference_robot_q, and joint_signs must have equal length"
        )

    validated_signs = _validate_signs(joint_signs)
    offsets: list[float] = []
    for idx, (raw, ref, sign) in enumerate(
        zip(raw_angles_rad, reference_robot_q, validated_signs, strict=True)
    ):
        raw_f = _validate_real_float(raw, f"raw_angles_rad[{idx}]")
        ref_f = _validate_real_float(ref, f"reference_robot_q[{idx}]")
        offsets.append(raw_f - sign * ref_f)
    return tuple(offsets)


def calibrate_gello_offsets_pi2(
    raw_angles_rad: Sequence[float],
    start_joints: Sequence[float],
    joint_signs: Sequence[float],
) -> tuple[float, ...]:
    """Compute pi/2-quantized offsets matching official gello_get_offset.py.

    For each joint i, selects the integer multiple ``k * (pi / 2)`` that
    minimizes ``abs(sign_i * (raw_i - offset_i) - start_i)``.
    """
    exact = calibrate_gello_offsets(raw_angles_rad, start_joints, joint_signs)
    quarter_turn = math.pi / 2.0
    quantized: list[float] = []
    for exact_offset in exact:
        k = round(exact_offset / quarter_turn)
        quantized.append(0.0 if k == 0 else k * quarter_turn)
    return tuple(quantized)


def calibrate_gello_gripper(
    open_raw_rad: float,
    close_raw_rad: float | None = None,
    *,
    default_span_deg: float = 42.0,
) -> tuple[float, float]:
    """Compute ``(open_deg, close_deg)`` gripper calibration endpoints.

    When ``close_raw_rad`` is omitted, uses the official GELLO 42-degree span
    heuristic: ``(open_deg, open_deg - default_span_deg)``.
    """
    open_f = _validate_real_float(open_raw_rad, "open_raw_rad")
    open_deg = math.degrees(open_f)
    if close_raw_rad is None:
        span = _validate_real_float(default_span_deg, "default_span_deg")
        if abs(span) <= 1e-6:
            raise ValueError("default_span_deg must be non-zero")
        return open_deg, open_deg - span

    close_f = _validate_real_float(close_raw_rad, "close_raw_rad")
    close_deg = math.degrees(close_f)
    if abs(close_deg - open_deg) <= 1e-6:
        raise ValueError("open_raw_rad and close_raw_rad must differ by > 1e-6 deg")
    return open_deg, close_deg


def _require_sequence(value: Any, label: str) -> Sequence[Any]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a list, got {type(value).__name__}")
    return value


def save_gello_yaml(path: Path | str, arms: Sequence[GelloArmConfig]) -> Path:
    """Persist GELLO arm configurations to a clean YAML file."""
    arm_list = tuple(arms)
    if not arm_list:
        raise ValueError("save_gello_yaml requires at least one GelloArmConfig")

    seen_sides: set[ArmSide] = set()
    serialized: list[dict[str, Any]] = []
    for cfg in arm_list:
        if not isinstance(cfg, GelloArmConfig):
            raise ValueError(
                f"Expected GelloArmConfig entries, got {type(cfg).__name__}"
            )
        if cfg.side in seen_sides:
            raise ValueError(f"Duplicate GelloArmConfig for side {cfg.side!r}")
        seen_sides.add(cfg.side)

        entry: dict[str, Any] = {
            "side": cfg.side,
            "port": cfg.port,
            "baudrate": cfg.baudrate,
            "joint_ids": list(cfg.joint_ids),
            "joint_signs": [float(s) for s in cfg.joint_signs],
            "joint_offsets": [float(o) for o in cfg.joint_offsets_rad],
            "start_joints": [float(q) for q in cfg.start_joints],
            "joint_names": list(cfg.joint_names),
            "stale_timeout_s": float(cfg.stale_timeout_s),
            "max_joint_jump_rad": (
                None
                if cfg.max_joint_jump_rad is None
                else float(cfg.max_joint_jump_rad)
            ),
            "disable_torque_on_start": bool(cfg.disable_torque_on_start),
        }
        if cfg.direction_correction is not None:
            entry["direction_correction"] = [float(s) for s in cfg.direction_correction]
        if cfg.joint_sensitivity is not None:
            entry["joint_sensitivity"] = [float(s) for s in cfg.joint_sensitivity]
        if cfg.max_relative_delta is not None:
            entry["max_relative_delta"] = [float(d) for d in cfg.max_relative_delta]
        if cfg.max_target_velocity is not None:
            entry["max_target_velocity"] = [float(v) for v in cfg.max_target_velocity]
        if cfg.default_gripped is not None:
            entry["default_gripped"] = bool(cfg.default_gripped)
        if cfg.mapping_mode is not None:
            entry["mapping_mode"] = cfg.mapping_mode
        if cfg.poll_interval_s != DEFAULT_POLL_INTERVAL_S:
            entry["poll_interval_s"] = float(cfg.poll_interval_s)
        if cfg.filter_min_cutoff is not None:
            entry["filter_min_cutoff"] = float(cfg.filter_min_cutoff)
        if cfg.gripper is not None:
            entry["gripper"] = {
                "motor_id": cfg.gripper.motor_id,
                "open_deg": float(cfg.gripper.open_deg),
                "close_deg": float(cfg.gripper.close_deg),
            }
        serialized.append(entry)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump({"arms": serialized}, sort_keys=False)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def load_gello_yaml(path: Path | str) -> tuple[GelloArmConfig, ...]:
    """Load and strictly validate GELLO arm configurations from a YAML file."""
    in_path = Path(path)
    raw_text = in_path.read_text(encoding="utf-8")
    try:
        doc = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {in_path}: {exc}") from exc

    if not isinstance(doc, Mapping):
        raise ValueError(f"GELLO YAML {in_path} must contain a top-level mapping")
    if "arms" not in doc:
        raise ValueError(f"GELLO YAML {in_path} is missing required 'arms' list")

    raw_arms = _require_sequence(doc["arms"], "arms")
    if not raw_arms:
        raise ValueError(f"GELLO YAML {in_path} 'arms' list must be non-empty")

    configs: list[GelloArmConfig] = []
    seen_sides: set[ArmSide] = set()
    for idx, entry in enumerate(raw_arms):
        label = f"arms[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} must be a mapping")

        unknown_keys = set(entry) - _ALLOWED_ARM_YAML_KEYS
        if unknown_keys:
            raise ValueError(f"{label} contains unknown keys: {sorted(unknown_keys)!r}")

        if "joint_offsets" in entry and "joint_offsets_rad" in entry:
            raise ValueError(
                f"{label} must specify only one of 'joint_offsets' or 'joint_offsets_rad'"
            )

        for req in ("side", "port", "joint_ids", "joint_signs"):
            if req not in entry:
                raise ValueError(f"{label} is missing required key {req!r}")

        mapping_mode = entry.get("mapping_mode")
        joint_ids = tuple(_require_sequence(entry["joint_ids"], f"{label}.joint_ids"))
        joint_signs = tuple(
            _require_sequence(entry["joint_signs"], f"{label}.joint_signs")
        )
        if "joint_offsets" not in entry and "joint_offsets_rad" not in entry:
            if mapping_mode == "relative":
                joint_offsets: tuple[Any, ...] = (0.0,) * len(joint_ids)
            else:
                raise ValueError(f"{label} is missing required key 'joint_offsets'")
        else:
            offsets_raw = entry.get("joint_offsets", entry.get("joint_offsets_rad"))
            joint_offsets = tuple(
                _require_sequence(offsets_raw, f"{label}.joint_offsets")
            )
        joint_names = (
            ()
            if entry.get("joint_names") is None
            else tuple(_require_sequence(entry["joint_names"], f"{label}.joint_names"))
        )
        start_joints = (
            ()
            if entry.get("start_joints") is None
            else tuple(
                _require_sequence(entry["start_joints"], f"{label}.start_joints")
            )
        )
        direction_correction = (
            None
            if entry.get("direction_correction") is None
            else tuple(
                _require_sequence(
                    entry["direction_correction"], f"{label}.direction_correction"
                )
            )
        )
        joint_sensitivity = (
            None
            if entry.get("joint_sensitivity") is None
            else tuple(
                _require_sequence(
                    entry["joint_sensitivity"], f"{label}.joint_sensitivity"
                )
            )
        )
        max_relative_delta = (
            None
            if entry.get("max_relative_delta") is None
            else tuple(
                _require_sequence(
                    entry["max_relative_delta"], f"{label}.max_relative_delta"
                )
            )
        )
        max_target_velocity: tuple[Any, ...] | None = None
        raw_max_vel = entry.get("max_target_velocity")
        if raw_max_vel is not None:
            if isinstance(raw_max_vel, bool):
                raise ValueError(
                    f"{label}.max_target_velocity must be a number or list of numbers, "
                    f"got {raw_max_vel!r}"
                )
            if isinstance(raw_max_vel, int | float):
                scalar_vel = _validate_real_float(
                    raw_max_vel, f"{label}.max_target_velocity"
                )
                max_target_velocity = (scalar_vel,) * len(joint_ids)
            else:
                max_target_velocity = tuple(
                    _require_sequence(raw_max_vel, f"{label}.max_target_velocity")
                )
        default_gripped = entry.get("default_gripped")

        gripper_cfg: GelloGripperConfig | None = None
        if entry.get("gripper") is not None:
            raw_gripper = entry["gripper"]
            if not isinstance(raw_gripper, Mapping):
                raise ValueError(f"{label}.gripper must be a mapping or null")
            unknown_g = set(raw_gripper) - _ALLOWED_GRIPPER_YAML_KEYS
            if unknown_g:
                raise ValueError(
                    f"{label}.gripper contains unknown keys: {sorted(unknown_g)!r}"
                )
            for req_g in ("motor_id", "open_deg", "close_deg"):
                if req_g not in raw_gripper:
                    raise ValueError(
                        f"{label}.gripper is missing required key {req_g!r}"
                    )
            gripper_cfg = GelloGripperConfig(
                motor_id=raw_gripper["motor_id"],
                open_deg=raw_gripper["open_deg"],
                close_deg=raw_gripper["close_deg"],
            )

        cfg = GelloArmConfig(
            side=entry["side"],
            port=entry["port"],
            baudrate=entry.get("baudrate", DEFAULT_BAUDRATE),
            joint_ids=joint_ids,
            joint_names=joint_names,
            joint_signs=joint_signs,
            joint_offsets_rad=joint_offsets,
            stale_timeout_s=entry.get("stale_timeout_s", DEFAULT_STALE_TIMEOUT_S),
            gripper=gripper_cfg,
            disable_torque_on_start=entry.get("disable_torque_on_start", True),
            max_joint_jump_rad=entry.get(
                "max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP_RAD
            ),
            start_joints=start_joints,
            direction_correction=direction_correction,
            joint_sensitivity=joint_sensitivity,
            max_relative_delta=max_relative_delta,
            max_target_velocity=max_target_velocity,
            default_gripped=default_gripped,
            mapping_mode=mapping_mode,
            poll_interval_s=entry.get("poll_interval_s", DEFAULT_POLL_INTERVAL_S),
            filter_min_cutoff=entry.get("filter_min_cutoff"),
        )
        if cfg.side in seen_sides:
            raise ValueError(f"Duplicate arm side {cfg.side!r} in {in_path}")
        seen_sides.add(cfg.side)
        configs.append(cfg)

    return tuple(configs)


def _configure_serial_timeout(port_handler: Any, serial_timeout_s: float) -> None:
    ser = getattr(port_handler, "ser", None)
    if ser is not None:
        ser.timeout = serial_timeout_s


def _open_dynamixel_port(
    dxl_module: Any,
    port: str,
    baudrate: int,
    *,
    serial_timeout_s: float = DEFAULT_SERIAL_TIMEOUT_S,
) -> Any:
    timeout = _validate_real_float(serial_timeout_s, "serial_timeout_s")
    if timeout < 0.0:
        raise ValueError("serial_timeout_s must be finite and >= 0.0")

    port_handler = dxl_module.PortHandler(port)
    if not port_handler.openPort():
        raise RuntimeError(f"Failed to open GELLO serial port {port!r}")
    _configure_serial_timeout(port_handler, timeout)
    if not port_handler.setBaudRate(baudrate):
        port_handler.closePort()
        raise RuntimeError(
            f"Failed to set baudrate {baudrate} on GELLO serial port {port!r}"
        )
    # Re-apply after setBaudRate() because dynamixel_sdk.PortHandler.setBaudRate()
    # recreates self.ser via setupPort() with timeout=0.
    _configure_serial_timeout(port_handler, timeout)
    return port_handler


class DynamixelSdkBus:
    """Strictly read-only Dynamixel Protocol 2.0 bus (plus startup torque disable)."""

    def __init__(
        self,
        config: GelloArmConfig,
        dxl_module: Any,
        port_handler: Any,
        packet_handler: Any,
        *,
        owns_port: bool,
        port_lock: threading.Lock | None = None,
        serial_timeout_s: float = DEFAULT_SERIAL_TIMEOUT_S,
    ) -> None:
        timeout = _validate_real_float(serial_timeout_s, "serial_timeout_s")
        if timeout < 0.0:
            raise ValueError("serial_timeout_s must be finite and >= 0.0")
        self._config = config
        self._dxl = dxl_module
        self._port_handler = port_handler
        self._packet_handler = packet_handler
        self._owns_port = owns_port
        self._port_lock = port_lock if port_lock is not None else threading.Lock()
        self._closed = False
        self._motor_ids: tuple[int, ...] = config.all_motor_ids
        self._comm_error_count: int = 0
        self._last_comm_error: str | None = None

        # Strictly read-only sync-read batch (joint_ids + optional gripper servo).
        sync_read = dxl_module.GroupSyncRead(
            port_handler,
            packet_handler,
            ADDR_PRESENT_POSITION,
            LEN_PRESENT_POSITION,
        )
        for dxl_id in self._motor_ids:
            if not sync_read.addParam(dxl_id):
                sync_read.clearParam()
                raise RuntimeError(
                    f"Failed to register Dynamixel servo ID {dxl_id} on {config.port} "
                    "for read-only GroupSyncRead"
                )
        self._sync_read = sync_read

    @classmethod
    def open(
        cls,
        config: GelloArmConfig,
        *,
        serial_timeout_s: float = DEFAULT_SERIAL_TIMEOUT_S,
    ) -> DynamixelSdkBus:
        try:
            import dynamixel_sdk as dxl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "dynamixel_sdk is required for GELLO hardware access. "
                "Install with: pip install dynamixel-sdk"
            ) from exc

        port_handler = _open_dynamixel_port(
            dxl,
            config.port,
            config.baudrate,
            serial_timeout_s=serial_timeout_s,
        )
        packet_handler = dxl.PacketHandler(DYNAMIXEL_PROTOCOL_VERSION)
        try:
            return cls(
                config,
                dxl,
                port_handler,
                packet_handler,
                owns_port=True,
                serial_timeout_s=serial_timeout_s,
            )
        except Exception:
            port_handler.closePort()
            raise

    def disable_torque(self, motor_ids: Sequence[int]) -> None:
        """Disable servo torque (write 0 to ADDR_TORQUE_ENABLE=64 only)."""
        if self._closed:
            return
        with self._port_lock:
            for dxl_id in motor_ids:
                res = self._packet_handler.write1ByteTxRx(
                    self._port_handler,
                    int(dxl_id),
                    ADDR_TORQUE_ENABLE,
                    _TORQUE_DISABLE_VALUE,
                )
                if isinstance(res, tuple) and len(res) >= 2:
                    comm_result, dxl_error = res[0], res[1]
                    if comm_result != self._dxl.COMM_SUCCESS or dxl_error != 0:
                        logger.warning(
                            "GELLO disable_torque warning for %s servo %d on %s "
                            "(comm=%s, err=%s)",
                            self._config.side,
                            dxl_id,
                            self._config.port,
                            comm_result,
                            dxl_error,
                        )

    @property
    def comm_error_count(self) -> int:
        return self._comm_error_count

    @property
    def last_comm_error(self) -> str | None:
        return self._last_comm_error

    def read_raw_radians(self) -> tuple[float, ...] | None:
        if self._closed:
            return None
        with self._port_lock:
            if self._closed:
                return None
            comm_result = self._sync_read.txRxPacket()
            if comm_result != self._dxl.COMM_SUCCESS:
                self._comm_error_count += 1
                self._last_comm_error = f"comm_result={comm_result}"
                logger.warning(
                    "GELLO read-only sync read failed for %s on %s (comm_result=%s)",
                    self._config.side,
                    self._config.port,
                    comm_result,
                )
                return None

            angles: list[float] = []
            for dxl_id in self._motor_ids:
                if not self._sync_read.isAvailable(
                    dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
                ):
                    self._comm_error_count += 1
                    self._last_comm_error = f"servo {dxl_id} data unavailable"
                    return None
                raw_ticks = self._sync_read.getData(
                    dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
                )
                angles.append(_ticks_to_radians(raw_ticks))
            return tuple(angles)

    def close(self) -> None:
        if self._closed:
            return
        with self._port_lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._sync_read.clearParam()
            finally:
                if self._owns_port:
                    self._port_handler.closePort()


class _ReaderBusAdapter:
    """Wrap a simple RawAngleReader callable into the DynamixelBus protocol."""

    def __init__(self, reader: RawAngleReader) -> None:
        self._reader = reader

    def read_raw_radians(self) -> tuple[float, ...] | None:
        raw = self._reader()
        if raw is None:
            return None
        return tuple(raw)

    def disable_torque(self, motor_ids: Sequence[int]) -> None:
        disable_fn = getattr(self._reader, "disable_torque", None)
        if callable(disable_fn):
            disable_fn(motor_ids)

    def close(self) -> None:
        close_fn = getattr(self._reader, "close", None)
        if callable(close_fn):
            close_fn()


class _ArmSignalProcessor:
    """Stateful per-arm unwrapping, glitch rejection, 2pi alignment, and gripper mapping."""

    def __init__(self, cfg: GelloArmConfig) -> None:
        self._cfg = cfg
        self._dof = len(cfg.joint_ids)
        self._expected_len = self._dof + (1 if cfg.gripper is not None else 0)
        self._effective_offsets: list[float] = list(cfg.joint_offsets_rad)
        self._prev_unwrapped_raw: tuple[float, ...] | None = None
        self._glitch_count: int = 0
        self._dropped_count: int = 0

    @property
    def glitch_count(self) -> int:
        return self._glitch_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def process(
        self, raw: Sequence[float] | None, *, gripped: bool
    ) -> ArmJointSample | None:
        if raw is None:
            return None
        if len(raw) != self._expected_len:
            self._dropped_count += 1
            logger.warning(
                "Dropping GELLO reading for %s: expected %d values, got %d",
                self._cfg.side,
                self._expected_len,
                len(raw),
            )
            return None

        validated: list[float] = []
        for idx, val in enumerate(raw):
            if isinstance(val, bool) or not isinstance(val, int | float):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-numeric value at index %d",
                    self._cfg.side,
                    idx,
                )
                return None
            val_f = float(val)
            if not math.isfinite(val_f):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-finite value at index %d",
                    self._cfg.side,
                    idx,
                )
                return None
            validated.append(val_f)

        raw_joints = tuple(validated[: self._dof])
        eff_signs = self._cfg.effective_joint_signs
        if self._prev_unwrapped_raw is None:
            unwrapped = raw_joints
            if self._cfg.start_joints:
                for idx in range(self._dof):
                    sign = eff_signs[idx]
                    mapped_i = sign * (unwrapped[idx] - self._effective_offsets[idx])
                    rev = round(
                        (-self._cfg.start_joints[idx] + mapped_i) / (2.0 * math.pi)
                    )
                    self._effective_offsets[idx] += (2.0 * math.pi) * rev * sign
        else:
            unwrapped = tuple(
                prev + _wrap_delta(curr - prev)
                for prev, curr in zip(self._prev_unwrapped_raw, raw_joints, strict=True)
            )
            if self._cfg.max_joint_jump_rad is not None:
                max_jump = max(
                    abs(curr - prev)
                    for prev, curr in zip(
                        self._prev_unwrapped_raw, unwrapped, strict=True
                    )
                )
                if max_jump > self._cfg.max_joint_jump_rad:
                    self._glitch_count += 1
                    logger.warning(
                        "Rejecting GELLO glitch jump for %s: max_jump=%.3f rad > %.3f rad",
                        self._cfg.side,
                        max_jump,
                        self._cfg.max_joint_jump_rad,
                    )
                    return None

        mapped: list[float] = []
        for idx, (val_f, sign, offset) in enumerate(
            zip(unwrapped, eff_signs, self._effective_offsets, strict=True)
        ):
            q = sign * (val_f - offset)
            if not math.isfinite(q):
                self._dropped_count += 1
                logger.warning(
                    "Dropping GELLO reading for %s: non-finite mapped angle at joint %d",
                    self._cfg.side,
                    idx,
                )
                return None
            mapped.append(q)

        gripper_norm: float | None = None
        if self._cfg.gripper is not None:
            gripper_norm = self._cfg.gripper.normalize_rad(validated[self._dof])

        self._prev_unwrapped_raw = unwrapped
        return ArmJointSample(
            side=self._cfg.side,
            positions=tuple(mapped),
            gripped=gripped,
            stamp_s=0.0,
            joint_names=self._cfg.joint_names,
            gripper=gripper_norm,
        )


class GelloArmInput:
    """Strictly read-only GELLO joint-space leader arm input adapter."""

    def __init__(
        self,
        arms: Sequence[GelloArmConfig],
        *,
        reader_factory: ReaderFactory | None = None,
        bus_factory: BusFactory | None = None,
        default_gripped: bool | None = None,
        poll_interval_s: float | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if reader_factory is not None and bus_factory is not None:
            raise ValueError("Specify at most one of reader_factory or bus_factory")
        arm_list = tuple(arms)
        if not arm_list:
            raise ValueError("GelloArmInput requires at least one GelloArmConfig")
        interval_override: float | None = None
        if poll_interval_s is not None:
            interval_override = _validate_real_float(poll_interval_s, "poll_interval_s")
            if interval_override < 0.0:
                raise ValueError("poll_interval_s must be >= 0.0")

        seen_sides: set[ArmSide] = set()
        port_baudrates: dict[str, int] = {}
        for cfg in arm_list:
            if cfg.side in seen_sides:
                raise ValueError(f"Duplicate GelloArmConfig for side {cfg.side!r}")
            seen_sides.add(cfg.side)
            prev_baud = port_baudrates.get(cfg.port)
            if prev_baud is not None and prev_baud != cfg.baudrate:
                raise ValueError(
                    f"Conflicting baudrates ({prev_baud} vs {cfg.baudrate}) "
                    f"configured for shared serial port {cfg.port!r}"
                )
            port_baudrates[cfg.port] = cfg.baudrate

        self._arms: tuple[GelloArmConfig, ...] = arm_list
        self._arm_configs: Mapping[ArmSide, GelloArmConfig] = MappingProxyType(
            {cfg.side: cfg for cfg in arm_list}
        )
        self._reader_factory = reader_factory
        self._bus_factory = bus_factory
        self._poll_interval_override_s: float | None = interval_override
        self._poll_interval_s: float = (
            interval_override
            if interval_override is not None
            else min(cfg.poll_interval_s for cfg in arm_list)
        )
        self._clock_fn = clock_fn
        self._gripped: dict[ArmSide, bool] = {
            cfg.side: (
                bool(default_gripped)
                if default_gripped is not None
                else (
                    bool(cfg.default_gripped)
                    if cfg.default_gripped is not None
                    else True
                )
            )
            for cfg in arm_list
        }
        self._buses: dict[ArmSide, DynamixelBus] = {}
        self._pollers: dict[ArmSide, BackgroundPoller[ArmJointSample]] = {}
        self._processors: dict[ArmSide, _ArmSignalProcessor] = {}
        self._started = False

    @property
    def arm_configs(self) -> Mapping[ArmSide, GelloArmConfig]:
        """Read-only per-side GELLO arm configurations."""
        return self._arm_configs

    @property
    def side_joint_sensitivity(self) -> Mapping[ArmSide, tuple[float, ...]]:
        """Configured per-side joint sensitivity vectors (when present in YAML/config)."""
        return MappingProxyType(
            {
                cfg.side: cfg.joint_sensitivity
                for cfg in self._arms
                if cfg.joint_sensitivity is not None
            }
        )

    @property
    def side_max_relative_delta(self) -> Mapping[ArmSide, tuple[float, ...]]:
        """Configured per-side max relative delta vectors (when present in YAML/config)."""
        return MappingProxyType(
            {
                cfg.side: cfg.max_relative_delta
                for cfg in self._arms
                if cfg.max_relative_delta is not None
            }
        )

    @property
    def side_max_target_velocity(self) -> Mapping[ArmSide, tuple[float, ...]]:
        """Configured per-side max target velocity vectors in rad/s (when present in YAML/config)."""
        return MappingProxyType(
            {
                cfg.side: cfg.max_target_velocity
                for cfg in self._arms
                if cfg.max_target_velocity is not None
            }
        )

    @property
    def side_filter_min_cutoff(self) -> Mapping[ArmSide, float]:
        """Configured per-side One-Euro min_cutoff in Hz (when present in YAML/config)."""
        return MappingProxyType(
            {
                cfg.side: cfg.filter_min_cutoff
                for cfg in self._arms
                if cfg.filter_min_cutoff is not None
            }
        )

    @property
    def side_mapping_mode(self) -> Mapping[ArmSide, JointMappingMode]:
        """Configured per-side joint mapping mode (when present in YAML/config)."""
        return MappingProxyType(
            {
                cfg.side: cfg.mapping_mode
                for cfg in self._arms
                if cfg.mapping_mode is not None
            }
        )

    @classmethod
    def from_yaml(cls, path: Path | str, **kwargs: Any) -> GelloArmInput:
        """Construct a GelloArmInput directly from a calibrated GELLO YAML file."""
        return cls(load_gello_yaml(path), **kwargs)

    @property
    def name(self) -> str:
        return "gello"

    def set_gripped(self, side: ArmSide | None, gripped: bool) -> None:
        """Update per-arm or all-arm clutched/gripped state without hardware writes."""
        flag = bool(gripped)
        if side is None:
            for configured_side in self._gripped:
                self._gripped[configured_side] = flag
            return
        if side not in self._gripped:
            raise ValueError(f"Arm side {side!r} is not configured on GelloArmInput")
        self._gripped[side] = flag

    def start(self) -> None:
        if self._started:
            return

        buses: dict[ArmSide, DynamixelBus] = {}
        opened_ports: dict[str, tuple[Any, threading.Lock]] = {}
        try:
            if self._bus_factory is not None:
                for cfg in self._arms:
                    buses[cfg.side] = self._bus_factory(cfg)
            elif self._reader_factory is not None:
                for cfg in self._arms:
                    buses[cfg.side] = _ReaderBusAdapter(self._reader_factory(cfg))
            else:
                try:
                    import dynamixel_sdk as dxl  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise RuntimeError(
                        "dynamixel_sdk is required for GelloArmInput when no "
                        "reader_factory or bus_factory is provided. Install with: "
                        "pip install dynamixel-sdk"
                    ) from exc

                packet_handler = dxl.PacketHandler(DYNAMIXEL_PROTOCOL_VERSION)
                for cfg in self._arms:
                    owns_port = cfg.port not in opened_ports
                    if owns_port:
                        port_handler = _open_dynamixel_port(
                            dxl,
                            cfg.port,
                            cfg.baudrate,
                        )
                        port_lock = threading.Lock()
                        opened_ports[cfg.port] = (port_handler, port_lock)
                    else:
                        port_handler, port_lock = opened_ports[cfg.port]

                    buses[cfg.side] = DynamixelSdkBus(
                        cfg,
                        dxl,
                        port_handler,
                        packet_handler,
                        owns_port=owns_port,
                        port_lock=port_lock,
                    )

            for cfg in self._arms:
                if cfg.disable_torque_on_start:
                    buses[cfg.side].disable_torque(cfg.all_motor_ids)
        except Exception:
            for bus in buses.values():
                self._close_bus(bus)
            closed_ports = {
                getattr(b, "_port_handler", None)
                for b in buses.values()
                if getattr(b, "_owns_port", False)
            }
            for port_handler, _lock in opened_ports.values():
                if port_handler not in closed_ports:
                    port_handler.closePort()
            raise

        pollers: dict[ArmSide, BackgroundPoller[ArmJointSample]] = {}
        processors: dict[ArmSide, _ArmSignalProcessor] = {}
        for cfg in self._arms:
            bus = buses[cfg.side]
            processor = _ArmSignalProcessor(cfg)
            processors[cfg.side] = processor

            def _make_read_fn(
                arm_cfg: GelloArmConfig,
                arm_bus: DynamixelBus,
                arm_proc: _ArmSignalProcessor,
            ) -> Callable[[], ArmJointSample | None]:
                def _read_once() -> ArmJointSample | None:
                    raw = arm_bus.read_raw_radians()
                    return arm_proc.process(raw, gripped=self._gripped[arm_cfg.side])

                return _read_once

            poller_interval = (
                self._poll_interval_override_s
                if self._poll_interval_override_s is not None
                else cfg.poll_interval_s
            )
            poller: BackgroundPoller[ArmJointSample] = BackgroundPoller(
                _make_read_fn(cfg, bus, processor),
                name=f"gello-{cfg.side}-poller",
                interval_s=poller_interval,
                clock_fn=self._clock_fn,
            )
            poller.start()
            pollers[cfg.side] = poller

        self._buses = buses
        self._pollers = pollers
        self._processors = processors
        self._started = True

    def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
        if not self._started:
            raise RuntimeError("GelloArmInput is not started; call start() first")
        if not math.isfinite(now_s):
            return {}

        now_f = float(now_s)
        poller_now_s = float(self._clock_fn())
        samples: dict[ArmSide, ArmJointSample] = {}
        for cfg in self._arms:
            sample, sample_clock_s, last_error = self._pollers[cfg.side].snapshot()
            if sample is None or sample_clock_s is None or last_error is not None:
                continue
            age = poller_now_s - sample_clock_s
            if age < 0.0 or age > cfg.stale_timeout_s:
                continue
            samples[cfg.side] = ArmJointSample(
                side=sample.side,
                positions=sample.positions,
                gripped=self._gripped[cfg.side],
                stamp_s=now_f - age,
                joint_names=sample.joint_names,
                gripper=sample.gripper,
            )
        return samples

    def diagnostics(self) -> dict[ArmSide, InputHealth]:
        """Return per-arm read-only health snapshots without blocking I/O."""
        out: dict[ArmSide, InputHealth] = {}
        for cfg in self._arms:
            poller = self._pollers.get(cfg.side)
            proc = self._processors.get(cfg.side)
            bus = self._buses.get(cfg.side)
            glitch_count = proc.glitch_count if proc is not None else 0
            dropped_count = proc.dropped_count if proc is not None else 0
            comm_errors = int(getattr(bus, "comm_error_count", 0))
            last_comm_error = getattr(bus, "last_comm_error", None)
            if poller is None:
                out[cfg.side] = InputHealth(
                    device=self.name,
                    side=cfg.side,
                    alive=False,
                    hz=0.0,
                    sample_age_s=None,
                    stale=True,
                    read_count=0,
                    error_count=comm_errors,
                    glitch_count=glitch_count,
                    dropped_count=dropped_count,
                    last_error=(
                        str(last_comm_error) if last_comm_error is not None else None
                    ),
                )
            else:
                out[cfg.side] = poller.health(
                    self.name,
                    cfg.side,
                    cfg.stale_timeout_s,
                    glitch_count=glitch_count,
                    dropped_count=dropped_count,
                    extra_error_count=comm_errors,
                    extra_last_error=(
                        str(last_comm_error) if last_comm_error is not None else None
                    ),
                )
        return out

    @staticmethod
    def _close_bus(bus: Any) -> None:
        close_fn = getattr(bus, "close", None)
        if callable(close_fn):
            close_fn()

    def close(self) -> None:
        for poller in self._pollers.values():
            poller.stop()
        self._pollers.clear()
        self._processors.clear()
        for bus in self._buses.values():
            self._close_bus(bus)
        self._buses.clear()
        self._started = False


class SyntheticJointArmInput:
    """Deterministic read-only sinusoidal joint-space arm input for sim and tests."""

    def __init__(
        self,
        sides_and_base: Mapping[ArmSide, Sequence[float]],
        *,
        joint_names: Mapping[ArmSide, Sequence[str]] | None = None,
        amplitude_rad: float = 0.12,
        period_s: float = 4.0,
        active_indices: Sequence[int] = (0, 3),
        gripped: bool = True,
    ) -> None:
        if not sides_and_base:
            raise ValueError("sides_and_base must be non-empty")

        amp = _validate_real_float(amplitude_rad, "amplitude_rad")
        if amp < 0.0:
            raise ValueError("amplitude_rad must be finite and >= 0.0")
        period = _validate_real_float(period_s, "period_s")
        if period <= 0.0:
            raise ValueError("period_s must be finite and > 0.0")

        validated_bases: dict[ArmSide, tuple[float, ...]] = {}
        for side, base_q in sides_and_base.items():
            _validate_side(side)
            base_vals = tuple(
                _validate_real_float(v, f"sides_and_base[{side!r}][{idx}]")
                for idx, v in enumerate(base_q)
            )
            if not base_vals:
                raise ValueError(
                    f"Base joint vector for side {side!r} must be non-empty"
                )
            validated_bases[side] = base_vals

        validated_names: dict[ArmSide, tuple[str, ...]] = {
            side: () for side in validated_bases
        }
        if joint_names is not None:
            for side, names in joint_names.items():
                if side not in validated_bases:
                    raise ValueError(f"joint_names contains unconfigured side {side!r}")
                names_tuple = tuple(names)
                if len(names_tuple) != len(validated_bases[side]):
                    raise ValueError(
                        f"joint_names[{side!r}] length {len(names_tuple)} must match "
                        f"base DOF {len(validated_bases[side])}"
                    )
                for idx, name in enumerate(names_tuple):
                    if not isinstance(name, str) or not name:
                        raise ValueError(
                            f"joint_names[{side!r}][{idx}] must be a non-empty string"
                        )
                validated_names[side] = names_tuple

        min_dof = min(len(q) for q in validated_bases.values())
        validated_active: set[int] = set()
        for idx, joint_idx in enumerate(active_indices):
            if isinstance(joint_idx, bool) or not isinstance(joint_idx, int):
                raise ValueError(
                    f"active_indices[{idx}] must be an int, got {joint_idx!r}"
                )
            if joint_idx < 0 or joint_idx >= min_dof:
                raise ValueError(
                    f"active_indices[{idx}]={joint_idx} out of range for DOF {min_dof}"
                )
            validated_active.add(joint_idx)

        self._bases = validated_bases
        self._joint_names = validated_names
        self._amplitude_rad = amp
        self._period_s = period
        self._active_indices: frozenset[int] = frozenset(validated_active)
        self._gripped = bool(gripped)
        self._t0: float | None = None

    @property
    def name(self) -> str:
        return "synthetic_joint_arm"

    def start(self) -> None:
        self._t0 = None

    def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
        if not math.isfinite(now_s):
            return {}
        now_f = float(now_s)
        if self._t0 is None:
            self._t0 = now_f

        elapsed = max(0.0, now_f - self._t0)
        delta = self._amplitude_rad * math.sin(2.0 * math.pi * elapsed / self._period_s)

        out: dict[ArmSide, ArmJointSample] = {}
        for side, base_q in self._bases.items():
            positions = tuple(
                val + delta if idx in self._active_indices else val
                for idx, val in enumerate(base_q)
            )
            out[side] = ArmJointSample(
                side=side,
                positions=positions,
                gripped=self._gripped,
                stamp_s=now_f,
                joint_names=self._joint_names[side],
            )
        return out

    def close(self) -> None:
        self._t0 = None


__all__ = [
    "ADDR_PRESENT_POSITION",
    "ADDR_TORQUE_ENABLE",
    "DEFAULT_BAUDRATE",
    "DEFAULT_MAX_JOINT_JUMP_RAD",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_SERIAL_TIMEOUT_S",
    "DEFAULT_STALE_TIMEOUT_S",
    "DYNAMIXEL_PROTOCOL_VERSION",
    "DYNAMIXEL_TICKS_PER_REV",
    "FRANKA7_START_JOINTS_DUO_LEFT",
    "FRANKA7_START_JOINTS_DUO_RIGHT",
    "FRANKA7_START_JOINTS_SINGLE",
    "LEN_PRESENT_POSITION",
    "UR6_START_JOINTS_DEFAULT",
    "BusFactory",
    "DynamixelBus",
    "DynamixelSdkBus",
    "GelloArmConfig",
    "GelloArmInput",
    "GelloGripperConfig",
    "RawAngleReader",
    "ReaderFactory",
    "SyntheticJointArmInput",
    "calibrate_gello_gripper",
    "calibrate_gello_offsets",
    "calibrate_gello_offsets_pi2",
    "franka7_gello_config",
    "load_gello_yaml",
    "save_gello_yaml",
    "ur6_gello_config",
]
