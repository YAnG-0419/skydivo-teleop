from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from typing import Any

from stator_teleop.core import ArmJointSample, ArmSide

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_UR6_JOINT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
_UR6_JOINT_NAMES: tuple[str, ...] = (
    "ur_joint1",
    "ur_joint2",
    "ur_joint3",
    "ur_joint4",
    "ur_joint5",
    "ur_joint6",
)
_UR6_DEFAULT_SIGNS: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

_FRANKA7_JOINT_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
_FRANKA7_DEFAULT_SIGNS: tuple[float, ...] = (1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0)

DYNAMIXEL_PROTOCOL_VERSION: float = 2.0
ADDR_PRESENT_POSITION: int = 132
LEN_PRESENT_POSITION: int = 4
DYNAMIXEL_TICKS_PER_REV: float = 4096.0

RawAngleReader = Callable[[], Sequence[float] | None]
ReaderFactory = Callable[["GelloArmConfig"], RawAngleReader]


def _validate_side(side: ArmSide) -> ArmSide:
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


def _validate_signs(signs: Sequence[float]) -> tuple[float, ...]:
    validated: list[float] = []
    for idx, sign in enumerate(signs):
        val = _validate_real_float(sign, f"joint_signs[{idx}]")
        if val not in (-1.0, 1.0):
            raise ValueError(f"joint_signs[{idx}] must be -1.0 or +1.0, got {sign!r}")
        validated.append(val)
    return tuple(validated)


def _ticks_to_radians(raw_ticks: int) -> float:
    ticks = int(raw_ticks)
    if ticks >= 0x80000000:
        ticks -= 0x100000000
    return (ticks / DYNAMIXEL_TICKS_PER_REV) * (2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class GelloArmConfig:
    """Read-only GELLO Dynamixel leader arm configuration."""

    side: ArmSide
    joint_ids: tuple[int, ...]
    joint_names: tuple[str, ...]
    joint_signs: tuple[float, ...]
    joint_offsets_rad: tuple[float, ...]
    port: str = "/dev/ttyUSB0"
    baudrate: int = 57600
    stale_timeout_s: float = 0.2

    def __post_init__(self) -> None:
        _validate_side(self.side)

        joint_ids = tuple(self.joint_ids)
        joint_names = tuple(self.joint_names)
        if not joint_ids:
            raise ValueError("joint_ids must be non-empty")

        dof = len(joint_ids)
        if (
            len(joint_names) != dof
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

        object.__setattr__(self, "joint_ids", tuple(validated_ids))
        object.__setattr__(self, "joint_names", tuple(validated_names))
        object.__setattr__(self, "joint_signs", validated_signs)
        object.__setattr__(self, "joint_offsets_rad", validated_offsets)
        object.__setattr__(self, "stale_timeout_s", stale_timeout)


def ur6_gello_config(
    side: ArmSide = "left",
    *,
    port: str = "/dev/ttyUSB0",
    joint_offsets_rad: Sequence[float] | None = None,
    joint_signs: Sequence[float] | None = None,
    baudrate: int = 57600,
    stale_timeout_s: float = 0.2,
) -> GelloArmConfig:
    """Create a 6-DOF UR GELLO leader arm configuration."""
    _validate_side(side)
    signs = _UR6_DEFAULT_SIGNS if joint_signs is None else tuple(joint_signs)
    offsets = (
        (0.0,) * len(_UR6_JOINT_IDS)
        if joint_offsets_rad is None
        else tuple(joint_offsets_rad)
    )
    return GelloArmConfig(
        side=side,
        joint_ids=_UR6_JOINT_IDS,
        joint_names=_UR6_JOINT_NAMES,
        joint_signs=signs,
        joint_offsets_rad=offsets,
        port=port,
        baudrate=baudrate,
        stale_timeout_s=stale_timeout_s,
    )


def franka7_gello_config(
    side: ArmSide = "left",
    *,
    port: str = "/dev/ttyUSB0",
    joint_offsets_rad: Sequence[float] | None = None,
    joint_signs: Sequence[float] | None = None,
    baudrate: int = 57600,
    stale_timeout_s: float = 0.2,
) -> GelloArmConfig:
    """Create a 7-DOF Franka FR3 GELLO leader arm configuration."""
    _validate_side(side)
    signs = _FRANKA7_DEFAULT_SIGNS if joint_signs is None else tuple(joint_signs)
    offsets = (
        (0.0,) * len(_FRANKA7_JOINT_IDS)
        if joint_offsets_rad is None
        else tuple(joint_offsets_rad)
    )
    return GelloArmConfig(
        side=side,
        joint_ids=_FRANKA7_JOINT_IDS,
        joint_names=tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
        joint_signs=signs,
        joint_offsets_rad=offsets,
        port=port,
        baudrate=baudrate,
        stale_timeout_s=stale_timeout_s,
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


class _DynamixelReadOnlyArmReader:
    """Strictly read-only Dynamixel Protocol 2.0 GroupSyncRead position reader."""

    def __init__(
        self,
        config: GelloArmConfig,
        dxl_module: Any,
        port_handler: Any,
        packet_handler: Any,
        *,
        owns_port: bool,
    ) -> None:
        self._config = config
        self._dxl = dxl_module
        self._port_handler = port_handler
        self._owns_port = owns_port
        self._closed = False

        # Strictly read-only: never enable torque or write goal positions/currents.
        sync_read = dxl_module.GroupSyncRead(
            port_handler,
            packet_handler,
            ADDR_PRESENT_POSITION,
            LEN_PRESENT_POSITION,
        )
        for dxl_id in config.joint_ids:
            if not sync_read.addParam(dxl_id):
                sync_read.clearParam()
                raise RuntimeError(
                    f"Failed to register Dynamixel servo ID {dxl_id} on {config.port} "
                    "for read-only GroupSyncRead"
                )
        self._sync_read = sync_read

    def __call__(self) -> tuple[float, ...] | None:
        if self._closed:
            return None
        comm_result = self._sync_read.txRxPacket()
        if comm_result != self._dxl.COMM_SUCCESS:
            logger.warning(
                "GELLO read-only sync read failed for %s on %s (comm_result=%s)",
                self._config.side,
                self._config.port,
                comm_result,
            )
            return None

        angles: list[float] = []
        for dxl_id in self._config.joint_ids:
            if not self._sync_read.isAvailable(
                dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
            ):
                return None
            raw_ticks = self._sync_read.getData(
                dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION
            )
            angles.append(_ticks_to_radians(raw_ticks))
        return tuple(angles)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sync_read.clearParam()
        finally:
            if self._owns_port:
                self._port_handler.closePort()


class GelloArmInput:
    """Strictly read-only GELLO joint-space leader arm input adapter."""

    def __init__(
        self,
        arms: Sequence[GelloArmConfig],
        *,
        reader_factory: ReaderFactory | None = None,
        default_gripped: bool = True,
    ) -> None:
        arm_list = tuple(arms)
        if not arm_list:
            raise ValueError("GelloArmInput requires at least one GelloArmConfig")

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
        self._reader_factory = reader_factory
        self._gripped: dict[ArmSide, bool] = {
            cfg.side: bool(default_gripped) for cfg in arm_list
        }
        self._readers: dict[ArmSide, RawAngleReader] = {}
        self._last_fresh: dict[ArmSide, tuple[tuple[float, ...], float]] = {}
        self._started = False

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

        readers: dict[ArmSide, RawAngleReader] = {}
        opened_ports: dict[str, Any] = {}
        try:
            if self._reader_factory is not None:
                for cfg in self._arms:
                    readers[cfg.side] = self._reader_factory(cfg)
            else:
                try:
                    import dynamixel_sdk as dxl  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise RuntimeError(
                        "dynamixel_sdk is required for GelloArmInput when no "
                        "reader_factory is provided. Install with: "
                        "pip install dynamixel-sdk"
                    ) from exc

                packet_handler = dxl.PacketHandler(DYNAMIXEL_PROTOCOL_VERSION)
                for cfg in self._arms:
                    owns_port = cfg.port not in opened_ports
                    if owns_port:
                        port_handler = dxl.PortHandler(cfg.port)
                        if not port_handler.openPort():
                            raise RuntimeError(
                                f"Failed to open GELLO serial port {cfg.port!r}"
                            )
                        if not port_handler.setBaudRate(cfg.baudrate):
                            port_handler.closePort()
                            raise RuntimeError(
                                f"Failed to set baudrate {cfg.baudrate} on "
                                f"GELLO serial port {cfg.port!r}"
                            )
                        opened_ports[cfg.port] = port_handler
                    else:
                        port_handler = opened_ports[cfg.port]

                    readers[cfg.side] = _DynamixelReadOnlyArmReader(
                        cfg,
                        dxl,
                        port_handler,
                        packet_handler,
                        owns_port=owns_port,
                    )
        except Exception:
            for reader in readers.values():
                self._close_reader(reader)
            closed_ports = {
                getattr(r, "_port_handler", None)
                for r in readers.values()
                if getattr(r, "_owns_port", False)
            }
            for port_handler in opened_ports.values():
                if port_handler not in closed_ports:
                    port_handler.closePort()
            raise

        self._readers = readers
        self._last_fresh.clear()
        self._started = True

    def _map_raw_angles(
        self, cfg: GelloArmConfig, raw: Sequence[float]
    ) -> tuple[float, ...] | None:
        if len(raw) != len(cfg.joint_ids):
            logger.warning(
                "Dropping GELLO reading for %s: expected %d joints, got %d",
                cfg.side,
                len(cfg.joint_ids),
                len(raw),
            )
            return None

        mapped: list[float] = []
        for idx, (val, sign, offset) in enumerate(
            zip(raw, cfg.joint_signs, cfg.joint_offsets_rad, strict=True)
        ):
            if isinstance(val, bool) or not isinstance(val, int | float):
                logger.warning(
                    "Dropping GELLO reading for %s: non-numeric value at joint %d",
                    cfg.side,
                    idx,
                )
                return None
            raw_f = float(val)
            if not math.isfinite(raw_f):
                logger.warning(
                    "Dropping GELLO reading for %s: non-finite value at joint %d",
                    cfg.side,
                    idx,
                )
                return None
            q = sign * (raw_f - offset)
            if not math.isfinite(q):
                return None
            mapped.append(q)
        return tuple(mapped)

    def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
        if not self._started:
            raise RuntimeError("GelloArmInput is not started; call start() first")
        if not math.isfinite(now_s):
            return {}

        now_f = float(now_s)
        samples: dict[ArmSide, ArmJointSample] = {}
        for cfg in self._arms:
            reader = self._readers[cfg.side]
            try:
                raw = reader()
            except Exception as exc:
                logger.warning("GELLO reader error for %s: %s", cfg.side, exc)
                self._last_fresh.pop(cfg.side, None)
                continue

            if raw is None:
                cached = self._last_fresh.get(cfg.side)
                if cached is None:
                    continue
                positions, last_stamp_s = cached
                age = now_f - last_stamp_s
                if age < 0.0 or age > cfg.stale_timeout_s:
                    self._last_fresh.pop(cfg.side, None)
                    continue
                samples[cfg.side] = ArmJointSample(
                    side=cfg.side,
                    positions=positions,
                    gripped=self._gripped[cfg.side],
                    stamp_s=last_stamp_s,
                    joint_names=cfg.joint_names,
                )
                continue

            mapped = self._map_raw_angles(cfg, raw)
            if mapped is None:
                self._last_fresh.pop(cfg.side, None)
                continue

            self._last_fresh[cfg.side] = (mapped, now_f)
            samples[cfg.side] = ArmJointSample(
                side=cfg.side,
                positions=mapped,
                gripped=self._gripped[cfg.side],
                stamp_s=now_f,
                joint_names=cfg.joint_names,
            )

        return samples

    @staticmethod
    def _close_reader(reader: Any) -> None:
        close_fn = getattr(reader, "close", None)
        if callable(close_fn):
            close_fn()

    def close(self) -> None:
        for reader in self._readers.values():
            self._close_reader(reader)
        self._readers.clear()
        self._last_fresh.clear()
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
    "DYNAMIXEL_PROTOCOL_VERSION",
    "DYNAMIXEL_TICKS_PER_REV",
    "LEN_PRESENT_POSITION",
    "GelloArmConfig",
    "GelloArmInput",
    "SyntheticJointArmInput",
    "calibrate_gello_offsets",
    "franka7_gello_config",
    "ur6_gello_config",
]
