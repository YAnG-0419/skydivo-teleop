"""Read-only GELLO and synthetic joint-space ArmInputAdapter implementations."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from pathlib import Path
import threading
import time
from types import MappingProxyType
from typing import Any

from stator_teleop.core import (
    ArmJointSample,
    ArmSide,
    InputHealth,
    JointMappingMode,
)
from stator_teleop.inputs.background import BackgroundPoller

from .bus import (
    BusFactory,
    DynamixelBus,
    DynamixelSdkBus,
    ReaderFactory,
    _open_dynamixel_port,
    _ReaderBusAdapter,
)
from .config import (
    DYNAMIXEL_PROTOCOL_VERSION,
    GelloArmConfig,
    _validate_real_float,
    _validate_side,
    load_gello_yaml,
)
from .signal import _ArmSignalProcessor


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
        return self._arm_configs

    @property
    def side_joint_sensitivity(self) -> Mapping[ArmSide, tuple[float, ...]]:
        return MappingProxyType(
            {
                cfg.side: cfg.joint_sensitivity
                for cfg in self._arms
                if cfg.joint_sensitivity is not None
            }
        )

    @property
    def side_max_relative_delta(self) -> Mapping[ArmSide, tuple[float, ...]]:
        return MappingProxyType(
            {
                cfg.side: cfg.max_relative_delta
                for cfg in self._arms
                if cfg.max_relative_delta is not None
            }
        )

    @property
    def side_max_target_velocity(self) -> Mapping[ArmSide, tuple[float, ...]]:
        return MappingProxyType(
            {
                cfg.side: cfg.max_target_velocity
                for cfg in self._arms
                if cfg.max_target_velocity is not None
            }
        )

    @property
    def side_filter_min_cutoff(self) -> Mapping[ArmSide, float]:
        return MappingProxyType(
            {
                cfg.side: cfg.filter_min_cutoff
                for cfg in self._arms
                if cfg.filter_min_cutoff is not None
            }
        )

    @property
    def side_mapping_mode(self) -> Mapping[ArmSide, JointMappingMode]:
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
