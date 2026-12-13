"""Read-only Dynamixel Protocol 2.0 bus transport and port opening helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import threading
from typing import Any, Protocol

from .config import (
    _TORQUE_DISABLE_VALUE,
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    DEFAULT_SERIAL_TIMEOUT_S,
    DYNAMIXEL_PROTOCOL_VERSION,
    LEN_PRESENT_POSITION,
    GelloArmConfig,
    _validate_real_float,
)
from .signal import _ticks_to_radians

logger = logging.getLogger(__name__)


class DynamixelBus(Protocol):
    """Minimal read-only Dynamixel bus interface with startup torque-disable."""

    def read_raw_radians(self) -> tuple[float, ...] | None: ...

    def disable_torque(self, motor_ids: Sequence[int]) -> None: ...

    def close(self) -> None: ...


RawAngleReader = Callable[[], Sequence[float] | None]
ReaderFactory = Callable[[GelloArmConfig], RawAngleReader]
BusFactory = Callable[[GelloArmConfig], DynamixelBus]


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
