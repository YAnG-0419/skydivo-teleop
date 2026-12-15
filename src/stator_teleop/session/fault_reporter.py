"""Off-tick FaultService WARN+TTL reporter for degraded teleop input devices.

Reports recoverable operator-side peripheral faults (Pico disconnect/tracking loss/
uncalibrated heading, Manus glove disconnect) via FaultService with
FAULT_ORIGIN_SERVICE, FAULT_SEVERITY_WARN (never ERROR/CRITICAL), and bounded TTL
renewal so a crashed teleop process auto-expires cleanly without ever tripping
SESSION_PHASE_FAULTED (proven in stator/formal/FaultService.tla).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Literal

from stator_teleop.core import ArmSide, InputHealth

logger = logging.getLogger(__name__)

DEFAULT_FAULT_SOURCE: str = "teleop"
DEFAULT_FAULT_TTL_S: float = 5.0
DEFAULT_FAULT_RENEW_INTERVAL_S: float = 2.0

ServiceFaultSeverity = Literal["info", "warn"]
FaultKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ServiceFaultSpec:
    """Declarative non-blocking service fault descriptor (strictly INFO or WARN)."""

    code: str
    instance: str
    severity: ServiceFaultSeverity
    title: str
    message: str = ""

    def __post_init__(self) -> None:
        if self.severity not in ("info", "warn"):
            raise ValueError(
                f"ServiceFaultSpec.severity must be 'info' or 'warn', got {self.severity!r}"
            )

    @property
    def key(self) -> FaultKey:
        return (self.code, self.instance)


def derive_input_faults(
    arm_diag: Mapping[ArmSide, InputHealth],
    hand_diag: Mapping[ArmSide, InputHealth],
) -> dict[FaultKey, ServiceFaultSpec]:
    """Map read-only arm and hand InputHealth snapshots into active service faults."""
    desired: dict[FaultKey, ServiceFaultSpec] = {}

    pico_entries = [
        (side, health) for side, health in arm_diag.items() if health.device == "pico"
    ]
    if pico_entries:
        reconnecting = any(
            health.status == "RECONNECTING" for _, health in pico_entries
        )
        disconnected = any(
            health.status == "DISCONNECTED" for _, health in pico_entries
        )
        if reconnecting or disconnected:
            spec = ServiceFaultSpec(
                code="PICO_DISCONNECTED",
                instance="",
                severity="warn",
                title="PICO disconnected",
                message=(
                    "PICO VR SDK reconnecting after stream stall"
                    if reconnecting
                    else "PICO VR stream disconnected (no fresh poses)"
                ),
            )
            desired[spec.key] = spec
        else:
            if any(health.status == "UNCALIBRATED" for _, health in pico_entries):
                spec = ServiceFaultSpec(
                    code="HEADING_UNCALIBRATED",
                    instance="",
                    severity="warn",
                    title="PICO heading uncalibrated",
                    message="PICO heading calibration required (press right A)",
                )
                desired[spec.key] = spec
            for side, health in pico_entries:
                if health.status == "TRACKING_LOST":
                    spec = ServiceFaultSpec(
                        code="PICO_TRACKING_LOST",
                        instance=side,
                        severity="warn",
                        title=f"PICO {side} controller tracking lost",
                        message=f"PICO {side} controller pose missing or invalid",
                    )
                    desired[spec.key] = spec

    for side, health in hand_diag.items():
        if health.device == "manus" and (health.stale or not health.alive):
            spec = ServiceFaultSpec(
                code="MANUS_DISCONNECTED",
                instance=side,
                severity="warn",
                title=f"Manus {side} glove disconnected",
                message=f"Manus {side} glove stream stale or disconnected",
            )
            desired[spec.key] = spec

    return desired


class InputFaultReporter:
    """Non-blocking background dispatcher for teleop input WARN+TTL service faults."""

    def __init__(
        self,
        *,
        trigger_fn: Callable[..., None],
        clear_fn: Callable[..., None],
        is_connected: Callable[[], bool],
        is_closed: Callable[[], bool],
        source: str = DEFAULT_FAULT_SOURCE,
        ttl_s: float = DEFAULT_FAULT_TTL_S,
        renew_interval_s: float = DEFAULT_FAULT_RENEW_INTERVAL_S,
        clock_fn: Callable[[], float] = time.monotonic,
        max_queue: int = 128,
    ) -> None:
        if not source.strip():
            raise ValueError("source must be non-empty")
        if not math.isfinite(ttl_s) or ttl_s <= 0.0:
            raise ValueError("ttl_s must be finite and > 0.0")
        if not math.isfinite(renew_interval_s) or renew_interval_s <= 0.0:
            raise ValueError("renew_interval_s must be finite and > 0.0")
        self._trigger_fn = trigger_fn
        self._clear_fn = clear_fn
        self._is_connected = is_connected
        self._is_closed = is_closed
        self._source = source.strip()
        self._ttl_s = float(ttl_s)
        self._renew_interval_s = float(renew_interval_s)
        self._clock_fn = clock_fn
        self._max_queue = max(1, int(max_queue))

        self._cond = threading.Condition()
        self._queue: deque[
            tuple[Literal["trigger"], ServiceFaultSpec]
            | tuple[Literal["clear"], FaultKey]
            | None
        ] = deque()
        self._active: dict[FaultKey, tuple[ServiceFaultSpec, float]] = {}
        self._in_flight: int = 0
        self._thread: threading.Thread | None = None
        self._stopped: bool = False

    @property
    def active_keys(self) -> frozenset[FaultKey]:
        with self._cond:
            return frozenset(self._active.keys())

    def reset(self) -> None:
        with self._cond:
            self._stopped = False
            self._active.clear()

    def _ensure_worker_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._loop,
                name="teleop-fault-reporter",
                daemon=True,
            )
            self._thread.start()

    def _enqueue_locked(
        self,
        item: tuple[Literal["trigger"], ServiceFaultSpec]
        | tuple[Literal["clear"], FaultKey],
    ) -> None:
        if self._stopped:
            return
        if len(self._queue) >= self._max_queue:
            self._queue.popleft()
            self._in_flight = max(0, self._in_flight - 1)
        self._ensure_worker_locked()
        self._queue.append(item)
        self._in_flight += 1
        self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                item = self._queue.popleft()
            if item is None:
                return
            try:
                action, payload = item
                if action == "trigger":
                    assert isinstance(payload, ServiceFaultSpec)
                    if not self._is_connected() or self._is_closed():
                        continue
                    self._trigger_fn(
                        source=self._source,
                        code=payload.code,
                        severity=payload.severity,
                        title=payload.title,
                        message=payload.message,
                        instance=payload.instance,
                        ttl_s=self._ttl_s,
                    )
                else:
                    code, instance = payload
                    if not self._is_connected():
                        continue
                    self._clear_fn(
                        source=self._source,
                        code=code,
                        instance=instance,
                    )
            except Exception as exc:
                logger.debug(
                    "Teleop input FaultService RPC failed (non-fatal): %s", exc
                )
            finally:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if self._in_flight == 0:
                        self._cond.notify_all()

    def observe(
        self,
        arm_diag: Mapping[ArmSide, InputHealth],
        hand_diag: Mapping[ArmSide, InputHealth],
        *,
        now_s: float | None = None,
    ) -> None:
        """Compare input diagnostics against reported faults and enqueue trigger/renew/clear off-tick."""
        if self._is_closed() or not self._is_connected():
            return
        desired = derive_input_faults(arm_diag, hand_diag)
        now_f = float(self._clock_fn()) if now_s is None else float(now_s)
        if not math.isfinite(now_f):
            return

        with self._cond:
            if self._stopped:
                return
            for key, spec in desired.items():
                existing = self._active.get(key)
                if existing is None:
                    self._active[key] = (spec, now_f)
                    self._enqueue_locked(("trigger", spec))
                else:
                    prev_spec, last_sent_s = existing
                    if (
                        spec != prev_spec
                        or now_f < last_sent_s
                        or (now_f - last_sent_s) >= self._renew_interval_s
                    ):
                        self._active[key] = (spec, now_f)
                        self._enqueue_locked(("trigger", spec))

            stale_keys = [key for key in self._active if key not in desired]
            for key in stale_keys:
                self._active.pop(key, None)
                self._enqueue_locked(("clear", key))

    def on_transport_drop(self) -> None:
        """Clear local fault cache on disconnect so degraded inputs re-trigger on reconnect."""
        with self._cond:
            self._active.clear()
            dropped = 0
            kept: deque[
                tuple[Literal["trigger"], ServiceFaultSpec]
                | tuple[Literal["clear"], FaultKey]
                | None
            ] = deque()
            for item in self._queue:
                if item is None:
                    kept.append(None)
                else:
                    dropped += 1
            self._queue = kept
            if dropped:
                self._in_flight = max(0, self._in_flight - dropped)
                self._cond.notify_all()

    def flush(self, timeout_s: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def close(self, *, is_connected: bool = False, timeout_s: float = 0.5) -> None:
        """Best-effort clear active teleop faults and stop the background worker."""
        with self._cond:
            active_to_clear = list(self._active.keys())
            self._active.clear()
            if is_connected:
                for key in active_to_clear:
                    self._enqueue_locked(("clear", key))
            self._stopped = True
            worker = self._thread
            if worker is None:
                return
            self._queue.append(None)
            self._cond.notify_all()
        if worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=float(timeout_s))
        with self._cond:
            if self._thread is worker and not worker.is_alive():
                self._thread = None


__all__ = [
    "DEFAULT_FAULT_RENEW_INTERVAL_S",
    "DEFAULT_FAULT_SOURCE",
    "DEFAULT_FAULT_TTL_S",
    "FaultKey",
    "InputFaultReporter",
    "ServiceFaultSeverity",
    "ServiceFaultSpec",
    "derive_input_faults",
]
