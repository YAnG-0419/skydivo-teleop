from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from .types import ArmControlSpace, ArmSide, ArmState, ConnectionState, SessionPhase


def timestamp_ns_to_rfc3339(ts_ns: int) -> str:
    """Format an epoch nanosecond timestamp as an RFC 3339 UTC timestamp string."""
    secs, rem_ns = divmod(int(ts_ns), 1_000_000_000)
    dt = datetime.fromtimestamp(secs, tz=UTC).replace(microsecond=rem_ns // 1_000)
    return dt.isoformat().replace("+00:00", "Z")


EventLevel = Literal["INFO", "WARN", "ERROR"]
InputHealthStatus = Literal[
    "READY",
    "DISCONNECTED",
    "RECONNECTING",
    "TRACKING_LOST",
    "UNCALIBRATED",
]


@dataclass(frozen=True, slots=True)
class LoopTelemetry:
    """Control-loop timing and throughput metrics for a teleop session."""

    rate_hz: float
    actual_hz: float
    ticks: int
    commands_sent: int
    step_ms_avg: float
    step_ms_max: float
    overrun_count: int


@dataclass(frozen=True, slots=True)
class InputHealth:
    """Read-only health snapshot for a background input poller or adapter channel."""

    device: str
    side: ArmSide | None
    alive: bool
    hz: float
    sample_age_s: float | None
    stale: bool
    read_count: int
    error_count: int
    glitch_count: int = 0
    dropped_count: int = 0
    last_error: str | None = None
    status: InputHealthStatus | None = None


@dataclass(frozen=True, slots=True)
class ArmTelemetry:
    """White-box telemetry snapshot for a single teleop arm mapper and its input."""

    side: ArmSide
    state: ArmState
    control_space: ArmControlSpace
    mapping_mode: str
    align_error_rad: float | None
    max_delta_rad: float | None
    clamped_limits: bool
    slew_clamped: bool
    delta_clamped: bool
    target_joints: tuple[float, ...]
    input_health: InputHealth | None
    free_drive: bool = False


@dataclass(frozen=True, slots=True)
class HandTelemetry:
    """White-box telemetry snapshot for a single dexterous hand retargeting pipeline."""

    side: ArmSide
    clutched: bool
    active: bool
    retargeter: str
    dof: int
    min_rad: float | None
    max_rad: float | None
    retarget_drops: int
    input_health: InputHealth | None


@dataclass(frozen=True, slots=True)
class ServoTelemetry:
    """Client-side servo RPC throughput, latency, and error counters."""

    frames_sent: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    avg_rtt_ms: float = 0.0
    p99_rtt_ms: float = 0.0
    max_rtt_ms: float = 0.0
    last_rtt_ms: float = 0.0
    max_gap_ms: float = 0.0
    last_error_code: str = ""
    observe_errors: int = 0
    send_errors: int = 0


@dataclass(frozen=True, slots=True)
class EventEntry:
    """Timestamped operator trigger, state transition, or warning log entry."""

    timestamp_s: float
    level: EventLevel
    source: str
    message: str
    code: str | None = None
    timestamp_ns: int | None = None
    seq: int | None = None
    params: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """Immutable thread-safe observability snapshot of a running TeleopSession."""

    profile: str
    target: str
    phase: SessionPhase
    trace_id: str
    lease_epoch: int
    recording_active: bool
    recording_run_id: str | None
    recording_elapsed_s: float | None
    episodes_started: int
    episodes_completed: int
    episodes_discarded: int
    hands_clutched: bool
    hands_independent: bool
    loop: LoopTelemetry
    arms: dict[ArmSide, ArmTelemetry]
    hands: dict[ArmSide, HandTelemetry]
    servo: ServoTelemetry | None
    events: tuple[EventEntry, ...]
    connection_state: ConnectionState = "connected"
    connection_error: str | None = None
    next_retry_s: float | None = None
    free_drive_active: bool = False
    available_tools: tuple[str, ...] = ()
    pending_action: str | None = None
