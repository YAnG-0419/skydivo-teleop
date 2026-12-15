"""Session telemetry, ring-buffer event log, timing stats, and immutable snapshot assembly."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
import threading
import time
from typing import Any
import uuid

from stator_teleop.core import (
    ArmSide,
    ArmTelemetry,
    ConnectionState,
    EmbodimentProfile,
    EventEntry,
    EventLevel,
    HandTelemetry,
    InputHealth,
    LoopTelemetry,
    ServoTelemetry,
    SessionConfig,
    SessionPhase,
    SessionSnapshot,
)
from stator_teleop.core.telemetry import timestamp_ns_to_rfc3339
from stator_teleop.mapping import IncrementalArmMapper, JointArmMapper


def trace_scope_cm(trace_id: str) -> AbstractContextManager[str]:
    try:
        from stator.core.tracing import trace_scope
    except ImportError:
        return nullcontext(trace_id)
    return trace_scope(trace_id)


@dataclass
class SessionStats:
    ticks: int = 0
    commands_sent: int = 0
    takeovers: int = 0
    episodes_started: int = 0
    episodes_completed: int = 0
    episodes_discarded: int = 0
    lease_epoch: int | None = None
    recording_runs: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str = ""
    actual_hz: float = 0.0
    step_ms_avg: float = 0.0
    step_ms_max: float = 0.0
    overrun_count: int = 0
    servo_frames_sent: int = 0
    servo_rejected: int = 0
    servo_avg_rtt_ms: float = 0.0
    servo_p99_rtt_ms: float = 0.0
    servo_max_gap_ms: float = 0.0


class SessionTelemetry:
    """Thread-safe observability accumulator for TeleopSession."""

    def __init__(self, stats: SessionStats) -> None:
        self.stats = stats
        self.lock = threading.Lock()
        self.events: deque[EventEntry] = deque(maxlen=50)
        self._event_seq: int = 0
        self.step_ms_sum: float = 0.0
        self.step_ms_count: int = 0
        self.step_ms_max: float = 0.0
        self.overrun_count: int = 0
        self.step_stamps: deque[float] = deque(maxlen=60)
        self.recording_started_monotonic_s: float | None = None
        self.hand_last_positions: dict[ArmSide, tuple[float, ...]] = {}

    def ensure_trace_id(self) -> str:
        if not self.stats.trace_id:
            self.stats.trace_id = f"teleop-{uuid.uuid4().hex[:12]}"
        return self.stats.trace_id

    @staticmethod
    def _default_event_code(source: str, level: EventLevel) -> str:
        clean = "".join(ch if ch.isalnum() else "_" for ch in source.strip()).strip("_")
        prefix = clean.upper() if clean else "SESSION"
        return f"{prefix}_{level}"

    def record_event(
        self,
        level: EventLevel,
        source: str,
        message: str,
        *,
        code: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        now_ns = time.time_ns()
        resolved_code = code or self._default_event_code(source, level)
        resolved_params = dict(params) if params is not None else {}
        with self.lock:
            self._event_seq += 1
            entry = EventEntry(
                timestamp_s=now_ns * 1e-9,
                level=level,
                source=source,
                message=message,
                code=resolved_code,
                timestamp_ns=now_ns,
                seq=self._event_seq,
                params=resolved_params,
            )
            self.events.append(entry)

    def record_event_entry(self, entry: EventEntry) -> None:
        now_ns = (
            entry.timestamp_ns
            if entry.timestamp_ns is not None
            else int(entry.timestamp_s * 1e9)
        )
        resolved_code = entry.code or self._default_event_code(
            entry.source, entry.level
        )
        resolved_params = dict(entry.params) if entry.params is not None else {}
        with self.lock:
            self._event_seq += 1
            normalized = EventEntry(
                timestamp_s=entry.timestamp_s,
                level=entry.level,
                source=entry.source,
                message=entry.message,
                code=resolved_code,
                timestamp_ns=now_ns,
                seq=self._event_seq,
                params=resolved_params,
            )
            self.events.append(normalized)

    def last_event_dict(self) -> dict[str, Any] | None:
        with self.lock:
            if not self.events:
                return None
            last = self.events[-1]
            seq = (
                last.seq if last.seq is not None and last.seq >= 1 else self._event_seq
            )
        ts_ns = (
            last.timestamp_ns
            if last.timestamp_ns is not None
            else int(last.timestamp_s * 1e9)
        )
        return {
            "seq": int(seq),
            "code": last.code or self._default_event_code(last.source, last.level),
            "message": last.message,
            "params": dict(last.params) if last.params is not None else {},
            "at": timestamp_ns_to_rfc3339(ts_ns),
        }

    def record_step_timing(self, step_ms: float, now_mono: float) -> None:
        with self.lock:
            self.step_ms_sum += step_ms
            self.step_ms_count += 1
            if step_ms > self.step_ms_max:
                self.step_ms_max = step_ms
            self.step_stamps.append(now_mono)

    def record_overrun(self) -> None:
        with self.lock:
            self.overrun_count += 1

    def set_recording_started(self, started_mono: float | None) -> None:
        with self.lock:
            self.recording_started_monotonic_s = started_mono

    def record_hand_positions(
        self, side: ArmSide, positions: tuple[float, ...]
    ) -> None:
        with self.lock:
            self.hand_last_positions[side] = positions

    def build_snapshot(
        self,
        *,
        config: SessionConfig,
        phase: SessionPhase,
        profile: EmbodimentProfile,
        arm_mappers: Mapping[ArmSide, IncrementalArmMapper | JointArmMapper],
        arm_diag: Mapping[ArmSide, InputHealth],
        hand_diag: Mapping[ArmSide, InputHealth],
        servo_telemetry: ServoTelemetry | None,
        recording_active: bool,
        active_run_id: str | None,
        hands_clutched: bool,
        hands_independent: bool,
        hand_retarget_drops: Mapping[ArmSide, int],
        hand_active: Mapping[ArmSide, bool],
        connection_state: ConnectionState,
        connection_error: str | None,
        next_retry_mono: float | None,
        free_drive_active: bool,
        available_tools: tuple[str, ...],
        pending_action: str | None,
        resolved_hand_retargeter_name: Callable[[ArmSide], str],
    ) -> SessionSnapshot:
        now_mono = time.monotonic()
        with self.lock:
            step_count = self.step_ms_count
            step_ms_avg = self.step_ms_sum / step_count if step_count > 0 else 0.0
            step_ms_max = self.step_ms_max
            overrun_count = self.overrun_count
            stamps = tuple(self.step_stamps)
            events = tuple(self.events)
            rec_started = self.recording_started_monotonic_s
            hand_last_positions = dict(self.hand_last_positions)

        actual_hz = 0.0
        if len(stamps) >= 2:
            span = stamps[-1] - stamps[0]
            if span > 0.0:
                actual_hz = (len(stamps) - 1) / span

        loop_telemetry = LoopTelemetry(
            rate_hz=float(config.rate_hz),
            actual_hz=actual_hz,
            ticks=self.stats.ticks,
            commands_sent=self.stats.commands_sent,
            step_ms_avg=step_ms_avg,
            step_ms_max=step_ms_max,
            overrun_count=overrun_count,
        )

        arms: dict[ArmSide, ArmTelemetry] = {}
        for side, arm_prof in profile.arms.items():
            mapper = arm_mappers.get(side)
            if mapper is None:
                continue
            arm_free_drive = bool(
                free_drive_active and f"arm.{side}.free_drive" in available_tools
            )
            if isinstance(mapper, JointArmMapper):
                arms[side] = ArmTelemetry(
                    side=side,
                    state=mapper.state,
                    control_space=arm_prof.control_space,
                    mapping_mode=mapper.config.mode,
                    align_error_rad=mapper.last_align_error_rad,
                    max_delta_rad=mapper.last_delta_max_rad,
                    clamped_limits=mapper.clamped_limits,
                    slew_clamped=mapper.slew_clamped,
                    delta_clamped=mapper.delta_clamped,
                    target_joints=mapper.last_target_positions,
                    input_health=arm_diag.get(side),
                    free_drive=arm_free_drive,
                )
            else:
                arms[side] = ArmTelemetry(
                    side=side,
                    state=mapper.state,
                    control_space=arm_prof.control_space,
                    mapping_mode="incremental",
                    align_error_rad=mapper.last_align_error_rad,
                    max_delta_rad=mapper.last_delta_rot_rad,
                    clamped_limits=False,
                    slew_clamped=False,
                    delta_clamped=False,
                    target_joints=(),
                    input_health=arm_diag.get(side),
                    free_drive=arm_free_drive,
                )

        hands: dict[ArmSide, HandTelemetry] = {}
        for side, hand_prof in profile.hands.items():
            last_q = hand_last_positions.get(side)
            min_rad = min(last_q) if last_q else None
            max_rad = max(last_q) if last_q else None
            hands[side] = HandTelemetry(
                side=side,
                clutched=hands_clutched,
                active=bool(hand_active.get(side, False) and not hands_clutched),
                retargeter=resolved_hand_retargeter_name(side),
                dof=len(hand_prof.canonical_joints),
                min_rad=min_rad,
                max_rad=max_rad,
                retarget_drops=hand_retarget_drops.get(side, 0),
                input_health=hand_diag.get(side),
            )

        recording_elapsed_s: float | None = None
        if recording_active and rec_started is not None:
            recording_elapsed_s = max(0.0, now_mono - rec_started)

        next_retry_s: float | None = None
        if connection_state == "reconnecting" and next_retry_mono is not None:
            next_retry_s = max(0.0, next_retry_mono - now_mono)

        return SessionSnapshot(
            profile=profile.name,
            target=config.target,
            phase=phase,
            trace_id=self.stats.trace_id,
            lease_epoch=self.stats.lease_epoch,
            recording_active=recording_active,
            recording_run_id=active_run_id,
            recording_elapsed_s=recording_elapsed_s,
            episodes_started=self.stats.episodes_started,
            episodes_completed=self.stats.episodes_completed,
            episodes_discarded=self.stats.episodes_discarded,
            hands_clutched=hands_clutched,
            hands_independent=hands_independent,
            loop=loop_telemetry,
            arms=arms,
            hands=hands,
            servo=servo_telemetry,
            events=events,
            connection_state=connection_state,
            connection_error=connection_error,
            next_retry_s=next_retry_s,
            free_drive_active=free_drive_active,
            available_tools=available_tools,
            pending_action=pending_action,
        )

    def finalize_exit_telemetry(
        self, snapshot_fn: Callable[[], SessionSnapshot]
    ) -> None:
        try:
            snap = snapshot_fn()
        except Exception:
            return
        self.stats.actual_hz = float(snap.loop.actual_hz)
        self.stats.step_ms_avg = float(snap.loop.step_ms_avg)
        self.stats.step_ms_max = float(snap.loop.step_ms_max)
        self.stats.overrun_count = int(snap.loop.overrun_count)
        if snap.servo is not None:
            self.stats.servo_frames_sent = int(snap.servo.frames_sent)
            self.stats.servo_rejected = int(snap.servo.rejected_count)
            self.stats.servo_avg_rtt_ms = float(snap.servo.avg_rtt_ms)
            self.stats.servo_p99_rtt_ms = float(snap.servo.p99_rtt_ms)
            self.stats.servo_max_gap_ms = float(snap.servo.max_gap_ms)
