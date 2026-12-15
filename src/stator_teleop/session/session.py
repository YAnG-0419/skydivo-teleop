"""Thin TeleopSession coordinator composing hold, connection, recording, triggers, tick, and telemetry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import logging
import signal
import threading
import time
from typing import Any

from stator_teleop.core import (
    ArmInputFrame,
    ArmSide,
    ArmState,
    ConnectionState,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    EventLevel,
    HandInputFrame,
    InputHealth,
    RetentionPolicy,
    ServoTelemetry,
    SessionConfig,
    SessionPhase,
    SessionSnapshot,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.inputs import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.mapping import HandRetargeter, IncrementalArmMapper, JointArmMapper
from stator_teleop.session.connection import ConnectionSupervisor, ConnectResult
from stator_teleop.session.control_bridge import (
    DEFAULT_HOLD_TIMEOUT_S,
    SessionControlBridge,
)
from stator_teleop.session.fault_reporter import InputFaultReporter
from stator_teleop.session.hold import HoldController
from stator_teleop.session.homing import (
    HoldToHomeController,
    HomeOutcome,
    HomeState,
    HomingStatus,
)
from stator_teleop.session.recording import RecordingCoordinator
from stator_teleop.session.telemetry import (
    SessionStats,
    SessionTelemetry,
    trace_scope_cm,
)
from stator_teleop.session.tick import (
    HandRetargeterManager,
    build_profile_state,
    execute_control_tick,
)
from stator_teleop.session.triggers import (
    ToolActionRunner,
    handle_trigger,
    side_label,
    sides_from_arm_tools,
)
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ControlSink,
    JsonlInputSidecar,
    LiveSidecarStream,
    is_transport_error,
)
from stator_teleop.sink.base import verify_stop_confirmed

logger = logging.getLogger(__name__)


class TeleopSession:
    """Layer 4 teleoperation session coordinator over a ControlSink."""

    def __init__(
        self,
        profile: EmbodimentProfile | None,
        config: SessionConfig,
        sink: ControlSink,
        *,
        arm_input: ArmInputAdapter | None = None,
        arm_input_factory: Callable[[EmbodimentProfile], ArmInputAdapter | None]
        | None = None,
        hand_input: HandInputAdapter | None = None,
        triggers: Sequence[TriggerSource] = (),
        hand_retargeter: HandRetargeter | None = None,
        hand_retargeters: Mapping[ArmSide, HandRetargeter] | None = None,
    ) -> None:
        if config.rate_hz <= 0.0:
            raise ValueError("SessionConfig.rate_hz must be > 0")
        if config.reconnect_interval_s <= 0.0:
            raise ValueError("SessionConfig.reconnect_interval_s must be > 0")
        self._profile_auto: bool = profile is None
        self.profile: EmbodimentProfile = (
            profile
            if profile is not None
            else EmbodimentProfile(
                name="auto",
                operator_frame=config.arm_mapping.operator_frame,
                arms={},
                hands={},
            )
        )
        self.config = config
        self.sink = sink
        self._arm_input = arm_input
        self._arm_input_factory = arm_input_factory
        self._hand_input = hand_input
        self._triggers: tuple[TriggerSource, ...] = tuple(triggers)
        self._hand_retargeter_mgr = HandRetargeterManager(
            explicit_retargeter=hand_retargeter,
            explicit_retargeters=hand_retargeters,
        )

        self._arm_mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
        self.grip_released: dict[ArmSide, bool] = {}
        self._clutch_override: dict[ArmSide, bool] = {}
        self._hand_retarget_drops: dict[ArmSide, int] = {}
        self._hand_active: dict[ArmSide, bool] = {}
        self._init_profile_state()

        self._global_pedal_clutched: bool = False
        self._hands_independent: bool = bool(config.start_clutched) and not bool(
            config.hands_follow_arms
        )
        self._hands_clutched: bool = bool(config.start_clutched) and not bool(
            config.hands_follow_arms
        )
        self._hand_only_disengaged: bool = bool(config.start_clutched)

        self.phase: SessionPhase = "idle"
        self.stats = SessionStats()
        self._closed: bool = False

        self._telemetry = SessionTelemetry(self.stats)
        self._telemetry_lock = self._telemetry.lock
        self._hold = HoldController()
        self._homing = HoldToHomeController(
            hold_s=config.home_hold_s,
            max_speed_rad_s=config.home_max_speed_rad_s,
        )
        self._connection = ConnectionSupervisor(sink)
        self._tool_runner = ToolActionRunner()
        self._control_bridge: SessionControlBridge | None = None

        self._connection_state: ConnectionState = "disconnected"
        self._connection_error: str | None = None
        self._next_retry_at: float | None = None
        self._next_retry_mono: float | None = None
        self._has_connected_once: bool = False
        self._available_tools: tuple[str, ...] = ()
        self._free_drive_active: bool = False
        self._pending_action: str | None = None
        self._stop_event = threading.Event()
        self._pending_hand_reset_event = threading.Event()
        self._tick_thread_id: int | None = None

        self._recording = RecordingCoordinator(
            sink=sink,
            stats=self.stats,
            get_config=lambda: self.config,
            get_profile=lambda: self.profile,
            is_connected=lambda: self._connection_state == "connected",
            is_closed=lambda: self._closed,
            ensure_trace_id=self._telemetry.ensure_trace_id,
            record_event=self._telemetry.record_event,
            set_recording_started=self._telemetry.set_recording_started,
            input_device_names=self._input_device_names,
            hand_retargeter_metadata=lambda: self._hand_retargeter_mgr.metadata(
                self.profile, self.config
            ),
            request_hand_retargeter_reset=self._request_hand_retargeter_reset,
        )
        self._fault_reporter = InputFaultReporter(
            trigger_fn=self._sink_trigger_service_fault,
            clear_fn=self._sink_clear_service_fault,
            is_connected=lambda: self._connection_state == "connected",
            is_closed=lambda: self._closed,
        )

    def _init_profile_state(self) -> None:
        (
            self._arm_mappers,
            self.grip_released,
            self._clutch_override,
            self._hand_retarget_drops,
            self._hand_active,
        ) = build_profile_state(self.profile, self.config, self._arm_input)

    def _bind_profile(
        self,
        resolved_profile: EmbodimentProfile,
        *,
        arm_input: ArmInputAdapter | None = None,
    ) -> None:
        """Atomically bind a dynamically described EmbodimentProfile into session state."""
        new_config = self.config
        if new_config.arm_mapping.operator_frame != resolved_profile.operator_frame:
            new_config = replace(
                new_config,
                arm_mapping=replace(
                    new_config.arm_mapping,
                    operator_frame=resolved_profile.operator_frame,
                ),
            )
        effective_arm_input = (
            arm_input
            if (arm_input is not None and self._arm_input is None)
            else self._arm_input
        )
        (
            mappers,
            grip_released,
            clutch_override,
            hand_retarget_drops,
            hand_active,
        ) = build_profile_state(resolved_profile, new_config, effective_arm_input)
        with self._telemetry_lock:
            self.config = new_config
            if arm_input is not None and self._arm_input is None:
                self._arm_input = arm_input
            self._hand_retargeter_mgr.clear_cache()
            self._arm_mappers = mappers
            self.grip_released = grip_released
            self._clutch_override = clutch_override
            self._hand_retarget_drops = hand_retarget_drops
            self._hand_active = hand_active
            self.profile = resolved_profile
            self._profile_auto = False

    def __enter__(self) -> TeleopSession:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public read-only properties & recording state forwarding
    # ------------------------------------------------------------------

    @property
    def pedal_clutched(self) -> bool:
        return self._global_pedal_clutched or any(self._clutch_override.values())

    @property
    def clutch_engaged(self) -> bool:
        return self.pedal_clutched or any(
            mapper.state in ("aligning", "engaged")
            for mapper in self._arm_mappers.values()
        )

    @property
    def clutch_engaged_by_side(self) -> dict[ArmSide, bool]:
        with self._telemetry_lock:
            mappers = dict(self._arm_mappers)
            overrides = dict(self._clutch_override)
        return {
            side: bool(
                overrides.get(side, False) or mapper.state in ("aligning", "engaged")
            )
            for side, mapper in mappers.items()
        }

    @property
    def arm_states(self) -> dict[ArmSide, ArmState]:
        return {side: mapper.state for side, mapper in self._arm_mappers.items()}

    @property
    def hands_clutched(self) -> bool:
        return self._hands_clutched

    @property
    def connection_state(self) -> ConnectionState:
        return self._connection_state

    @property
    def free_drive_active(self) -> bool:
        return self._free_drive_active

    @property
    def available_tools(self) -> tuple[str, ...]:
        return self._available_tools

    @property
    def pending_action(self) -> str | None:
        return self._pending_action

    @property
    def held(self) -> bool:
        return self._hold.held

    @property
    def motion_stopped(self) -> bool:
        return self._hold.motion_stopped

    @property
    def homing_state(self) -> HomeState:
        return self._homing.state

    @property
    def homing_status(self) -> HomingStatus:
        return self._homing.status_label

    @property
    def homing_active(self) -> bool:
        return self._homing.is_moving

    @property
    def control_bridge(self) -> SessionControlBridge | None:
        return self._control_bridge

    @property
    def recording_active(self) -> bool:
        return self._recording.recording_active

    @property
    def active_run_id(self) -> str | None:
        return self._recording.active_run_id

    @property
    def active_episode_uuid(self) -> str | None:
        return self._recording.active_episode_uuid

    @property
    def active_traceparent(self) -> str | None:
        return self._recording.active_traceparent

    @property
    def sidecar(self) -> JsonlInputSidecar | None:
        return self._recording.sidecar

    @property
    def _live_sidecar(self) -> LiveSidecarStream | None:
        return self._recording.live_sidecar

    @property
    def _acq_watch_thread(self) -> threading.Thread | None:
        return self._recording.acq_watch_thread

    @property
    def attached_run_id(self) -> str | None:
        return self._recording.attached_run_id

    @property
    def sidecar_uploads(self) -> tuple[dict[str, Any], ...]:
        return self._recording.sidecar_uploads

    def _input_device_names(self) -> dict[str, Any]:
        return {
            "arm": self._arm_input.name if self._arm_input is not None else None,
            "hand": self._hand_input.name if self._hand_input is not None else None,
            "triggers": [trigger.name for trigger in self._triggers],
        }

    # ------------------------------------------------------------------
    # PackML Hold / Resume & Servo Cancel
    # ------------------------------------------------------------------

    def _cancel_servo(self, *, only_if_in_flight: bool = False) -> None:
        cancel_fn = getattr(self.sink, "cancel_servo", None)
        if not callable(cancel_fn):
            return
        try:
            cancel_fn(only_if_in_flight=only_if_in_flight)
        except TypeError:
            try:
                cancel_fn()
            except Exception:
                pass
        except Exception:
            pass

    def _emit_hold_confirmed_effects(
        self, reason: str | None, request_id: str | None
    ) -> None:
        if self.recording_active or self.attached_run_id is not None:
            marker_payload: dict[str, Any] = {"reason": reason or ""}
            if request_id is not None:
                marker_payload["request_id"] = request_id
            self._emit_recording_marker("session_held", marker_payload)
        self._record_event(
            "WARN",
            "control",
            f"Session held ({reason or 'external_request'})",
            code="SESSION_HELD",
        )

    def _emit_resume_effects(self, reason: str | None, request_id: str | None) -> None:
        if self.recording_active or self.attached_run_id is not None:
            marker_payload: dict[str, Any] = {"reason": reason or ""}
            if request_id is not None:
                marker_payload["request_id"] = request_id
            self._emit_recording_marker("session_resumed", marker_payload)
        self._record_event(
            "INFO",
            "control",
            f"Session resumed ({reason or 'external_request'}) — re-engage clutch to move",
            code="SESSION_RESUMED",
        )

    def control_status(self) -> dict[str, Any]:
        """Return thread-safe session control status for litchi.teleop.session_control.v1."""
        status = self._hold.control_status(self._recording.effective_recording_status())
        status["homing_state"] = self._homing.status_label
        status["clutch_engaged"] = self.clutch_engaged_by_side
        status["last_event"] = self._telemetry.last_event_dict()
        return status

    def request_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
        timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
    ) -> dict[str, Any]:
        """Request a confirmed PackML workflow pause and wait for step() acknowledgement."""
        self._cancel_servo(only_if_in_flight=True)
        return self._hold.request_hold(
            reason=reason,
            request_id=request_id,
            timeout_s=timeout_s,
            is_loop_connected=lambda: (
                self.phase == "running"
                and self._connection_state == "connected"
                and not self._closed
            ),
            is_idle_or_stopped=lambda: (
                self.phase in ("idle", "stopped") or self._closed
            ),
            clutch_all_locally=self._clutch_all_locally,
            recording_status=self._recording.effective_recording_status,
            on_offline_confirmed=self._emit_hold_confirmed_effects,
            on_offline_failed=lambda err: self._record_event(
                "ERROR",
                "control",
                f"Session hold unconfirmed: {err}",
            ),
        )

    def request_resume(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Clear a PackML workflow hold while keeping clutches disengaged until re-engaged."""
        return self._hold.request_resume(
            reason=reason,
            request_id=request_id,
            recording_status=self._recording.effective_recording_status,
            on_resumed=self._emit_resume_effects,
        )

    def _apply_hold_in_step(self, tick_s: float, *, force_stop: bool = False) -> None:
        pending = self._hold.begin_apply()
        if pending is None:
            return

        if self._homing.is_active:
            self._homing.cancel(reason="session_hold")
            with self._telemetry_lock:
                if self._pending_action == "HOMING":
                    self._pending_action = None

        was_active = (
            force_stop
            or (not pending.was_motion_stopped)
            or self.clutch_engaged
            or any(self._hand_active.values())
        )
        self._clutch_all_locally()
        with self._telemetry_lock:
            self._hand_active = {side: False for side in self.profile.hands}

        if was_active:
            if self._connection_state != "connected":
                err_msg = "transport disconnected without remote stop confirmation"
                self._hold.fail_hold(pending.generation, error=err_msg)
                self._record_event(
                    "ERROR", "control", f"Session hold failed: {err_msg}"
                )
                return
            stop_groups = tuple(
                dict.fromkeys((*self._active_groups(), *self._hold.unstopped_groups))
            )
            try:
                stop_res = self.sink.stop("controlled_stop", groups=stop_groups or None)
                verify_stop_confirmed(
                    stop_res,
                    level="controlled_stop",
                    requested_groups=stop_groups or None,
                    allow_none=True,
                )
            except Exception as exc:
                err_msg = (
                    f"remote stop confirmation failed ({type(exc).__name__}: {exc})"
                )
                self._hold.fail_hold(pending.generation, error=err_msg)
                self._handle_sink_error(exc, tick_s=tick_s, context="hold_stop")
                self._record_event(
                    "ERROR", "control", f"Session hold failed: {err_msg}"
                )
                return

        if self._hold.confirm_hold(pending.generation):
            self._emit_hold_confirmed_effects(pending.reason, pending.request_id)

    def _stop_homing_groups(
        self,
        groups: Sequence[str],
        *,
        tick_s: float,
        context: str,
    ) -> None:
        requested = tuple(groups) or None
        if self._connection_state != "connected":
            return
        try:
            stop_res = self.sink.stop("controlled_stop", groups=requested)
            verify_stop_confirmed(
                stop_res,
                level="controlled_stop",
                requested_groups=requested,
                allow_none=True,
            )
        except Exception as exc:
            self._hold.mark_motion_unknown(requested)
            self._handle_sink_error(exc, tick_s=tick_s, context=context)
        else:
            self._hold.mark_motion_stopped(requested)

    def _handle_homing_outcome(
        self,
        outcome: HomeOutcome,
        *,
        tick_s: float,
        stop_if_needed: bool = True,
    ) -> None:
        if outcome.kind == "started":
            with self._telemetry_lock:
                self._pending_action = "HOMING"
            self._record_event(
                "INFO",
                "homing",
                f"Hold-to-Home started: {outcome.reason}",
                code="HOMING_STARTED",
            )
            logger.info("Hold-to-Home started: %s", outcome.reason)
            return

        with self._telemetry_lock:
            if self._pending_action == "HOMING":
                self._pending_action = None

        if outcome.kind == "completed":
            if stop_if_needed and outcome.groups:
                self._stop_homing_groups(
                    outcome.groups, tick_s=tick_s, context="homing_complete_stop"
                )
            self._clutch_all_locally()
            self._record_event(
                "INFO",
                "homing",
                f"Hold-to-Home complete ({outcome.reason}) — clutched idle",
                code="HOMING_COMPLETED",
            )
            logger.info("Hold-to-Home complete (%s) — clutched idle", outcome.reason)
            return

        if outcome.kind == "cancelled":
            if stop_if_needed and outcome.groups:
                self._stop_homing_groups(
                    outcome.groups, tick_s=tick_s, context="homing_cancel_stop"
                )
            self._clutch_all_locally()
            if outcome.error is not None:
                self._handle_sink_error(
                    outcome.error, tick_s=tick_s, context="homing_observe"
                )
            self._record_event(
                "WARN",
                "homing",
                f"Hold-to-Home cancelled ({outcome.reason}) — clutched idle",
                code="HOMING_ABORTED",
            )
            logger.warning(
                "Hold-to-Home cancelled (%s) — clutched idle", outcome.reason
            )
            return

        if outcome.kind in ("noop", "failed"):
            self._clutch_all_locally()
            if outcome.error is not None:
                self._handle_sink_error(
                    outcome.error, tick_s=tick_s, context="homing_start"
                )
            self._record_event(
                "WARN",
                "homing",
                f"Hold-to-Home skipped ({outcome.reason})",
                code="HOMING_ABORTED" if outcome.kind == "failed" else "HOMING_NOOP",
            )
            logger.warning("Hold-to-Home skipped (%s)", outcome.reason)
            return

        if outcome.kind == "disarmed":
            self._record_event(
                "INFO",
                "homing",
                f"Hold-to-Home disarmed ({outcome.reason})",
                code="HOMING_DISARMED",
            )

    def _cancel_homing(
        self,
        tick_s: float,
        *,
        reason: str,
        stop_robot: bool = True,
    ) -> None:
        outcome = self._homing.cancel(reason=reason)
        if outcome is not None:
            self._handle_homing_outcome(
                outcome, tick_s=tick_s, stop_if_needed=stop_robot
            )

    def _step_homing(self, tick_s: float) -> TeleopCommand | None:
        if self._homing.state not in ("arming", "moving"):
            return None

        was_moving = self._homing.is_moving
        result = self._homing.tick(
            tick_s,
            profile=self.profile,
            home_joints=self.config.home_joints,
            observe_fn=self.sink.observe,
            ttl_s=self.config.servo_ttl_s,
            max_joint_step_rad=self.config.max_joint_step_rad,
        )

        if not was_moving and self._homing.is_moving:
            self._clutch_all_locally()
            with self._telemetry_lock:
                self._hand_active = {side: False for side in self.profile.hands}

        sent_cmd: TeleopCommand | None = None
        if result.command is not None and not result.command.is_empty():
            commanded_groups = (
                *result.command.arm_joints.keys(),
                *result.command.hand_joints.keys(),
            )
            try:
                self.sink.send_servo(result.command)
            except Exception as exc:
                self._hold.mark_motion_unknown(commanded_groups)
                cancel_outcome = self._homing.cancel(reason=f"send_servo failed: {exc}")
                with self._telemetry_lock:
                    if self._pending_action == "HOMING":
                        self._pending_action = None
                self._clutch_all_locally()
                self._handle_sink_error(exc, tick_s=tick_s, context="homing_servo")
                if cancel_outcome is not None and self._connection_state == "connected":
                    self._stop_homing_groups(
                        commanded_groups, tick_s=tick_s, context="homing_error_stop"
                    )
                self._record_event(
                    "WARN",
                    "homing",
                    f"Hold-to-Home cancelled (send_servo failed: {exc}) — clutched idle",
                )
                return TeleopCommand()
            self.stats.commands_sent += 1
            self._hold.mark_motion_active(commanded_groups)
            self._record_sidecar_command(tick_s, result.command)
            sent_cmd = result.command

        if result.outcome is not None:
            self._handle_homing_outcome(result.outcome, tick_s=tick_s)

        return sent_cmd

    # ------------------------------------------------------------------
    # Internal helpers used by tick / triggers / connection
    # ------------------------------------------------------------------

    def _sink_call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        call_fn = getattr(self.sink, "call_tool", None)
        if not callable(call_fn):
            raise RuntimeError(f"ControlSink does not support call_tool({name!r})")
        result = call_fn(name, dict(payload) if payload is not None else {})
        return dict(result) if isinstance(result, Mapping) else {}

    def _sink_trigger_service_fault(self, **kwargs: Any) -> None:
        fn = getattr(self.sink, "trigger_service_fault", None)
        if callable(fn):
            fn(**kwargs)

    def _sink_clear_service_fault(self, **kwargs: Any) -> None:
        fn = getattr(self.sink, "clear_service_fault", None)
        if callable(fn):
            fn(**kwargs)

    def _drain_input_events(self) -> None:
        for adapter in (self._arm_input, self._hand_input):
            drain_fn = getattr(adapter, "drain_events", None)
            if callable(drain_fn):
                for entry in drain_fn():
                    self._telemetry.record_event_entry(entry)

    def _observe_input_faults(self, tick_s: float) -> None:
        if self._connection_state != "connected":
            return
        arm_diag_fn = getattr(self._arm_input, "diagnostics", None)
        arm_diag: Mapping[ArmSide, InputHealth] = (
            arm_diag_fn() if callable(arm_diag_fn) else {}
        )
        hand_diag_fn = getattr(self._hand_input, "diagnostics", None)
        hand_diag: Mapping[ArmSide, InputHealth] = (
            hand_diag_fn() if callable(hand_diag_fn) else {}
        )
        if arm_diag or hand_diag:
            self._fault_reporter.observe(arm_diag, hand_diag, now_s=tick_s)

    def flush_input_faults(self, timeout_s: float = 2.0) -> bool:
        """Wait for any queued off-tick FaultService input reports to finish."""
        return self._fault_reporter.flush(timeout_s=timeout_s)

    def _sink_lease_error(self) -> Exception | None:
        err = getattr(self.sink, "lease_error", None)
        return err if isinstance(err, Exception) else None

    def _matching_arm_tools(self, suffix: str) -> tuple[str, ...]:
        return tuple(
            tool_name
            for side in ("left", "right")
            if (tool_name := f"arm.{side}.{suffix}") in self._available_tools
        )

    def _clutch_arms_locally(self, sides: Sequence[ArmSide] | None = None) -> None:
        target_sides = (
            list(self._arm_mappers.keys())
            if sides is None
            else [s for s in sides if s in self._arm_mappers]
        )
        for side in target_sides:
            self._clutch_override[side] = False
            self.grip_released[side] = False
            self._arm_mappers[side].set_clutched()
        if sides is None:
            self._global_pedal_clutched = False
        else:
            self._global_pedal_clutched = any(self._clutch_override.values())

    def _clutch_all_locally(self) -> None:
        self._clutch_arms_locally()
        if self.config.hands_follow_arms:
            self._hands_independent = False
            self._hands_clutched = False
        else:
            self._hands_clutched = True
        self._hand_only_disengaged = True
        self._reset_hand_retargeters()

    def _reset_hand_retargeters(self, sides: Sequence[ArmSide] | None = None) -> None:
        self._hand_retargeter_mgr.reset(sides, self.profile.hands)

    def _request_hand_retargeter_reset(self) -> None:
        """Schedule a hand retargeter reset to run strictly on the 60 Hz tick thread."""
        self._pending_hand_reset_event.set()

    def _drain_hand_retargeter_reset(self) -> None:
        if self._pending_hand_reset_event.is_set():
            self._pending_hand_reset_event.clear()
            self._reset_hand_retargeters(None)

    def _maybe_drain_hand_retargeter_reset_on_caller(self) -> None:
        if (
            self._tick_thread_id is None
            or threading.get_ident() == self._tick_thread_id
        ):
            self._drain_hand_retargeter_reset()

    def _close_local_adapters(self) -> None:
        for adapter in (self._arm_input, self._hand_input, *self._triggers):
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass

    def _active_arm_groups(self) -> tuple[str, ...]:
        return () if self._arm_input is None else self.profile.arm_groups()

    def _active_hand_groups(self) -> tuple[str, ...]:
        return () if self._hand_input is None else self.profile.hand_groups()

    def _active_groups(self) -> tuple[str, ...]:
        return (*self._active_arm_groups(), *self._active_hand_groups())

    def _groups_for_sides(
        self,
        sides: Sequence[ArmSide] | None,
        *,
        include_hands: bool = True,
    ) -> tuple[str, ...]:
        if sides is None:
            return self._active_groups() if include_hands else self._active_arm_groups()
        groups: list[str] = []
        if self._arm_input is not None:
            for side in sides:
                if side in self.profile.arms:
                    groups.append(self.profile.arms[side].group)
        if include_hands and self._hand_input is not None:
            for side in sides:
                if side in self.profile.hands:
                    groups.append(self.profile.hands[side].group)
        return tuple(groups)

    def _target_sides(self, side: ArmSide | None) -> list[ArmSide]:
        if side is not None:
            return [side] if side in self._arm_mappers else []
        return list(self._arm_mappers.keys())

    def _ensure_trace_id(self) -> str:
        return self._telemetry.ensure_trace_id()

    def _record_event(
        self,
        level: EventLevel,
        source: str,
        message: str,
        *,
        code: str | None = None,
    ) -> None:
        self._telemetry.record_event(level, source, message, code=code)

    def _emit_recording_marker(
        self, kind: str, payload: Mapping[str, Any] | None = None
    ) -> None:
        self._recording.emit_marker(kind, payload)

    def _write_sidecar_trigger(self, event: TriggerEvent) -> None:
        self._recording.write_trigger(event)

    def _write_sidecar_arm_samples(
        self, arm_samples: Mapping[ArmSide, ArmInputFrame]
    ) -> None:
        self._recording.write_arm_samples(arm_samples)

    def _write_sidecar_hand_samples(
        self, hand_samples: Mapping[ArmSide, HandInputFrame]
    ) -> None:
        self._recording.write_hand_samples(hand_samples)

    def _record_sidecar_command(self, tick_s: float, cmd: TeleopCommand) -> None:
        self._recording.record_command(tick_s, cmd)

    # ------------------------------------------------------------------
    # Async connect, tool, and recording worker draining
    # ------------------------------------------------------------------

    def _launch_connect_worker(self) -> None:
        if self._closed:
            return
        trace_id = self._ensure_trace_id()
        launched = self._connection.launch_connect(
            trace_id=trace_id,
            config=self.config,
            profile=self.profile,
            profile_auto=self._profile_auto,
            has_arm_input=self._arm_input is not None,
            has_hand_input=self._hand_input is not None,
            arm_input_factory=self._arm_input_factory,
        )
        if not launched:
            return
        with self._telemetry_lock:
            self._connection_state = "connecting"
            self._next_retry_at = None
            self._next_retry_mono = None
        if self.phase != "stopped":
            self.phase = "connecting"

    def _drain_connect_result(self, tick_s: float) -> None:
        result = self._connection.drain_result()
        if result is None:
            return

        if result.ok:
            if result.resolved_profile is not None:
                self._bind_profile(
                    result.resolved_profile,
                    arm_input=result.created_arm_input,
                )
            elif result.created_arm_input is not None and self._arm_input is None:
                self._arm_input = result.created_arm_input
            was_reconnect = self._has_connected_once
            self._has_connected_once = True
            self.stats.lease_epoch = result.lease_epoch
            with self._telemetry_lock:
                self._connection_state = "connected"
                self._connection_error = None
                self._next_retry_at = None
                self._next_retry_mono = None
                self._available_tools = result.tools
                self._free_drive_active = False
            self.phase = "running"
            if was_reconnect or self.config.start_clutched or self._hold.is_inhibited:
                self._clutch_all_locally()
            verb = "Reconnected" if was_reconnect else "Connected"
            self._record_event(
                "INFO",
                "session",
                f"{verb} to {self.config.target} (lease={result.lease_epoch}, tools={len(result.tools)})",
            )
            logger.info(
                "%s to %s (profile=%s lease_epoch=%d tools=%d)",
                verb,
                self.config.target,
                self.profile.name,
                result.lease_epoch,
                len(result.tools),
            )
            if was_reconnect:
                for orphaned in self._recording.pop_interrupted_run_ids():
                    self._recording.enqueue_cleanup_orphaned(orphaned)
            if (
                not was_reconnect
                and self.config.recording.enabled
                and not self._recording.recording_active_or_starting
            ):
                self._recording.enqueue_start_episode(
                    run_id=self.config.recording.run_id
                )
            elif (
                not was_reconnect
                and not self.config.recording.enabled
                and self.config.recording.attach_run_id
                and self._recording.attached_run_id is None
                and not self.recording_active
            ):
                self._recording.enqueue_attach_sidecar(
                    self.config.recording.attach_run_id
                )
            self._recording.start_acquisition_watcher()
            return

        retry_s = self.config.reconnect_interval_s
        err_text = result.error or "connection failed"
        with self._telemetry_lock:
            self._connection_state = "reconnecting"
            self._connection_error = err_text
            self._next_retry_at = tick_s + retry_s
            self._next_retry_mono = time.monotonic() + retry_s
            self._available_tools = ()
            self._free_drive_active = False
        if self.phase != "stopped":
            self.phase = "connecting"
        self._record_event(
            "WARN",
            "connection",
            f"Connect to {self.config.target} failed ({err_text}); retrying in {retry_s:.1f}s",
        )
        logger.warning(
            "Connect to %s failed (%s); retrying in %.1fs",
            self.config.target,
            err_text,
            retry_s,
        )

    def _launch_tool_worker(
        self,
        *,
        action: str,
        pending_label: str,
        calls: Sequence[tuple[str, dict[str, Any]]],
        pre_stop_groups: Sequence[str] = (),
    ) -> None:
        launched = self._tool_runner.launch(
            action=action,
            calls=calls,
            pre_stop_groups=pre_stop_groups,
            trace_id=self._ensure_trace_id(),
            stop_fn=lambda level, groups: self.sink.stop(level, groups=groups),
            call_tool_fn=self._sink_call_tool,
            is_closed_fn=lambda: self._closed,
        )
        if launched:
            with self._telemetry_lock:
                self._pending_action = pending_label

    def _drain_tool_result(self, tick_s: float) -> None:
        result = self._tool_runner.drain_result()
        if result is None:
            return

        with self._telemetry_lock:
            self._pending_action = None

        transport_err: Exception | None = None
        for outcome in result.outcomes:
            if outcome.ok:
                self._record_event(
                    "INFO", "tool", f"{outcome.tool_name}: {outcome.detail}"
                )
                logger.info("Tool %s succeeded: %s", outcome.tool_name, outcome.detail)
            else:
                self._record_event(
                    "WARN", "tool", f"{outcome.tool_name} failed: {outcome.detail}"
                )
                logger.warning("Tool %s failed: %s", outcome.tool_name, outcome.detail)
                if outcome.transport_error is not None and transport_err is None:
                    transport_err = outcome.transport_error

        if transport_err is not None:
            self._handle_transport_drop(transport_err, tick_s, context=result.action)
            return

        any_ok = any(o.ok for o in result.outcomes)
        all_ok = bool(result.outcomes) and all(o.ok for o in result.outcomes)
        action_sides = sides_from_arm_tools([o.tool_name for o in result.outcomes])
        s_label = side_label(action_sides)
        if result.action == "recover_arms":
            was_free_drive = self._free_drive_active
            if any_ok:
                with self._telemetry_lock:
                    self._free_drive_active = False
            self._emit_recording_marker(
                "arm_recovery_completed", {"side": s_label, "ok": all_ok}
            )
            if was_free_drive and any_ok:
                self._emit_recording_marker(
                    "free_drive_exited", {"side": s_label, "ok": all_ok}
                )
        elif result.action == "teach_on":
            if any_ok:
                was_free_drive = self._free_drive_active
                with self._telemetry_lock:
                    self._free_drive_active = True
                if not was_free_drive:
                    self._emit_recording_marker(
                        "free_drive_entered", {"side": s_label, "ok": all_ok}
                    )
                self._record_event(
                    "INFO" if all_ok else "WARN",
                    "teach",
                    (
                        "Teach mode (free-drive) ON — arms safe to move by hand; press 'g' to exit"
                        if all_ok
                        else "Teach mode partially enabled; press 'g' to exit before engaging arms"
                    ),
                )
        elif result.action == "teach_off":
            if all_ok:
                was_free_drive = self._free_drive_active
                with self._telemetry_lock:
                    self._free_drive_active = False
                self._clutch_arms_locally()
                if was_free_drive:
                    self._emit_recording_marker(
                        "free_drive_exited", {"side": s_label, "ok": True}
                    )
                self._record_event(
                    "INFO",
                    "teach",
                    "Teach mode OFF — arms clutched and holding in place",
                )
            else:
                self._record_event(
                    "WARN",
                    "teach",
                    "Teach mode disable failed on at least one arm; retry 'g' or recover 'f'",
                )

    def _drain_recording_errors(self, tick_s: float) -> None:
        for ev in self._recording.drain_errors():
            self._handle_sink_error(
                ev.exc, tick_s=tick_s, context=ev.context, clutch_arms=False
            )

    def _handle_transport_drop(
        self, exc: Exception, tick_s: float, *, context: str
    ) -> None:
        if self._connection_state == "reconnecting" and self.phase == "connecting":
            return
        was_active = (
            (not self._hold.motion_stopped)
            or self.clutch_engaged
            or any(self._hand_active.values())
        )
        self._cancel_servo()
        self._homing.cancel(reason="transport_drop")
        self._clutch_all_locally()
        self._recording.on_transport_drop()
        self._fault_reporter.on_transport_drop()

        retry_s = self.config.reconnect_interval_s
        err_text = f"{type(exc).__name__}: {exc}"
        with self._telemetry_lock:
            self._connection_state = "reconnecting"
            self._connection_error = err_text
            self._next_retry_at = tick_s + retry_s
            self._next_retry_mono = time.monotonic() + retry_s
            self._free_drive_active = False
            self._pending_action = None
            self._hand_active = {side: False for side in self.profile.hands}
        self.phase = "connecting"
        self._hold.on_transport_drop(error=err_text, was_active=was_active)
        self._record_event(
            "ERROR",
            "connection",
            f"Disconnected during {context} ({err_text}); clutching safely, retrying in {retry_s:.1f}s",
        )
        logger.error(
            "Transport/lease drop during %s (%s); clutching safely and reconnecting in %.1fs",
            context,
            err_text,
            retry_s,
        )
        self._connection.invalidate_and_disconnect_async()

    def _handle_sink_error(
        self,
        exc: Exception,
        *,
        tick_s: float,
        context: str,
        sides: Sequence[ArmSide] | None = None,
        clutch_arms: bool = True,
    ) -> bool:
        if is_transport_error(exc):
            self._handle_transport_drop(exc, tick_s, context=context)
            return True
        if clutch_arms:
            self._clutch_arms_locally(sides)
        self._record_event(
            "WARN",
            "sink",
            f"{context} failed ({exc}) — press 'f' to recover or 'g' for teach mode",
        )
        logger.warning(
            "Non-transport sink error during %s: %s (arms clutched; press 'f' to recover or 'g' for teach mode)",
            context,
            exc,
        )
        return False

    def _handle_trigger(
        self, event: TriggerEvent, *, tick_s: float | None = None
    ) -> bool:
        return handle_trigger(self, event, tick_s=tick_s)

    # ------------------------------------------------------------------
    # Public Lifecycle: start / step / snapshot / run / recording / close
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self.phase in ("running", "connecting"):
            return
        self._closed = False
        self._connection.reset_for_start()
        self._recording.reset_for_start()
        self._fault_reporter.reset()
        trace_id = self._ensure_trace_id()

        try:
            self._hand_retargeter_mgr.prepare(
                self.profile,
                self.config,
                has_hand_input=self._hand_input is not None,
            )
            if self._arm_input is not None:
                self._arm_input.start()
            if self._hand_input is not None:
                self._hand_input.start()
            for trigger in self._triggers:
                trigger.start()
        except Exception:
            self._close_local_adapters()
            self._hand_retargeter_mgr.close()
            raise

        if self.config.control_socket is not None and self._control_bridge is None:
            bridge = SessionControlBridge(
                self,
                socket_path=self.config.control_socket,
                socket_mode=self.config.control_socket_mode,
            )
            try:
                bridge.start()
            except Exception:
                self._close_local_adapters()
                self._hand_retargeter_mgr.close()
                raise
            self._control_bridge = bridge

        if self.config.wait_for_server:
            with self._telemetry_lock:
                self._connection_state = "connecting"
                self._connection_error = None
                self._next_retry_at = None
                self._next_retry_mono = None
                self._available_tools = ()
                self._free_drive_active = False
                self._pending_action = None
            self.phase = "connecting"
            self._record_event(
                "INFO",
                "session",
                f"Connecting to {self.config.target} (profile={self.profile.name} trace={trace_id})",
            )
            logger.info(
                "TeleopSession starting non-blocking connect (profile=%s target=%s trace_id=%s triggers=%s)",
                self.profile.name,
                self.config.target,
                trace_id,
                [t.name for t in self._triggers],
            )
            self._launch_connect_worker()
            return

        connect_result: ConnectResult | None = None
        was_profile_auto = self._profile_auto
        prev_profile = self.profile
        prev_config = self.config
        try:
            connect_result = self._connection.connect_blocking(
                trace_id=trace_id,
                config=self.config,
                profile=self.profile,
                profile_auto=self._profile_auto,
                has_arm_input=self._arm_input is not None,
                has_hand_input=self._hand_input is not None,
                arm_input_factory=self._arm_input_factory,
            )
            if connect_result.resolved_profile is not None:
                self._bind_profile(
                    connect_result.resolved_profile,
                    arm_input=connect_result.created_arm_input,
                )
                self._hand_retargeter_mgr.prepare(
                    self.profile,
                    self.config,
                    has_hand_input=self._hand_input is not None,
                )
            elif (
                connect_result.created_arm_input is not None and self._arm_input is None
            ):
                self._arm_input = connect_result.created_arm_input
            epoch = connect_result.lease_epoch
            self.stats.lease_epoch = epoch
            tools = connect_result.tools

            self._has_connected_once = True
            with self._telemetry_lock:
                self._connection_state = "connected"
                self._connection_error = None
                self._next_retry_at = None
                self._next_retry_mono = None
                self._available_tools = tools
                self._free_drive_active = False
                self._pending_action = None
            self.phase = "running"

            if self.config.recording.enabled:
                self.start_episode(run_id=self.config.recording.run_id)
            elif self.config.recording.attach_run_id:
                self.attach_sidecar(self.config.recording.attach_run_id)
            self._recording.start_acquisition_watcher()
        except Exception:
            self._recording.stop_acquisition_watcher(join_timeout_s=0.5)
            if self.recording_active:
                try:
                    self.stop_episode(
                        outcome="aborted", outcome_reason="startup_failed"
                    )
                except Exception:
                    pass
            elif self.attached_run_id is not None:
                self._recording.on_transport_drop()
            if connect_result is not None:
                if (
                    connect_result.created_arm_input is not None
                    and self._arm_input is not connect_result.created_arm_input
                ):
                    try:
                        connect_result.created_arm_input.close()
                    except Exception:
                        pass
                self._connection.release_body_lease()
                self._connection.disconnect_sink()
            if self._control_bridge is not None:
                self._control_bridge.close()
                self._control_bridge = None
            self._close_local_adapters()
            self._hand_retargeter_mgr.close()
            if (
                connect_result is not None
                and connect_result.created_arm_input is not None
                and self._arm_input is connect_result.created_arm_input
            ):
                self._arm_input = None
            if was_profile_auto:
                with self._telemetry_lock:
                    self.profile = prev_profile
                    self.config = prev_config
                    self._profile_auto = True
            self._has_connected_once = False
            with self._telemetry_lock:
                self._connection_state = "disconnected"
                self._available_tools = ()
                self._free_drive_active = False
                self._pending_action = None
            self.phase = "idle"
            raise

        self._record_event(
            "INFO",
            "session",
            f"Running profile={self.profile.name} lease={epoch} trace={trace_id}",
        )
        logger.info(
            "TeleopSession running (profile=%s lease_epoch=%d trace_id=%s arms=%s hands_clutched=%s triggers=%s)",
            self.profile.name,
            self.stats.lease_epoch,
            trace_id,
            self.arm_states,
            self._hands_clutched,
            [t.name for t in self._triggers],
        )

    def step(self, now_s: float | None = None) -> TeleopCommand | None:
        return execute_control_tick(self, now_s=now_s)

    def snapshot(self) -> SessionSnapshot:
        arm_diag_fn = getattr(self._arm_input, "diagnostics", None)
        arm_diag: Mapping[ArmSide, InputHealth] = (
            arm_diag_fn() if callable(arm_diag_fn) else {}
        )
        hand_diag_fn = getattr(self._hand_input, "diagnostics", None)
        hand_diag: Mapping[ArmSide, InputHealth] = (
            hand_diag_fn() if callable(hand_diag_fn) else {}
        )
        servo_stats_fn = getattr(self.sink, "servo_stats", None)
        servo_telemetry: ServoTelemetry | None = (
            servo_stats_fn() if callable(servo_stats_fn) else None
        )
        with self._telemetry_lock:
            profile = self.profile
            arm_mappers = dict(self._arm_mappers)
            hand_retarget_drops = dict(self._hand_retarget_drops)
            hand_active = dict(self._hand_active)
            conn_state = self._connection_state
            conn_error = self._connection_error
            next_retry_mono = self._next_retry_mono
            free_drive_active = self._free_drive_active
            available_tools = self._available_tools
            pending_action = self._pending_action
        return self._telemetry.build_snapshot(
            config=self.config,
            phase=self.phase,
            profile=profile,
            arm_mappers=arm_mappers,
            arm_diag=arm_diag,
            hand_diag=hand_diag,
            servo_telemetry=servo_telemetry,
            recording_active=self.recording_active,
            active_run_id=self.active_run_id,
            hands_clutched=self._hands_clutched,
            hands_independent=self._hands_independent,
            hand_retarget_drops=hand_retarget_drops,
            hand_active=hand_active,
            connection_state=conn_state,
            connection_error=conn_error,
            next_retry_mono=next_retry_mono,
            free_drive_active=free_drive_active,
            available_tools=available_tools,
            pending_action=pending_action,
            resolved_hand_retargeter_name=lambda side: (
                self._hand_retargeter_mgr.resolved_name(side, self.config)
            ),
        )

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(
        self,
        *,
        duration_s: float | None = None,
        max_ticks: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        install_signal_handlers: bool = True,
    ) -> SessionStats:
        period_s = 1.0 / self.config.rate_hz
        trace_id = self._ensure_trace_id()
        prev_handlers: dict[signal.Signals, Any] = {}
        if (
            install_signal_handlers
            and threading.current_thread() is threading.main_thread()
        ):

            def _on_signal(signum: int, _frame: Any) -> None:
                if self._stop_event.is_set():
                    if signum == signal.SIGINT:
                        raise KeyboardInterrupt
                    return
                self._stop_event.set()

            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_signal)
                except (ValueError, OSError):
                    pass

        with trace_scope_cm(trace_id):
            try:
                self.start()
                start_s = clock_fn()
                next_tick_s = start_s
                while not self._stop_event.is_set() and self.phase in (
                    "connecting",
                    "running",
                ):
                    if max_ticks is not None and self.stats.ticks >= max_ticks:
                        break
                    now_s = clock_fn()
                    if duration_s is not None and (now_s - start_s) >= duration_s:
                        break

                    self.step(now_s)

                    if self._stop_event.is_set() or self.phase not in (
                        "connecting",
                        "running",
                    ):
                        break
                    if max_ticks is not None and self.stats.ticks >= max_ticks:
                        break

                    next_tick_s += period_s
                    after_s = clock_fn()
                    if duration_s is not None and (after_s - start_s) >= duration_s:
                        break

                    remaining = next_tick_s - after_s
                    if remaining > 0.0:
                        if duration_s is not None:
                            remaining = min(
                                remaining,
                                max(0.0, (start_s + duration_s) - after_s),
                            )
                        if remaining > 0.0:
                            if sleep_fn is time.sleep:
                                self._stop_event.wait(remaining)
                            else:
                                sleep_fn(remaining)
                    else:
                        if remaining < 0.0:
                            self._telemetry.record_overrun()
                        next_tick_s = after_s
            except KeyboardInterrupt:
                pass
            finally:
                try:
                    self.close()
                finally:
                    for sig, prev in prev_handlers.items():
                        try:
                            signal.signal(sig, prev)
                        except (ValueError, OSError):
                            pass
        return self.stats

    def flush_recording_ops(self, timeout_s: float = 5.0) -> bool:
        """Wait for any queued off-tick recording worker operations to finish."""
        return self._recording.flush_ops(timeout_s=timeout_s)

    def start_episode(
        self,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        *,
        task_id: str | None = None,
        task_description: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        try:
            return self._recording.start_episode(
                run_id=run_id,
                extra_tags=extra_tags,
                extra_metadata=extra_metadata,
                task_id=task_id,
                task_description=task_description,
                episode_kind=episode_kind,
                contains_recovery=contains_recovery,
                failure_mode=failure_mode,
                retention_policy=retention_policy,
                assignment_id=assignment_id,
                scene_id=scene_id,
                traceparent=traceparent,
            )
        finally:
            self._maybe_drain_hand_retargeter_reset_on_caller()

    def stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            return self._recording.stop_episode(
                outcome=outcome,
                outcome_reason=outcome_reason,
                episode_kind=episode_kind,
                contains_recovery=contains_recovery,
                failure_mode=failure_mode,
                retention_policy=retention_policy,
                assignment_id=assignment_id,
            )
        finally:
            self._maybe_drain_hand_retargeter_reset_on_caller()

    def cancel_episode(self, *, reason: str | None = None) -> dict[str, Any] | None:
        try:
            return self._recording.cancel_episode(reason=reason)
        finally:
            self._maybe_drain_hand_retargeter_reset_on_caller()

    def attach_sidecar(
        self,
        run_id: str,
        *,
        episode_uuid: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> JsonlInputSidecar:
        return self._recording.attach_sidecar(
            run_id,
            episode_uuid=episode_uuid,
            metadata=metadata,
            traceparent=traceparent,
        )

    def push_sidecar(
        self,
        *,
        run_id: str | None = None,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        timeout_s: float = 10.0,
    ) -> dict[str, Any] | None:
        return self._recording.push_sidecar(
            run_id=run_id,
            stream_name=stream_name,
            timeout_s=timeout_s,
        )

    def close(self) -> None:
        if self._closed:
            self.phase = "stopped"
            return
        self._telemetry.finalize_exit_telemetry(self.snapshot)
        self._closed = True
        self._homing.cancel(reason="session_close")
        self._cancel_servo()
        self._connection.close(join_timeout_s=0.5)
        self._tool_runner.join(timeout_s=0.5)

        if self._free_drive_active and self._connection_state == "connected":
            fd_tools = self._matching_arm_tools("free_drive")
            all_fd_ok = True
            for tool_name in fd_tools:
                try:
                    self._sink_call_tool(tool_name, {"data": False})
                except Exception:
                    all_fd_ok = False
            with self._telemetry_lock:
                self._free_drive_active = False
            if (self.recording_active or self.attached_run_id is not None) and fd_tools:
                self._emit_recording_marker(
                    "free_drive_exited",
                    {
                        "side": side_label(sides_from_arm_tools(fd_tools)),
                        "ok": all_fd_ok,
                    },
                )

        self._fault_reporter.close(is_connected=self._connection_state == "connected")
        self._recording.close(is_connected=self._connection_state == "connected")
        self._clutch_all_locally()
        self._close_local_adapters()
        try:
            self._hand_retargeter_mgr.close()
        except Exception:
            pass

        try:
            self.sink.close()
        except Exception:
            pass
        finally:
            self.phase = "stopped"
            self._hold.on_session_closed()
            if self._control_bridge is not None:
                try:
                    self._control_bridge.close()
                except Exception:
                    pass
                self._control_bridge = None
            with self._telemetry_lock:
                self._connection_state = "disconnected"
                self._next_retry_at = None
                self._next_retry_mono = None
                self._pending_action = None
                self._free_drive_active = False
                self._hand_active = {side: False for side in self.profile.hands}
            self._telemetry.set_recording_started(None)
            self._record_event("INFO", "session", "Session closed")
