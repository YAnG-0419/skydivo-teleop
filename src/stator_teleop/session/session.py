from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
import inspect
import logging
import os
from pathlib import Path
import shutil
import signal
import tempfile
import threading
import time
from typing import Any
import uuid

from stator_teleop.core import (
    AcquisitionStateEvent,
    ArmInputSample,
    ArmJointSample,
    ArmSide,
    ArmState,
    ArmTelemetry,
    ConnectionState,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    EventEntry,
    EventLevel,
    HandGroupProfile,
    HandInputFrame,
    HandTelemetry,
    InputHealth,
    LoopTelemetry,
    OneEuroConfig,
    Pose,
    RetentionPolicy,
    ServoTelemetry,
    SessionConfig,
    SessionPhase,
    SessionSnapshot,
    TeleopCommand,
    TriggerEvent,
    generate_traceparent,
    validate_traceparent,
)
from stator_teleop.inputs.base import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.mapping import (
    HandRetargeter,
    IncrementalArmMapper,
    JointArmMapper,
    resolve_hand_retargeter,
)
from stator_teleop.session.control_bridge import (
    DEFAULT_HOLD_TIMEOUT_S,
    SessionControlBridge,
    utc_now_rfc3339,
)
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ControlSink,
    JsonlInputSidecar,
    LiveSidecarStream,
    is_transport_error,
)

logger = logging.getLogger(__name__)


def _normalize_action_sources(
    action_sources: Any,
) -> dict[str, Mapping[str, Any]] | None:
    if isinstance(action_sources, Mapping):
        normalized: dict[str, Mapping[str, Any]] = {}
        for key, value in action_sources.items():
            if isinstance(value, Mapping):
                normalized[str(key)] = value
        return normalized
    if isinstance(action_sources, Sequence) and not isinstance(
        action_sources, (str, bytes)
    ):
        normalized = {}
        for item in action_sources:
            if not isinstance(item, Mapping):
                continue
            name = item.get("group") or item.get("name")
            if isinstance(name, str) and name.strip():
                normalized[name.strip()] = item
        return normalized
    return None


def _entry_has_ros_action_topic(entry: Mapping[str, Any]) -> bool:
    if entry.get("needs_sidecar") is True:
        return False
    if entry.get("has_ros_action_topic") is True:
        return True
    for key in (
        "target_pose_topic",
        "command_topic",
        "action_topic",
        "joint_trajectory_topic",
    ):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return True
    topics = entry.get("action_topics")
    if isinstance(topics, Sequence) and not isinstance(topics, (str, bytes)):
        if any(isinstance(t, str) and t.strip() for t in topics):
            return True
    return False


def check_cartesian_action_sources(
    profile: EmbodimentProfile,
    *,
    sidecar_enabled: bool,
    action_sources: Any = None,
) -> list[str]:
    """Return preflight warnings when Cartesian arms risk unrecorded actions.

    When an arm group uses ``control_space == "cartesian"`` and teleop sidecar
    recording is disabled (or unavailable), verifies whether workcell
    ``action_sources`` declares a ROS action topic (``target_pose_topic`` or
    ``command_topic``). Returns human-readable warnings for each uncovered
    Cartesian arm group.
    """
    cartesian_groups = [
        arm.group for arm in profile.arms.values() if arm.control_space == "cartesian"
    ]
    if not cartesian_groups or sidecar_enabled:
        return []

    by_group = _normalize_action_sources(action_sources)
    warnings: list[str] = []
    for group in cartesian_groups:
        if by_group is None:
            warnings.append(
                f"Cartesian arm group {group!r} has sidecar recording disabled "
                "and workcell action_sources did not confirm a ROS "
                "target_pose_topic/command_topic; enable --sidecar-in-run-dir "
                "or --sidecar-dir to avoid missing Cartesian actions in Bronze."
            )
            continue
        entry = by_group.get(group)
        if entry is None:
            warnings.append(
                f"Cartesian arm group {group!r} has sidecar recording disabled "
                "and is missing from workcell action_sources; enable "
                "--sidecar-in-run-dir or --sidecar-dir or configure a ROS "
                "target_pose_topic/command_topic."
            )
            continue
        if not _entry_has_ros_action_topic(entry):
            warnings.append(
                f"Cartesian arm group {group!r} has sidecar recording disabled "
                "and workcell declares no ROS target_pose_topic/command_topic "
                "(Cartesian actions will not be captured in Bronze); enable "
                "--sidecar-in-run-dir or --sidecar-dir."
            )
    return warnings


def _trace_scope_cm(trace_id: str) -> AbstractContextManager[str]:
    try:
        from stator.core.tracing import trace_scope
    except ImportError:
        return nullcontext(trace_id)
    return trace_scope(trace_id)


def _normalize_marker_source(source: str | None) -> str:
    if not source:
        return "trigger"
    if source in ("usb_pedal", "pedal", "foot_pedal"):
        return "pedal"
    if source in ("keyboard", "kb"):
        return "keyboard"
    return source


def _side_label(sides: Sequence[ArmSide], *, explicit: ArmSide | None = None) -> str:
    if explicit is not None:
        return explicit
    unique = tuple(dict.fromkeys(sides))
    if len(unique) == 1:
        return unique[0]
    return "both"


def _sides_from_arm_tools(tool_names: Sequence[str]) -> tuple[ArmSide, ...]:
    sides: list[ArmSide] = []
    for name in tool_names:
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "arm" and parts[1] in ("left", "right"):
            side: ArmSide = "left" if parts[1] == "left" else "right"
            if side not in sides:
                sides.append(side)
    return tuple(sides)


def _is_run_dir_sentinel(sidecar_dir: Path | str | None) -> bool:
    return sidecar_dir is not None and str(sidecar_dir).strip() == "run_dir"


def _is_local_writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK)


def _sink_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


@dataclass(frozen=True, slots=True)
class _ConnectResult:
    ok: bool
    generation: int
    lease_epoch: int = 0
    tools: tuple[str, ...] = ()
    error: str | None = None
    resolved_profile: EmbodimentProfile | None = None
    created_arm_input: ArmInputAdapter | None = None


@dataclass(frozen=True, slots=True)
class _ToolCallOutcome:
    tool_name: str
    ok: bool
    detail: str
    transport_error: Exception | None = None


@dataclass(frozen=True, slots=True)
class _ToolActionResult:
    action: str
    outcomes: tuple[_ToolCallOutcome, ...]


@dataclass
class SessionStats:
    """Mutable runtime counters and recording summaries for a TeleopSession."""

    ticks: int = 0
    commands_sent: int = 0
    episodes_started: int = 0
    episodes_completed: int = 0
    episodes_discarded: int = 0
    takeovers: int = 0
    lease_epoch: int = 0
    trace_id: str = ""
    recording_runs: list[dict[str, Any]] = field(default_factory=list)
    actual_hz: float = 0.0
    step_ms_avg: float = 0.0
    step_ms_max: float = 0.0
    overrun_count: int = 0
    servo_frames_sent: int = 0
    servo_rejected: int = 0
    servo_avg_rtt_ms: float = 0.0
    servo_p99_rtt_ms: float = 0.0
    servo_max_gap_ms: float = 0.0


class TeleopSession:
    """Layer 4 teleoperation session state machine over a ControlSink."""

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
        self._explicit_hand_retargeter: HandRetargeter | None = hand_retargeter
        self._explicit_hand_retargeters: dict[ArmSide, HandRetargeter] = {}
        if hand_retargeters is not None:
            for side, retargeter in hand_retargeters.items():
                if side not in ("left", "right"):
                    raise ValueError(f"Invalid hand_retargeters side: {side!r}")
                self._explicit_hand_retargeters[side] = retargeter
        self._hand_retargeters: dict[tuple[ArmSide, type], HandRetargeter] = {}

        self._arm_mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
        self.grip_released: dict[ArmSide, bool] = {}
        self._clutch_override: dict[ArmSide, bool] = {}
        self._hand_retarget_drops: dict[ArmSide, int] = {}
        self._hand_active: dict[ArmSide, bool] = {}
        self._init_profile_state()

        self._global_pedal_clutched: bool = False
        self._hands_independent: bool = bool(config.start_clutched)
        self._hands_clutched: bool = bool(config.start_clutched)
        self._hand_only_disengaged: bool = bool(config.start_clutched)

        self.phase: SessionPhase = "idle"
        self.recording_active: bool = False
        self.active_run_id: str | None = None
        self.active_episode_uuid: str | None = None
        self.active_traceparent: str | None = None
        self.sidecar: JsonlInputSidecar | None = None
        self._sidecar_lock = threading.RLock()
        self._live_sidecar: LiveSidecarStream | None = None
        self._active_sidecar_manifest_path: str | None = None
        self._active_sidecar_origin: str | None = None
        self._clear_start_sidecar_path: bool = False
        self._sidecar_staging_dir: Path | None = None
        self._sidecar_stream_enabled: bool = False
        self._attached_run_id: str | None = None
        self._attached_episode_uuid: str | None = None
        self._auto_followed_run_id: str | None = None
        self._attached_seen_active: bool = False
        self._teleop_starting_recording: bool = False
        self._completed_sidecar_runs: deque[str] = deque(maxlen=128)
        self._sidecar_uploads: list[dict[str, Any]] = []
        self._interrupted_run_id: str | None = None
        self.stats = SessionStats()
        self._closed: bool = False

        self._acq_watch_lock = threading.Lock()
        self._acq_watch_stop: threading.Event | None = None
        self._acq_watch_stream: Any | None = None
        self._acq_watch_thread: threading.Thread | None = None
        self._acq_watch_generation: int = 0

        self._hold_lock = threading.Lock()
        self._hold_confirmed_event = threading.Event()
        self._hold_requested: bool = False
        self._held: bool = False
        self._hold_applied: bool = False
        self._hold_reason: str | None = None
        self._hold_request_id: str | None = None
        self._motion_stopped: bool = True
        self._hold_updated_at: str = utc_now_rfc3339()
        self._hold_confirmed_at: str | None = None
        self._control_bridge: SessionControlBridge | None = None

        self._telemetry_lock = threading.Lock()
        self._worker_lock = threading.Lock()
        self._sink_lifecycle_lock = threading.Lock()
        self._connection_state: ConnectionState = "disconnected"
        self._connection_error: str | None = None
        self._next_retry_at: float | None = None
        self._next_retry_mono: float | None = None
        self._has_connected_once: bool = False
        self._available_tools: tuple[str, ...] = ()
        self._free_drive_active: bool = False
        self._pending_action: str | None = None
        self._connect_generation: int = 0
        self._connect_in_flight: bool = False
        self._connect_thread: threading.Thread | None = None
        self._connect_result: _ConnectResult | None = None
        self._disconnect_thread: threading.Thread | None = None
        self._tool_in_flight: bool = False
        self._tool_thread: threading.Thread | None = None
        self._tool_result: _ToolActionResult | None = None
        self._marker_cond = threading.Condition()
        self._marker_queue: deque[
            tuple[str, dict[str, Any], str, str | None] | None
        ] = deque()
        self._marker_in_flight: int = 0
        self._marker_thread: threading.Thread | None = None
        self._marker_stopped: bool = False
        self._marker_max_queue: int = 256

        self._events: deque[EventEntry] = deque(maxlen=50)
        self._step_ms_sum: float = 0.0
        self._step_ms_count: int = 0
        self._step_ms_max: float = 0.0
        self._overrun_count: int = 0
        self._step_stamps: deque[float] = deque(maxlen=60)
        self._recording_started_monotonic_s: float | None = None
        self._hand_last_positions: dict[ArmSide, tuple[float, ...]] = {}
        self._last_sidecar_arm_stamp: dict[ArmSide, float] = {}
        self._stop_event = threading.Event()
        self._shutdown_signal: int | None = None

    def _build_profile_state(
        self,
        profile: EmbodimentProfile,
        config: SessionConfig,
        arm_input: ArmInputAdapter | None,
    ) -> tuple[
        dict[ArmSide, IncrementalArmMapper | JointArmMapper],
        dict[ArmSide, bool],
        dict[ArmSide, bool],
        dict[ArmSide, int],
        dict[ArmSide, bool],
    ]:
        mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
        side_sens = getattr(arm_input, "side_joint_sensitivity", None)
        side_max_delta = getattr(arm_input, "side_max_relative_delta", None)
        side_max_vel = getattr(arm_input, "side_max_target_velocity", None)
        side_filter_cutoff = getattr(arm_input, "side_filter_min_cutoff", None)
        for side, arm_prof in profile.arms.items():
            if arm_prof.control_space == "joint":
                dof = len(arm_prof.joint_names)
                if dof <= 0:
                    raise ValueError(
                        f"Joint-space arm profile {arm_prof.group!r} must declare joint_names"
                    )
                side_joint_cfg = config.joint_arm_mapping_overrides.get(
                    side, config.joint_arm_mapping
                )
                if side not in config.joint_arm_mapping_overrides:
                    sens = (
                        side_joint_cfg.joint_sensitivity
                        if side_joint_cfg.joint_sensitivity is not None
                        else (
                            side_sens.get(side)
                            if isinstance(side_sens, Mapping)
                            else None
                        )
                    )
                    max_delta = (
                        side_joint_cfg.max_relative_delta_rad
                        if side_joint_cfg.max_relative_delta_rad is not None
                        else (
                            side_max_delta.get(side)
                            if isinstance(side_max_delta, Mapping)
                            else None
                        )
                    )
                    max_vels = (
                        side_joint_cfg.max_target_velocities_rad_s
                        if side_joint_cfg.max_target_velocities_rad_s is not None
                        else (
                            side_max_vel.get(side)
                            if (
                                side_joint_cfg.max_target_velocity_rad_s <= 0.0
                                and isinstance(side_max_vel, Mapping)
                            )
                            else None
                        )
                    )
                    one_euro = side_joint_cfg.one_euro
                    if (
                        isinstance(side_filter_cutoff, Mapping)
                        and side in side_filter_cutoff
                    ):
                        cutoff = float(side_filter_cutoff[side])
                        one_euro = (
                            None
                            if cutoff <= 0.0
                            else OneEuroConfig(
                                min_cutoff=cutoff, beta=0.3, d_cutoff=1.0
                            )
                        )
                    if (
                        sens is not side_joint_cfg.joint_sensitivity
                        or max_delta is not side_joint_cfg.max_relative_delta_rad
                        or max_vels is not side_joint_cfg.max_target_velocities_rad_s
                        or one_euro != side_joint_cfg.one_euro
                    ):
                        side_joint_cfg = replace(
                            side_joint_cfg,
                            one_euro=one_euro,
                            joint_sensitivity=sens,
                            max_relative_delta_rad=max_delta,
                            max_target_velocities_rad_s=max_vels,
                        )
                mappers[side] = JointArmMapper(
                    side_joint_cfg,
                    dof=dof,
                    joint_limits=arm_prof.joint_limits,
                )
            else:
                mappers[side] = IncrementalArmMapper(
                    config.arm_mapping,
                    arm_prof.base_frame,
                )
        grip_released = {side: not config.start_clutched for side in profile.arms}
        clutch_override = {side: False for side in profile.arms}
        hand_retarget_drops = {side: 0 for side in profile.hands}
        hand_active = {side: False for side in profile.hands}
        return (
            mappers,
            grip_released,
            clutch_override,
            hand_retarget_drops,
            hand_active,
        )

    def _init_profile_state(self) -> None:
        (
            self._arm_mappers,
            self.grip_released,
            self._clutch_override,
            self._hand_retarget_drops,
            self._hand_active,
        ) = self._build_profile_state(self.profile, self.config, self._arm_input)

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
        ) = self._build_profile_state(resolved_profile, new_config, effective_arm_input)
        with self._telemetry_lock:
            self.config = new_config
            if arm_input is not None and self._arm_input is None:
                self._arm_input = arm_input
            self._hand_retargeters.clear()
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
        with self._hold_lock:
            return self._held

    @property
    def motion_stopped(self) -> bool:
        with self._hold_lock:
            if (
                self.phase in ("idle", "stopped")
                or self._connection_state != "connected"
            ):
                return True
            return self._motion_stopped

    @property
    def control_bridge(self) -> SessionControlBridge | None:
        return self._control_bridge

    @property
    def attached_run_id(self) -> str | None:
        with self._sidecar_lock:
            return self._attached_run_id

    @property
    def sidecar_uploads(self) -> tuple[dict[str, Any], ...]:
        with self._sidecar_lock:
            return tuple(dict(entry) for entry in self._sidecar_uploads)

    def _effective_recording_status(self) -> tuple[bool, str | None, str | None]:
        with self._sidecar_lock:
            if self.recording_active:
                return True, self.active_run_id, self.active_episode_uuid
            if self._attached_run_id is not None:
                return True, self._attached_run_id, self._attached_episode_uuid
            return False, None, None

    def _set_motion_stopped(self, stopped: bool) -> None:
        with self._hold_lock:
            if self._motion_stopped != stopped:
                self._motion_stopped = stopped
                self._hold_updated_at = utc_now_rfc3339()

    def control_status(self) -> dict[str, Any]:
        """Return thread-safe session control status for litchi.teleop.session_control.v1."""
        with self._hold_lock:
            held = self._held
            motion_stopped = (
                True
                if self.phase in ("idle", "stopped")
                or self._connection_state != "connected"
                else self._motion_stopped
            )
            updated_at = self._hold_updated_at
        rec_active, active_run_id, active_episode_uuid = (
            self._effective_recording_status()
        )
        return {
            "ok": True,
            "held": held,
            "motion_stopped": motion_stopped,
            "recording_active": rec_active,
            "active_run_id": active_run_id,
            "active_episode_uuid": active_episode_uuid,
            "updated_at": updated_at,
        }

    def request_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
        timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
    ) -> dict[str, Any]:
        """Request a confirmed PackML workflow pause and wait for step() acknowledgement.

        Safe to call from background HTTP handler threads; never blocks inside ``step()``.
        Idempotent when already held with motion stopped.
        """
        with self._hold_lock:
            if self._held and self._motion_stopped:
                confirmed_at = self._hold_confirmed_at or self._hold_updated_at
                eff_rec, eff_run_id, _ = self._effective_recording_status()
                return {
                    "ok": True,
                    "held": True,
                    "motion_stopped": True,
                    "confirmed_at": confirmed_at,
                    "recording_active": eff_rec,
                    "active_run_id": eff_run_id,
                }

            was_requested = self._hold_requested
            self._hold_requested = True
            self._hold_reason = reason
            self._hold_request_id = request_id
            if not was_requested:
                self._hold_confirmed_event.clear()

            needs_loop_ack = (
                self.phase == "running"
                and self._connection_state == "connected"
                and not self._closed
            )
            idle_or_stopped = self.phase in ("idle", "stopped") or self._closed
            if not needs_loop_ack:
                if idle_or_stopped:
                    self._clutch_all_locally()
                now_rfc = utc_now_rfc3339()
                self._held = True
                self._hold_applied = True
                self._motion_stopped = True
                self._hold_updated_at = now_rfc
                self._hold_confirmed_at = now_rfc
                self._hold_confirmed_event.set()
                rec_owned = self.recording_active
                eff_rec, eff_run_id, _ = self._effective_recording_status()
            else:
                now_rfc = ""
                rec_owned = False
                eff_rec = False
                eff_run_id = None

        if not needs_loop_ack:
            if rec_owned:
                marker_payload: dict[str, Any] = {"reason": reason or ""}
                if request_id is not None:
                    marker_payload["request_id"] = request_id
                self._emit_recording_marker("session_held", marker_payload)
            self._record_event(
                "WARN",
                "control",
                f"Session held ({reason or 'external_request'})",
            )
            return {
                "ok": True,
                "held": True,
                "motion_stopped": True,
                "confirmed_at": now_rfc,
                "recording_active": eff_rec,
                "active_run_id": eff_run_id,
            }

        confirmed = self._hold_confirmed_event.wait(timeout=max(0.0, float(timeout_s)))
        with self._hold_lock:
            if confirmed and self._held and self._motion_stopped:
                confirmed_at = self._hold_confirmed_at or self._hold_updated_at
                eff_rec, eff_run_id, _ = self._effective_recording_status()
                return {
                    "ok": True,
                    "held": True,
                    "motion_stopped": True,
                    "confirmed_at": confirmed_at,
                    "recording_active": eff_rec,
                    "active_run_id": eff_run_id,
                }
            return {
                "ok": False,
                "held": False,
                "motion_stopped": False,
                "error": (
                    f"timed out after {timeout_s:.3g}s waiting for teleop "
                    "control loop to confirm hold"
                ),
            }

    def request_resume(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Clear a PackML workflow hold while keeping clutches disengaged until re-engaged."""
        with self._hold_lock:
            was_held = self._held or self._hold_requested
            self._hold_requested = False
            self._held = False
            self._hold_applied = False
            self._hold_reason = None
            self._hold_request_id = None
            self._hold_confirmed_event.clear()
            now_rfc = utc_now_rfc3339()
            self._hold_updated_at = now_rfc
            rec_owned = self.recording_active
            eff_rec, eff_run_id, _ = self._effective_recording_status()

        if was_held:
            if rec_owned:
                marker_payload: dict[str, Any] = {"reason": reason or ""}
                if request_id is not None:
                    marker_payload["request_id"] = request_id
                self._emit_recording_marker("session_resumed", marker_payload)
            self._record_event(
                "INFO",
                "control",
                f"Session resumed ({reason or 'external_request'}) — re-engage clutch to move",
            )

        return {
            "ok": True,
            "held": False,
            "confirmed_at": now_rfc,
            "recording_active": eff_rec,
            "active_run_id": eff_run_id,
        }

    def _apply_hold_in_step(self, tick_s: float) -> None:
        """Apply a pending hold request on the control-loop thread without blocking."""
        with self._hold_lock:
            if self._hold_applied:
                self._held = True
                self._motion_stopped = True
                self._hold_confirmed_event.set()
                return
            reason = self._hold_reason
            request_id = self._hold_request_id
            was_motion_stopped = self._motion_stopped

        was_active = (
            (not was_motion_stopped)
            or self.clutch_engaged
            or any(self._hand_active.values())
        )
        self._clutch_all_locally()
        with self._telemetry_lock:
            self._hand_active = {side: False for side in self.profile.hands}

        if was_active and self._connection_state == "connected":
            stop_groups = self._active_groups()
            try:
                self.sink.stop("controlled_stop", groups=stop_groups or None)
            except Exception as exc:
                self._handle_sink_error(exc, tick_s=tick_s, context="hold_stop")

        if self.recording_active:
            marker_payload: dict[str, Any] = {"reason": reason or ""}
            if request_id is not None:
                marker_payload["request_id"] = request_id
            self._emit_recording_marker("session_held", marker_payload)

        self._record_event(
            "WARN",
            "control",
            f"Session held ({reason or 'external_request'})",
        )

        with self._hold_lock:
            if self._hold_requested:
                now_rfc = utc_now_rfc3339()
                self._held = True
                self._hold_applied = True
                self._motion_stopped = True
                self._hold_updated_at = now_rfc
                self._hold_confirmed_at = now_rfc
                self._hold_confirmed_event.set()

    def _sink_list_tools(self) -> tuple[str, ...]:
        list_fn = getattr(self.sink, "list_tools", None)
        if not callable(list_fn):
            return ()
        try:
            tools = list_fn()
        except Exception:
            return ()
        return tuple(str(t) for t in tools)

    def _sink_call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        call_fn = getattr(self.sink, "call_tool", None)
        if not callable(call_fn):
            raise RuntimeError(f"ControlSink does not support call_tool({name!r})")
        result = call_fn(name, dict(payload) if payload is not None else {})
        return dict(result) if isinstance(result, Mapping) else {}

    def _sink_disconnect(self) -> None:
        disconnect_fn = getattr(self.sink, "disconnect", None)
        if callable(disconnect_fn):
            try:
                disconnect_fn()
            except Exception:
                pass
            return
        try:
            self.sink.close()
        except Exception:
            pass

    def _sink_lease_error(self) -> Exception | None:
        err = getattr(self.sink, "lease_error", None)
        return err if isinstance(err, Exception) else None

    def _sink_time_sync_metadata(self) -> dict[str, Any] | None:
        fn = getattr(self.sink, "time_sync_metadata", None)
        if not callable(fn):
            return None
        try:
            raw = fn()
        except Exception:
            return None
        if not isinstance(raw, Mapping) or not raw:
            return None
        return dict(raw)

    def _resolve_episode_traceparent(self, explicit: str | None = None) -> str:
        if explicit is not None:
            return validate_traceparent(explicit)
        if self.config.recording.traceparent is not None:
            return validate_traceparent(self.config.recording.traceparent)
        return generate_traceparent()

    def _sink_mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        fn = self.sink.mark_recording
        if expected_run_id is not None and _sink_accepts_kwarg(fn, "expected_run_id"):
            return fn(kind, payload, expected_run_id=expected_run_id)
        return fn(kind, payload)

    def _sink_stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any]:
        fn = self.sink.stop_recording
        kwargs: dict[str, Any] = {
            "outcome": outcome,
            "outcome_reason": outcome_reason,
            "metadata_update": metadata_update,
        }
        if tags_update is not None:
            kwargs["tags_update"] = tags_update
        optional_fields: dict[str, Any] = {
            "expected_run_id": expected_run_id,
            "episode_kind": episode_kind,
            "contains_recovery": contains_recovery,
            "failure_mode": failure_mode,
            "retention_policy": retention_policy,
            "assignment_id": assignment_id,
        }
        for key, value in optional_fields.items():
            if value is not None and _sink_accepts_kwarg(fn, key):
                kwargs[key] = value
        return fn(**kwargs)

    def _sink_acquire_body_lease(
        self,
        *,
        mode: str,
        stop_on_takeover: bool,
    ) -> int:
        fn = self.sink.acquire_lease
        if _sink_accepts_kwarg(fn, "resource"):
            return fn(
                resource="body",
                mode=mode,  # type: ignore[arg-type]
                stop_on_takeover=stop_on_takeover,
            )
        return fn(
            mode=mode,  # type: ignore[arg-type]
            stop_on_takeover=stop_on_takeover,
        )

    def _sink_supports_upload_sidecar(self) -> bool:
        return callable(getattr(self.sink, "upload_sidecar", None))

    def _sink_supports_live_sidecar(self) -> bool:
        supports_attr = getattr(self.sink, "supports_live_sidecar", None)
        if supports_attr is not None:
            return bool(supports_attr)
        return callable(getattr(self.sink, "stream_sidecar", None))

    def _sink_sidecar_producer_id(self) -> str:
        raw = getattr(self.sink, "sidecar_producer_id", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return self.config.client_id or "stator_teleop"

    def _sink_stream_sidecar(
        self,
        chunks: Any,
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> dict[str, Any]:
        stream_fn = getattr(self.sink, "stream_sidecar", None)
        if not callable(stream_fn):
            raise RuntimeError("ControlSink does not support stream_sidecar()")
        kwargs: dict[str, Any] = {}
        if live and _sink_accepts_kwarg(stream_fn, "live"):
            kwargs["live"] = True
        if on_cancel_handle is not None and _sink_accepts_kwarg(
            stream_fn, "on_cancel_handle"
        ):
            kwargs["on_cancel_handle"] = on_cancel_handle
        res = stream_fn(chunks, **kwargs)
        return dict(res) if isinstance(res, Mapping) else {}

    def _should_stream_live_sidecar(self) -> bool:
        return (
            self.config.recording.stream_sidecar
            and self._sink_supports_live_sidecar()
            and (
                self.config.recording.sidecar_dir is not None
                or self.config.recording.sidecar_in_run_dir
            )
        )

    def _build_sidecar_metadata(
        self,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        episode_traceparent = self._resolve_episode_traceparent(traceparent)
        input_devices: dict[str, Any] = {
            "arm": self._arm_input.name if self._arm_input is not None else None,
            "hand": self._hand_input.name if self._hand_input is not None else None,
            "triggers": [trigger.name for trigger in self._triggers],
        }
        metadata: dict[str, Any] = {
            **self.config.recording.metadata,
            **(dict(extra_metadata) if extra_metadata is not None else {}),
            "profile": self.profile.name,
            "trace_id": self._ensure_trace_id(),
            "traceparent": episode_traceparent,
            "input_devices": input_devices,
            "hand_retargeters": self._hand_retargeter_metadata(),
        }
        time_sync_meta = self._sink_time_sync_metadata()
        if time_sync_meta is not None:
            metadata.update(time_sync_meta)
        return metadata, episode_traceparent

    def _open_live_sidecar_for_run(
        self,
        run_id: str,
        *,
        local_path: Path | None,
        metadata: Mapping[str, Any],
        episode_uuid: str | None = None,
    ) -> tuple[JsonlInputSidecar, LiveSidecarStream]:
        live_ref: list[LiveSidecarStream] = []

        def _stream_live(chunks: Any) -> dict[str, Any]:
            cancel_cb = live_ref[0].set_cancel_callback if live_ref else None
            return self._sink_stream_sidecar(
                chunks,
                live=True,
                on_cancel_handle=cancel_cb,
            )

        live_stream = LiveSidecarStream(
            stream_fn=_stream_live,
            run_id=run_id,
            producer_id=self._sink_sidecar_producer_id(),
            stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        )
        live_ref.append(live_stream)
        live_stream.start()
        try:
            sidecar = JsonlInputSidecar(
                local_path,
                run_id=run_id,
                metadata=metadata,
                episode_uuid=episode_uuid,
                on_line=live_stream.enqueue,
            )
        except Exception:
            live_stream.abort()
            raise
        return sidecar, live_stream

    def _start_acquisition_watcher(self) -> None:
        if self._closed or self._connection_state != "connected":
            return
        if not self._should_stream_live_sidecar():
            return
        with self._acq_watch_lock:
            if self._acq_watch_thread is not None and self._acq_watch_thread.is_alive():
                return
            self._acq_watch_generation += 1
            generation = self._acq_watch_generation
            stop_event = threading.Event()
            self._acq_watch_stop = stop_event
            thread = threading.Thread(
                target=self._acquisition_watcher_loop,
                args=(generation, stop_event),
                name="teleop-acq-watcher",
                daemon=True,
            )
            self._acq_watch_thread = thread
        thread.start()

    def _stop_acquisition_watcher(self, *, join_timeout_s: float = 0.0) -> None:
        with self._acq_watch_lock:
            self._acq_watch_generation += 1
            stop_event = self._acq_watch_stop
            self._acq_watch_stop = None
            if stop_event is not None:
                stop_event.set()
            stream = self._acq_watch_stream
            self._acq_watch_stream = None
            thread = self._acq_watch_thread
            self._acq_watch_thread = None
        if stream is not None:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if (
            join_timeout_s > 0.0
            and thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=float(join_timeout_s))

    def _acquisition_watcher_loop(
        self, generation: int, stop_event: threading.Event
    ) -> None:
        try:
            while not stop_event.is_set() and not self._closed:
                with self._acq_watch_lock:
                    if generation != self._acq_watch_generation:
                        return
                if self._connection_state != "connected":
                    return

                watch_fn = getattr(self.sink, "watch_acquisition", None)
                stream: Any = None
                if callable(watch_fn):
                    try:
                        stream = watch_fn()
                    except Exception as exc:
                        if not stop_event.is_set() and not self._closed:
                            logger.debug("watch_acquisition() failed: %s", exc)
                        stream = None

                if stream is not None:
                    with self._acq_watch_lock:
                        if (
                            generation != self._acq_watch_generation
                            or stop_event.is_set()
                        ):
                            close_fn = getattr(stream, "close", None)
                            if callable(close_fn):
                                try:
                                    close_fn()
                                except Exception:
                                    pass
                            return
                        self._acq_watch_stream = stream
                    try:
                        for event in stream:
                            if stop_event.is_set() or self._closed:
                                return
                            with self._acq_watch_lock:
                                if generation != self._acq_watch_generation:
                                    return
                            if isinstance(event, AcquisitionStateEvent):
                                self._handle_acquisition_event(event)
                    except Exception as exc:
                        if not stop_event.is_set() and not self._closed:
                            logger.debug("Acquisition watcher stream ended: %s", exc)
                    finally:
                        with self._acq_watch_lock:
                            if self._acq_watch_stream is stream:
                                self._acq_watch_stream = None
                        close_fn = getattr(stream, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                    if stop_event.wait(0.1):
                        return
                    continue

                # Polling fallback for minimal mock sinks that support stream_sidecar
                # without StreamState watch_acquisition().
                status_fn = getattr(self.sink, "status_recording", None)
                if not callable(status_fn):
                    return
                try:
                    status = self._sink_status_recording()
                except Exception:
                    status = None
                if isinstance(status, Mapping):
                    raw_state = (
                        str(status.get("state") or status.get("status") or "idle")
                        .strip()
                        .lower()
                    )
                    raw_run_id = status.get("active_run_id") or status.get("run_id")
                    run_id = (
                        str(raw_run_id).strip()
                        if isinstance(raw_run_id, str) and raw_run_id.strip()
                        else None
                    )
                    raw_uuid = status.get("episode_uuid")
                    ep_uuid = (
                        str(raw_uuid).strip()
                        if isinstance(raw_uuid, str) and raw_uuid.strip()
                        else None
                    )
                    self._handle_acquisition_event(
                        AcquisitionStateEvent(
                            run_id=run_id,
                            state=raw_state,
                            episode_uuid=ep_uuid,
                        )
                    )
                if stop_event.wait(0.025):
                    return
        finally:
            current = threading.current_thread()
            with self._acq_watch_lock:
                if self._acq_watch_thread is current:
                    self._acq_watch_thread = None
                if self._acq_watch_stop is stop_event:
                    self._acq_watch_stop = None

    def _handle_acquisition_event(self, event: AcquisitionStateEvent) -> None:
        state = event.state
        if state == "recording" and event.run_id:
            self._on_external_acquisition_recording(event.run_id, event.episode_uuid)
        elif state == "finalizing":
            self._on_external_acquisition_finalizing(event.run_id)
        elif state in ("canceled", "failed", "complete", "idle"):
            self._on_external_acquisition_ended(event.run_id, state)

    def _on_external_acquisition_recording(
        self, run_id: str, episode_uuid: str | None
    ) -> None:
        old_sidecar: JsonlInputSidecar | None = None
        old_live: LiveSidecarStream | None = None
        old_staging: Path | None = None
        old_run_id: str | None = None

        with self._sidecar_lock:
            if self._closed or self.recording_active or self._teleop_starting_recording:
                return
            if run_id in self._completed_sidecar_runs:
                return
            if self._attached_run_id == run_id and self.sidecar is not None:
                self._attached_seen_active = True
                if episode_uuid and not self._attached_episode_uuid:
                    self._attached_episode_uuid = episode_uuid
                return
            if self._attached_run_id is not None and self._attached_run_id != run_id:
                old_sidecar = self.sidecar
                old_live = self._live_sidecar
                old_staging = self._sidecar_staging_dir
                old_run_id = self._attached_run_id
                self.sidecar = None
                self._live_sidecar = None
                self._sidecar_staging_dir = None
                self._attached_run_id = None
                self._attached_episode_uuid = None
                self._auto_followed_run_id = None
                self._attached_seen_active = False
                self._completed_sidecar_runs.append(old_run_id)

        if old_sidecar is not None or old_live is not None:
            self._finalize_detached_sidecar(
                old_run_id or "",
                old_sidecar,
                old_live,
                old_staging,
                abort=False,
            )

        if self._closed or self._connection_state != "connected":
            return

        sidecar_dir = self.config.recording.sidecar_dir
        local_path: Path | None = None
        if sidecar_dir is not None and not _is_run_dir_sentinel(sidecar_dir):
            local_path = (Path(sidecar_dir) / f"{run_id}.jsonl").resolve()

        sidecar_metadata, _ = self._build_sidecar_metadata()
        try:
            new_sidecar, new_live = self._open_live_sidecar_for_run(
                run_id,
                local_path=local_path,
                metadata=sidecar_metadata,
                episode_uuid=episode_uuid,
            )
        except Exception as exc:
            logger.warning(
                "Auto-follow live sidecar open failed for %s: %s", run_id, exc
            )
            self._record_event(
                "WARN",
                "sidecar",
                f"Auto-follow sidecar open failed for {run_id}: {exc}",
            )
            return

        installed = False
        with self._sidecar_lock:
            if (
                not self._closed
                and not self.recording_active
                and not self._teleop_starting_recording
                and self._attached_run_id is None
                and run_id not in self._completed_sidecar_runs
            ):
                self.sidecar = new_sidecar
                self._live_sidecar = new_live
                self._sidecar_staging_dir = None
                self._last_sidecar_arm_stamp.clear()
                self._attached_run_id = run_id
                self._attached_episode_uuid = episode_uuid
                self._auto_followed_run_id = run_id
                self._attached_seen_active = True
                installed = True

        if not installed:
            try:
                new_sidecar.close()
            except Exception:
                pass
            new_live.abort(join_timeout_s=0.5)
            return

        self._record_event(
            "INFO",
            "sidecar",
            f"Auto-attached live sidecar to external recording run: {run_id}",
        )
        logger.info("Auto-attached live sidecar to external run %s", run_id)

    def _on_external_acquisition_finalizing(self, run_id: str | None) -> None:
        with self._sidecar_lock:
            if self.recording_active or self._attached_run_id is None:
                return
            if run_id is not None and run_id != self._attached_run_id:
                return
            target_run_id = self._attached_run_id
            sidecar = self.sidecar
            live_stream = self._live_sidecar
            staging_dir = self._sidecar_staging_dir
            self.sidecar = None
            self._live_sidecar = None
            self._sidecar_staging_dir = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._auto_followed_run_id = None
            self._attached_seen_active = False
            self._completed_sidecar_runs.append(target_run_id)

        self._finalize_detached_sidecar(
            target_run_id, sidecar, live_stream, staging_dir, abort=False
        )

    def _on_external_acquisition_ended(self, run_id: str | None, state: str) -> None:
        with self._sidecar_lock:
            if self.recording_active or self._attached_run_id is None:
                return
            target_run_id = self._attached_run_id
            matches = (run_id is not None and run_id == target_run_id) or (
                self._attached_seen_active
                and (run_id is None or run_id != target_run_id)
            )
            if not matches:
                return
            sidecar = self.sidecar
            live_stream = self._live_sidecar
            staging_dir = self._sidecar_staging_dir
            self.sidecar = None
            self._live_sidecar = None
            self._sidecar_staging_dir = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._auto_followed_run_id = None
            self._attached_seen_active = False
            self._completed_sidecar_runs.append(target_run_id)

        self._finalize_detached_sidecar(
            target_run_id,
            sidecar,
            live_stream,
            staging_dir,
            abort=True,
            end_state=state,
        )

    def _finalize_detached_sidecar(
        self,
        run_id: str,
        sidecar: JsonlInputSidecar | None,
        live_stream: LiveSidecarStream | None,
        staging_dir: Path | None,
        *,
        abort: bool,
        end_state: str = "finalizing",
    ) -> dict[str, Any] | None:
        upload_res: dict[str, Any] | None = None
        try:
            if sidecar is not None:
                try:
                    sidecar.close()
                except Exception:
                    pass
            if live_stream is not None:
                if abort:
                    live_stream.abort(join_timeout_s=1.0)
                    self._record_event(
                        "INFO",
                        "sidecar",
                        f"Closed live sidecar for {run_id} (remote state={end_state})",
                    )
                else:
                    try:
                        upload_res = live_stream.finish(timeout_s=10.0)
                        with self._sidecar_lock:
                            self._sidecar_uploads.append(dict(upload_res))
                        self._record_event(
                            "INFO",
                            "sidecar",
                            f"Finalized live sidecar for {run_id} "
                            f"({upload_res.get('bytes_written', 0)} bytes)",
                        )
                        logger.info(
                            "Finalized live sidecar for %s (%d bytes, sha256=%s)",
                            run_id,
                            int(upload_res.get("bytes_written", 0)),
                            upload_res.get("sha256_hex", ""),
                        )
                    except Exception as exc:
                        logger.warning(
                            "Failed finalizing live sidecar for %s: %s", run_id, exc
                        )
                        self._record_event(
                            "WARN",
                            "sidecar",
                            f"Failed finalizing live sidecar for {run_id}: {exc}",
                        )
        finally:
            self._cleanup_sidecar_staging_dir(staging_dir)
        return upload_res

    def _sink_upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ) -> dict[str, Any]:
        upload_fn = getattr(self.sink, "upload_sidecar", None)
        if not callable(upload_fn):
            raise RuntimeError("ControlSink does not support upload_sidecar()")
        res = upload_fn(
            run_id=run_id,
            payload=payload,
            stream_name=stream_name,
        )
        return dict(res) if isinstance(res, Mapping) else {}

    def _sink_cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        cancel_fn = getattr(self.sink, "cancel_recording", None)
        if callable(cancel_fn):
            res = cancel_fn(expected_run_id=expected_run_id, reason=reason)
            return dict(res) if isinstance(res, Mapping) else {}
        return self._sink_stop_recording(
            outcome="aborted",
            outcome_reason=reason,
            expected_run_id=expected_run_id,
        )

    def _cleanup_sidecar_staging_dir(self, staging_dir: Path | None = None) -> None:
        target = self._sidecar_staging_dir if staging_dir is None else staging_dir
        if staging_dir is None or staging_dir == self._sidecar_staging_dir:
            self._sidecar_staging_dir = None
        if target is not None:
            shutil.rmtree(target, ignore_errors=True)

    def _sink_status_recording(self) -> dict[str, Any] | None:
        status_fn = getattr(self.sink, "status_recording", None)
        if not callable(status_fn):
            return None
        result = status_fn()
        return dict(result) if isinstance(result, Mapping) else None

    def _cleanup_orphaned_recording(self, interrupted_run_id: str) -> None:
        try:
            status = self._sink_status_recording()
        except Exception as exc:
            logger.warning(
                "Reconnect acquisition status check failed for %s: %s",
                interrupted_run_id,
                exc,
            )
            return
        if not status or not bool(status.get("recording")):
            return
        remote_run_id = status.get("active_run_id") or status.get("run_id")
        if remote_run_id != interrupted_run_id:
            return
        try:
            self._sink_stop_recording(
                outcome="aborted",
                outcome_reason="transport_disconnect",
                expected_run_id=interrupted_run_id,
            )
            self._record_event(
                "WARN",
                "recorder",
                f"Stopped orphaned remote recording {interrupted_run_id} after reconnect",
            )
            logger.warning(
                "Stopped orphaned remote recording %s after reconnect",
                interrupted_run_id,
            )
        except Exception as exc:
            logger.warning(
                "Failed to stop orphaned remote recording %s after reconnect: %s",
                interrupted_run_id,
                exc,
            )
            self._record_event(
                "WARN",
                "recorder",
                f"Failed to stop orphaned recording {interrupted_run_id}: {exc}",
            )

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
        self._hands_clutched = True
        self._hand_only_disengaged = True
        self._reset_hand_retargeters()

    def _close_local_adapters(self) -> None:
        for adapter in (self._arm_input, self._hand_input, *self._triggers):
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass

    def _launch_connect_worker(self) -> None:
        with self._worker_lock:
            if self._connect_in_flight or self._closed:
                return
            self._connect_in_flight = True
            self._connect_result = None
            generation = self._connect_generation
        with self._telemetry_lock:
            self._connection_state = "connecting"
            self._next_retry_at = None
            self._next_retry_mono = None
        if self.phase != "stopped":
            self.phase = "connecting"
            self._set_motion_stopped(True)
        trace_id = self._ensure_trace_id()
        thread = threading.Thread(
            target=self._connect_worker,
            args=(generation, trace_id),
            name="teleop-sink-connect",
            daemon=True,
        )
        with self._worker_lock:
            self._connect_thread = thread
        thread.start()

    def _connect_worker(self, generation: int, trace_id: str) -> None:
        result: _ConnectResult
        with _trace_scope_cm(trace_id):
            with self._sink_lifecycle_lock:
                if self._closed or generation != self._connect_generation:
                    with self._worker_lock:
                        self._connect_in_flight = False
                    return
                created_arm_input: ArmInputAdapter | None = None
                try:
                    self.sink.connect()
                    resolved_profile: EmbodimentProfile | None = None
                    if self._profile_auto:
                        describe_fn = getattr(self.sink, "describe_profile", None)
                        if not callable(describe_fn):
                            raise RuntimeError(
                                "ControlSink does not support dynamic Describe() (--profile auto)"
                            )
                        resolved_profile = describe_fn()
                        if resolved_profile is None:
                            raise RuntimeError(
                                "Workcell Describe() did not return an EmbodimentProfile"
                            )
                        if (
                            self._arm_input is None
                            and self._arm_input_factory is not None
                        ):
                            created_arm_input = self._arm_input_factory(
                                resolved_profile
                            )
                            if created_arm_input is not None:
                                created_arm_input.start()

                    epoch = self._sink_acquire_body_lease(
                        mode=self.config.acquire_mode,
                        stop_on_takeover=self.config.stop_on_takeover,
                    )
                    tools = self._sink_list_tools()
                    target_profile = (
                        resolved_profile
                        if resolved_profile is not None
                        else self.profile
                    )
                    has_arm = (
                        self._arm_input is not None or created_arm_input is not None
                    )
                    active_groups = (
                        *(target_profile.arm_groups() if has_arm else ()),
                        *(
                            target_profile.hand_groups()
                            if self._hand_input is not None
                            else ()
                        ),
                    )
                    if active_groups:
                        self.sink.start_servo(
                            active_groups, ttl_s=self.config.servo_ttl_s
                        )
                    if self._closed or generation != self._connect_generation:
                        if created_arm_input is not None:
                            try:
                                created_arm_input.close()
                            except Exception:
                                pass
                        self._sink_disconnect()
                        with self._worker_lock:
                            self._connect_in_flight = False
                        return
                    result = _ConnectResult(
                        ok=True,
                        generation=generation,
                        lease_epoch=epoch,
                        tools=tools,
                        error=None,
                        resolved_profile=resolved_profile,
                        created_arm_input=created_arm_input,
                    )
                except Exception as exc:
                    if created_arm_input is not None:
                        try:
                            created_arm_input.close()
                        except Exception:
                            pass
                    self._sink_disconnect()
                    result = _ConnectResult(
                        ok=False,
                        generation=generation,
                        error=f"{type(exc).__name__}: {exc}",
                    )
        with self._worker_lock:
            self._connect_in_flight = False
            if generation == self._connect_generation and not self._closed:
                self._connect_result = result
            elif result.created_arm_input is not None:
                try:
                    result.created_arm_input.close()
                except Exception:
                    pass

    def _launch_disconnect_worker(self) -> None:
        def _run_disconnect() -> None:
            with self._sink_lifecycle_lock:
                self._sink_disconnect()

        thread = threading.Thread(
            target=_run_disconnect,
            name="teleop-sink-disconnect",
            daemon=True,
        )
        with self._worker_lock:
            self._disconnect_thread = thread
        thread.start()

    def _drain_connect_result(self, tick_s: float) -> None:
        with self._worker_lock:
            result = self._connect_result
            self._connect_result = None
        if result is None or result.generation != self._connect_generation:
            if result is not None and result.created_arm_input is not None:
                try:
                    result.created_arm_input.close()
                except Exception:
                    pass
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
            if was_reconnect or self.config.start_clutched or self._hold_requested:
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
            if was_reconnect and self._interrupted_run_id is not None:
                orphaned_run_id = self._interrupted_run_id
                self._interrupted_run_id = None
                self._cleanup_orphaned_recording(orphaned_run_id)
            if (
                not was_reconnect
                and self.config.recording.enabled
                and not self.recording_active
            ):
                try:
                    self.start_episode(run_id=self.config.recording.run_id)
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=tick_s, context="start_episode", clutch_arms=False
                    )
            elif (
                not was_reconnect
                and not self.config.recording.enabled
                and self.config.recording.attach_run_id
                and self._attached_run_id is None
                and not self.recording_active
            ):
                try:
                    self.attach_sidecar(self.config.recording.attach_run_id)
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=tick_s, context="attach_sidecar", clutch_arms=False
                    )
            self._start_acquisition_watcher()
            return

        retry_s = self.config.reconnect_interval_s
        with self._telemetry_lock:
            self._connection_state = "reconnecting"
            self._connection_error = result.error
            self._next_retry_at = tick_s + retry_s
            self._next_retry_mono = time.monotonic() + retry_s
        self.phase = "connecting"
        self._set_motion_stopped(True)
        self._record_event(
            "WARN",
            "connection",
            f"Server unreachable ({result.error}); retrying in {retry_s:.1f}s",
        )
        logger.warning(
            "Connect to %s failed (%s); retrying in %.1fs",
            self.config.target,
            result.error,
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
        with self._worker_lock:
            if self._tool_in_flight or self._closed:
                return
            self._tool_in_flight = True
            self._tool_result = None
        with self._telemetry_lock:
            self._pending_action = pending_label
        trace_id = self._ensure_trace_id()
        call_list = tuple((name, dict(payload)) for name, payload in calls)
        stop_groups = tuple(pre_stop_groups)
        thread = threading.Thread(
            target=self._tool_worker,
            args=(action, call_list, stop_groups, trace_id),
            name=f"teleop-tool-{action}",
            daemon=True,
        )
        with self._worker_lock:
            self._tool_thread = thread
        thread.start()

    def _tool_worker(
        self,
        action: str,
        calls: tuple[tuple[str, dict[str, Any]], ...],
        pre_stop_groups: tuple[str, ...],
        trace_id: str,
    ) -> None:
        outcomes: list[_ToolCallOutcome] = []
        with _trace_scope_cm(trace_id):
            if pre_stop_groups:
                try:
                    self.sink.stop("controlled_stop", groups=pre_stop_groups)
                except Exception as exc:
                    if is_transport_error(exc):
                        outcomes.append(
                            _ToolCallOutcome(
                                tool_name="stop",
                                ok=False,
                                detail=str(exc),
                                transport_error=exc,
                            )
                        )
                        with self._worker_lock:
                            self._tool_in_flight = False
                            if not self._closed:
                                self._tool_result = _ToolActionResult(
                                    action=action, outcomes=tuple(outcomes)
                                )
                        return
                    logger.warning(
                        "Best-effort stop before %s ignored non-transport error: %s",
                        action,
                        exc,
                    )

            for tool_name, payload in calls:
                if self._closed:
                    break
                try:
                    res = self._sink_call_tool(tool_name, payload)
                    msg = str(res.get("message") or "ok")
                    outcomes.append(
                        _ToolCallOutcome(tool_name=tool_name, ok=True, detail=msg)
                    )
                except Exception as exc:
                    outcomes.append(
                        _ToolCallOutcome(
                            tool_name=tool_name,
                            ok=False,
                            detail=str(exc),
                            transport_error=exc if is_transport_error(exc) else None,
                        )
                    )
                    if is_transport_error(exc):
                        break

        with self._worker_lock:
            self._tool_in_flight = False
            if not self._closed:
                self._tool_result = _ToolActionResult(
                    action=action, outcomes=tuple(outcomes)
                )

    def _drain_tool_result(self, tick_s: float) -> None:
        with self._worker_lock:
            result = self._tool_result
            self._tool_result = None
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
        action_sides = _sides_from_arm_tools([o.tool_name for o in result.outcomes])
        side_label = _side_label(action_sides)
        if result.action == "recover_arms":
            was_free_drive = self._free_drive_active
            if any_ok:
                with self._telemetry_lock:
                    self._free_drive_active = False
            self._emit_recording_marker(
                "arm_recovery_completed",
                {"side": side_label, "ok": all_ok},
            )
            if was_free_drive and any_ok:
                self._emit_recording_marker(
                    "free_drive_exited",
                    {"side": side_label, "ok": all_ok},
                )
        elif result.action == "teach_on":
            if any_ok:
                was_free_drive = self._free_drive_active
                with self._telemetry_lock:
                    self._free_drive_active = True
                if not was_free_drive:
                    self._emit_recording_marker(
                        "free_drive_entered",
                        {"side": side_label, "ok": all_ok},
                    )
                if all_ok:
                    self._record_event(
                        "INFO",
                        "teach",
                        "Teach mode (free-drive) ON — arms safe to move by hand; press 'g' to exit",
                    )
                else:
                    self._record_event(
                        "WARN",
                        "teach",
                        "Teach mode partially enabled; press 'g' to exit before engaging arms",
                    )
        elif result.action == "teach_off":
            if all_ok:
                was_free_drive = self._free_drive_active
                with self._telemetry_lock:
                    self._free_drive_active = False
                self._clutch_arms_locally()
                if was_free_drive:
                    self._emit_recording_marker(
                        "free_drive_exited",
                        {"side": side_label, "ok": True},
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

    def _handle_transport_drop(
        self, exc: Exception, tick_s: float, *, context: str
    ) -> None:
        if self._connection_state == "reconnecting" and self.phase == "connecting":
            return
        self._stop_acquisition_watcher(join_timeout_s=0.0)
        self._clutch_all_locally()
        with self._sidecar_lock:
            dropped_sidecar = self.sidecar
            dropped_live = self._live_sidecar
            dropped_staging = self._sidecar_staging_dir
            self.sidecar = None
            self._live_sidecar = None
            self._sidecar_staging_dir = None
            was_recording = self.recording_active
            was_attached = self._attached_run_id is not None
            interrupted_run_id = self.active_run_id
            if was_recording:
                self._active_sidecar_manifest_path = None
                self._active_sidecar_origin = None
                self._clear_start_sidecar_path = False
                self._sidecar_stream_enabled = False
                self._interrupted_run_id = interrupted_run_id
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
            if was_attached:
                self._attached_run_id = None
                self._attached_episode_uuid = None
                self._auto_followed_run_id = None
                self._attached_seen_active = False
        if was_recording:
            self._discard_queued_markers()
            with self._telemetry_lock:
                self._recording_started_monotonic_s = None
            self._record_event(
                "WARN",
                "recorder",
                "Recording interrupted by server disconnect; local sidecar closed",
            )
        if dropped_sidecar is not None:
            try:
                dropped_sidecar.close()
            except Exception:
                pass
        if dropped_live is not None:
            dropped_live.abort(join_timeout_s=0.0)
        if dropped_staging is not None:
            self._cleanup_sidecar_staging_dir(dropped_staging)

        retry_s = self.config.reconnect_interval_s
        err_text = f"{type(exc).__name__}: {exc}"
        with self._worker_lock:
            self._connect_generation += 1
            self._connect_result = None
        with self._telemetry_lock:
            self._connection_state = "reconnecting"
            self._connection_error = err_text
            self._next_retry_at = tick_s + retry_s
            self._next_retry_mono = time.monotonic() + retry_s
            self._free_drive_active = False
            self._pending_action = None
            self._hand_active = {side: False for side in self.profile.hands}
        self.phase = "connecting"
        self._set_motion_stopped(True)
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
        self._launch_disconnect_worker()

    def _handle_sink_error(
        self,
        exc: Exception,
        *,
        tick_s: float,
        context: str,
        sides: Sequence[ArmSide] | None = None,
        clutch_arms: bool = True,
    ) -> bool:
        """Handle a sink RPC exception without crashing the session.

        Returns True if the error caused a transport disconnect transition.
        """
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

    def _active_arm_groups(self) -> tuple[str, ...]:
        if self._arm_input is None:
            return ()
        return self.profile.arm_groups()

    def _active_hand_groups(self) -> tuple[str, ...]:
        if self._hand_input is None:
            return ()
        return self.profile.hand_groups()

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
        if not self.stats.trace_id:
            self.stats.trace_id = f"teleop-{uuid.uuid4().hex[:12]}"
        return self.stats.trace_id

    def _record_event(self, level: EventLevel, source: str, message: str) -> None:
        entry = EventEntry(
            timestamp_s=time.time(),
            level=level,
            source=source,
            message=message,
        )
        with self._telemetry_lock:
            self._events.append(entry)

    def _ensure_marker_worker_locked(self) -> None:
        if self._marker_thread is not None and self._marker_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._marker_worker,
            name="teleop-recorder-mark",
            daemon=True,
        )
        self._marker_thread = thread
        thread.start()

    def _marker_worker(self) -> None:
        while True:
            with self._marker_cond:
                while not self._marker_queue:
                    self._marker_cond.wait()
                item = self._marker_queue.popleft()
            if item is None:
                return
            kind, data, trace_id, expected_run_id = item
            try:
                with _trace_scope_cm(trace_id):
                    self._sink_mark_recording(
                        kind, data, expected_run_id=expected_run_id
                    )
            except Exception as exc:
                logger.warning("Failed to emit recording marker %r: %s", kind, exc)
                self._record_event(
                    "WARN",
                    "recorder",
                    f"Marker {kind} failed: {exc}",
                )
            finally:
                with self._marker_cond:
                    self._marker_in_flight = max(0, self._marker_in_flight - 1)
                    if self._marker_in_flight == 0:
                        self._marker_cond.notify_all()

    def _emit_recording_marker(
        self, kind: str, payload: Mapping[str, Any] | None = None
    ) -> None:
        if not self.recording_active or self._connection_state != "connected":
            return
        trace_id = self._ensure_trace_id()
        expected_run_id = self.active_run_id
        data = dict(payload or {})
        with self._marker_cond:
            if self._marker_stopped:
                return
            if len(self._marker_queue) >= self._marker_max_queue:
                logger.warning(
                    "Dropping recording marker %r: marker queue full (%d)",
                    kind,
                    self._marker_max_queue,
                )
                return
            self._ensure_marker_worker_locked()
            self._marker_queue.append((kind, data, trace_id, expected_run_id))
            self._marker_in_flight += 1
            self._marker_cond.notify_all()

    def _flush_markers(self, timeout_s: float = 1.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._marker_cond:
            while self._marker_in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._marker_cond.wait(timeout=remaining)
            return True

    def _discard_queued_markers(self) -> None:
        with self._marker_cond:
            dropped = 0
            kept: deque[tuple[str, dict[str, Any], str, str | None] | None] = deque()
            for item in self._marker_queue:
                if item is None:
                    kept.append(None)
                else:
                    dropped += 1
            self._marker_queue = kept
            if dropped:
                self._marker_in_flight = max(0, self._marker_in_flight - dropped)
                self._marker_cond.notify_all()

    def _stop_marker_worker(self, timeout_s: float = 0.5) -> None:
        with self._marker_cond:
            self._marker_stopped = True
            worker = self._marker_thread
            if worker is None:
                return
            self._marker_queue.append(None)
            self._marker_cond.notify_all()
        if worker.is_alive():
            worker.join(timeout=timeout_s)
        with self._marker_cond:
            if self._marker_thread is worker and not worker.is_alive():
                self._marker_thread = None

    def start(self) -> None:
        if self.phase in ("running", "connecting"):
            return
        self._closed = False
        with self._marker_cond:
            self._marker_stopped = False
        trace_id = self._ensure_trace_id()

        if self._arm_input is not None:
            self._arm_input.start()
        if self._hand_input is not None:
            self._hand_input.start()
        for trigger in self._triggers:
            trigger.start()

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
            self._set_motion_stopped(True)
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

        try:
            self.sink.connect()
            if self._profile_auto:
                describe_fn = getattr(self.sink, "describe_profile", None)
                if not callable(describe_fn):
                    raise RuntimeError(
                        "ControlSink does not support dynamic Describe() (--profile auto)"
                    )
                resolved_profile = describe_fn()
                if resolved_profile is None:
                    raise RuntimeError(
                        "Workcell Describe() did not return an EmbodimentProfile"
                    )
                created_arm_input: ArmInputAdapter | None = None
                if self._arm_input is None and self._arm_input_factory is not None:
                    created_arm_input = self._arm_input_factory(resolved_profile)
                    if created_arm_input is not None:
                        created_arm_input.start()
                self._bind_profile(resolved_profile, arm_input=created_arm_input)
            epoch = self._sink_acquire_body_lease(
                mode=self.config.acquire_mode,
                stop_on_takeover=self.config.stop_on_takeover,
            )
            self.stats.lease_epoch = epoch
            tools = self._sink_list_tools()

            active_groups = self._active_groups()
            if active_groups:
                self.sink.start_servo(active_groups, ttl_s=self.config.servo_ttl_s)
        except Exception:
            if self._control_bridge is not None:
                self._control_bridge.close()
                self._control_bridge = None
            self._close_local_adapters()
            raise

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

        if self.config.recording.enabled:
            self.start_episode(run_id=self.config.recording.run_id)
        elif self.config.recording.attach_run_id:
            self.attach_sidecar(self.config.recording.attach_run_id)
        self._start_acquisition_watcher()

    def _write_sidecar_trigger(self, event: TriggerEvent) -> None:
        with self._sidecar_lock:
            if self.sidecar is not None and not self.sidecar.closed:
                self.sidecar.write_trigger(event)

    def _engage_clutch(
        self, event: TriggerEvent, *, tick_s: float | None = None
    ) -> None:
        del tick_s
        sides = self._target_sides(event.side)
        transitioned = False
        if event.side is None:
            if not sides and (
                not self._global_pedal_clutched
                or (not self._hands_independent and self._hand_only_disengaged)
            ):
                transitioned = True
            self._global_pedal_clutched = True
            if not self._hands_independent:
                self._hand_only_disengaged = False
        for side in sides:
            mapper = self._arm_mappers[side]
            if not self._clutch_override[side] and mapper.state not in (
                "aligning",
                "engaged",
            ):
                transitioned = True
            self._clutch_override[side] = True
            if mapper.state != "engaged":
                mapper.begin_align()
        if transitioned:
            target = (
                "hand"
                if (
                    self._arm_input is None
                    and self._hand_input is not None
                    and not self._hands_independent
                )
                else "arm"
            )
            self._emit_recording_marker(
                "clutch_engaged",
                {
                    "side": _side_label(sides, explicit=event.side),
                    "target": target,
                    "source": _normalize_marker_source(event.source),
                },
            )

    def _release_clutch(
        self, event: TriggerEvent, *, tick_s: float | None = None
    ) -> None:
        now_s = event.stamp_s if tick_s is None else tick_s
        sides = self._target_sides(event.side)
        transitioned = False
        for side in sides:
            mapper = self._arm_mappers[side]
            if self._clutch_override[side] or mapper.state in ("aligning", "engaged"):
                transitioned = True
            self._clutch_override[side] = False
            self.grip_released[side] = False
            mapper.set_clutched()
        if event.side is None:
            if not sides and (
                self._global_pedal_clutched
                or (not self._hands_independent and not self._hand_only_disengaged)
            ):
                transitioned = True
            self._global_pedal_clutched = False
            if not self._hands_independent:
                self._hand_only_disengaged = True
        else:
            self._global_pedal_clutched = any(self._clutch_override.values())

        include_hands = not self._hands_independent
        stop_groups = self._groups_for_sides(
            None if event.side is None else (event.side,),
            include_hands=include_hands,
        )
        if stop_groups or include_hands:
            try:
                self.sink.stop("controlled_stop", groups=stop_groups or None)
            except Exception as exc:
                if self._handle_sink_error(
                    exc, tick_s=now_s, context="stop", sides=sides
                ):
                    return
        if include_hands:
            self._reset_hand_retargeters(None if event.side is None else (event.side,))

        if transitioned:
            target = (
                "hand"
                if (
                    self._arm_input is None
                    and self._hand_input is not None
                    and not self._hands_independent
                )
                else "arm"
            )
            self._emit_recording_marker(
                "clutch_paused",
                {
                    "side": _side_label(sides, explicit=event.side),
                    "target": target,
                    "source": _normalize_marker_source(event.source),
                },
            )

    def _handle_trigger(
        self, event: TriggerEvent, *, tick_s: float | None = None
    ) -> bool:
        """Process a single TriggerEvent. Returns False if the session stopped."""
        now_s = event.stamp_s if tick_s is None else tick_s
        kind = event.kind
        source = event.source or "trigger"

        if kind == "stop":
            self._write_sidecar_trigger(event)
            self._clutch_all_locally()
            if self._connection_state == "connected":
                try:
                    self.sink.stop(
                        "controlled_stop", groups=self._active_groups() or None
                    )
                except Exception as exc:
                    logger.warning("Ignoring stop RPC error during shutdown: %s", exc)
            self.phase = "stopped"
            self._record_event("INFO", source, "Trigger stop: stopping session")
            logger.info(
                "Trigger %s (source=%s): stopping session",
                kind,
                event.source,
            )
            return False

        if kind == "reconnect":
            self._write_sidecar_trigger(event)
            if self._connection_state == "connected":
                self._record_event("INFO", source, "Already connected to server")
            elif self._connect_in_flight:
                self._record_event("INFO", source, "Connect attempt already in flight")
            else:
                self._record_event(
                    "INFO", source, f"Reconnecting to {self.config.target} now"
                )
                self._launch_connect_worker()
            return True

        if self._connection_state != "connected":
            self._record_event(
                "WARN",
                source,
                f"Ignoring {kind}: server not connected (press 'x' to retry or 'q' to quit)",
            )
            return True

        if kind == "recover_arms":
            self._write_sidecar_trigger(event)
            if self._tool_in_flight:
                self._record_event(
                    "WARN",
                    source,
                    f"Action already in progress: {self._pending_action}",
                )
                return True
            self._clutch_arms_locally()
            recover_tools = self._matching_arm_tools("recover")
            if not recover_tools:
                self._record_event(
                    "WARN", source, "No arm.*.recover tools exposed by workcell"
                )
                return True
            self._record_event(
                "INFO",
                source,
                f"Recovering arms ({', '.join(recover_tools)})...",
            )
            self._emit_recording_marker(
                "arm_recovery_started",
                {
                    "side": _side_label(_sides_from_arm_tools(recover_tools)),
                    "source": _normalize_marker_source(source),
                },
            )
            self._launch_tool_worker(
                action="recover_arms",
                pending_label="RECOVERING",
                calls=[(name, {}) for name in recover_tools],
            )
            return True

        if kind == "teach_toggle":
            self._write_sidecar_trigger(event)
            if self._tool_in_flight:
                self._record_event(
                    "WARN",
                    source,
                    f"Action already in progress: {self._pending_action}",
                )
                return True
            fd_tools = self._matching_arm_tools("free_drive")
            if not fd_tools:
                self._record_event(
                    "WARN", source, "No arm.*.free_drive tools exposed by workcell"
                )
                return True
            if not self._free_drive_active:
                self._clutch_arms_locally()
                self._record_event(
                    "INFO",
                    source,
                    f"Enabling teach mode ({', '.join(fd_tools)})...",
                )
                self._launch_tool_worker(
                    action="teach_on",
                    pending_label="TEACH ON",
                    calls=[(name, {"data": True}) for name in fd_tools],
                    pre_stop_groups=self._active_arm_groups(),
                )
            else:
                self._record_event(
                    "INFO",
                    source,
                    f"Disabling teach mode ({', '.join(fd_tools)})...",
                )
                self._launch_tool_worker(
                    action="teach_off",
                    pending_label="TEACH OFF",
                    calls=[(name, {"data": False}) for name in fd_tools],
                )
            return True

        if (self._free_drive_active or self._pending_action == "TEACH ON") and kind in (
            "clutch_hold",
            "clutch_toggle",
            "left_clutch_toggle",
            "right_clutch_toggle",
        ):
            self._record_event(
                "WARN", source, "Exit teach mode (g) before engaging arms"
            )
            return True

        if (self._hold_requested or self._held) and kind in (
            "clutch_hold",
            "clutch_toggle",
            "left_clutch_toggle",
            "right_clutch_toggle",
            "hand_clutch_toggle",
        ):
            self._record_event(
                "WARN", source, "Session is held; resume before engaging clutches"
            )
            return True

        if kind == "episode_start" or (
            kind == "record_toggle" and not self.recording_active
        ):
            if not self.recording_active:
                payload = event.payload
                run_id = payload.get("run_id")
                extra_tags = payload.get("tags")
                extra_metadata = payload.get("metadata")
                try:
                    self.start_episode(
                        run_id=str(run_id) if run_id is not None else None,
                        extra_tags=extra_tags
                        if isinstance(extra_tags, Mapping)
                        else None,
                        extra_metadata=(
                            extra_metadata
                            if isinstance(extra_metadata, Mapping)
                            else None
                        ),
                    )
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=now_s, context="start_episode", clutch_arms=False
                    )
            self._write_sidecar_trigger(event)
            return True

        self._write_sidecar_trigger(event)

        if kind == "clutch_hold":
            self._engage_clutch(event, tick_s=now_s)
        elif kind == "clutch_release":
            self._release_clutch(event, tick_s=now_s)
        elif kind == "clutch_toggle":
            sides = self._target_sides(event.side)
            if sides:
                engaged = any(
                    self._clutch_override[s]
                    or self._arm_mappers[s].state in ("aligning", "engaged")
                    for s in sides
                )
            else:
                engaged = self.pedal_clutched
            if engaged:
                self._release_clutch(event, tick_s=now_s)
            else:
                self._engage_clutch(event, tick_s=now_s)
        elif kind in ("left_clutch_toggle", "right_clutch_toggle"):
            side: ArmSide = "left" if kind == "left_clutch_toggle" else "right"
            side_event = TriggerEvent(
                kind="clutch_toggle",
                stamp_s=event.stamp_s,
                side=side,
                source=event.source,
                payload=event.payload,
            )
            sides = self._target_sides(side)
            if sides:
                engaged = any(
                    self._clutch_override[s]
                    or self._arm_mappers[s].state in ("aligning", "engaged")
                    for s in sides
                )
                if engaged:
                    self._release_clutch(side_event, tick_s=now_s)
                else:
                    self._engage_clutch(side_event, tick_s=now_s)
        elif kind == "hand_clutch_toggle":
            self._hands_independent = True
            hand_side_label = _side_label(
                list(self.profile.hands.keys()), explicit=event.side
            )
            if self._hands_clutched:
                self._hands_clutched = False
                self._hand_only_disengaged = False
                self._emit_recording_marker(
                    "clutch_engaged",
                    {
                        "side": hand_side_label,
                        "target": "hand",
                        "source": _normalize_marker_source(event.source),
                    },
                )
            else:
                self._hands_clutched = True
                self._hand_only_disengaged = True
                hand_groups = self._active_hand_groups()
                if hand_groups:
                    try:
                        self.sink.stop("controlled_stop", groups=hand_groups)
                    except Exception as exc:
                        if self._handle_sink_error(
                            exc, tick_s=now_s, context="stop", clutch_arms=False
                        ):
                            return True
                self._reset_hand_retargeters()
                self._emit_recording_marker(
                    "clutch_paused",
                    {
                        "side": hand_side_label,
                        "target": "hand",
                        "source": _normalize_marker_source(event.source),
                    },
                )
        elif kind == "record_toggle":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                try:
                    self.stop_episode(
                        outcome="success",
                        outcome_reason=str(reason) if reason is not None else None,
                    )
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=now_s, context="stop_episode", clutch_arms=False
                    )
        elif kind == "takeover":
            try:
                epoch = self._sink_acquire_body_lease(
                    mode="takeover",
                    stop_on_takeover=True,
                )
                self.stats.lease_epoch = epoch
                self.stats.takeovers += 1
                active_groups = self._active_groups()
                if active_groups:
                    self.sink.start_servo(active_groups, ttl_s=self.config.servo_ttl_s)
                for mapper in self._arm_mappers.values():
                    if mapper.state == "engaged":
                        mapper.begin_align()
                if self.recording_active:
                    self._sink_mark_recording(
                        "takeover",
                        {"source": event.source, "lease_epoch": epoch},
                        expected_run_id=self.active_run_id,
                    )
            except Exception as exc:
                self._handle_sink_error(exc, tick_s=now_s, context="takeover")
                return True
        elif kind == "episode_success":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                try:
                    self.stop_episode(
                        outcome="success",
                        outcome_reason=str(reason) if reason is not None else None,
                    )
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=now_s, context="stop_episode", clutch_arms=False
                    )
        elif kind == "episode_discard":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                try:
                    self.stop_episode(
                        outcome="discard",
                        outcome_reason=(
                            str(reason) if reason is not None else "operator_discard"
                        ),
                    )
                except Exception as exc:
                    self._handle_sink_error(
                        exc, tick_s=now_s, context="stop_episode", clutch_arms=False
                    )
        elif kind == "mode_next":
            self._emit_recording_marker(
                "mode_next",
                {"source": event.source, "payload": dict(event.payload)},
            )

        side_suffix = f" side={event.side}" if event.side is not None else ""
        self._record_event(
            "INFO",
            source,
            f"{kind}{side_suffix} -> arms={self.arm_states} hands={'HOLD' if self._hands_clutched else 'LIVE'}",
        )
        logger.info(
            "Trigger %s (source=%s side=%s) -> arms=%s hands_clutched=%s recording=%s",
            kind,
            event.source,
            event.side,
            self.arm_states,
            self._hands_clutched,
            self.recording_active,
        )
        return True

    def _reset_hand_retargeters(self, sides: Sequence[ArmSide] | None = None) -> None:
        seen_ids: set[int] = set()
        targets: list[HandRetargeter] = []
        if sides is None:
            if self._explicit_hand_retargeter is not None:
                targets.append(self._explicit_hand_retargeter)
            targets.extend(self._explicit_hand_retargeters.values())
            targets.extend(self._hand_retargeters.values())
        else:
            side_set = set(sides)
            for side in side_set:
                explicit = self._explicit_hand_retargeters.get(side)
                if explicit is not None:
                    targets.append(explicit)
            for (cached_side, _), retargeter in self._hand_retargeters.items():
                if cached_side in side_set:
                    targets.append(retargeter)
            if self._explicit_hand_retargeter is not None and (
                not self.profile.hands or set(self.profile.hands).issubset(side_set)
            ):
                targets.append(self._explicit_hand_retargeter)

        for retargeter in targets:
            obj_id = id(retargeter)
            if obj_id in seen_ids:
                continue
            seen_ids.add(obj_id)
            reset_fn = getattr(retargeter, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def _hand_retargeter_config_for_side(self, side: ArmSide) -> dict[str, Any]:
        merged = dict(self.config.hand_retargeter_config)
        side_cfg = self.config.hand_retargeter_side_configs.get(side)
        if side_cfg:
            merged.update(side_cfg)
        return merged

    def _resolved_hand_retargeter_name(self, side: ArmSide) -> str:
        explicit_side = self._explicit_hand_retargeters.get(side)
        if explicit_side is not None:
            return explicit_side.name
        if self._explicit_hand_retargeter is not None:
            return self._explicit_hand_retargeter.name
        cached = [
            ret.name
            for (cached_side, _), ret in self._hand_retargeters.items()
            if cached_side == side
        ]
        if cached:
            return cached[-1]
        return self.config.hand_retargeter_overrides.get(
            side, self.config.hand_retargeter
        )

    def _hand_retargeter_metadata(self) -> dict[str, Any]:
        sides_meta: dict[str, str] = {
            side: self._resolved_hand_retargeter_name(side)
            for side in self.profile.hands
        }
        meta: dict[str, Any] = {
            "default": self.config.hand_retargeter,
            "sides": sides_meta,
        }
        if self.config.hand_retargeter_config:
            meta["config"] = dict(self.config.hand_retargeter_config)
        if self.config.hand_retargeter_side_configs:
            meta["side_configs"] = {
                side: dict(cfg)
                for side, cfg in self.config.hand_retargeter_side_configs.items()
                if cfg
            }
        return meta

    def _get_hand_retargeter(
        self,
        side: ArmSide,
        sample: HandInputFrame,
        hand_prof: HandGroupProfile,
    ) -> HandRetargeter:
        explicit_side = self._explicit_hand_retargeters.get(side)
        if explicit_side is not None:
            return explicit_side
        if self._explicit_hand_retargeter is not None:
            return self._explicit_hand_retargeter
        key = (side, type(sample))
        retargeter = self._hand_retargeters.get(key)
        if retargeter is None:
            retargeter_name = self.config.hand_retargeter_overrides.get(
                side, self.config.hand_retargeter
            )
            retargeter_cfg = self._hand_retargeter_config_for_side(side)
            retargeter = resolve_hand_retargeter(
                retargeter_name,
                sample,
                hand_prof,
                config=retargeter_cfg or None,
            )
            self._hand_retargeters[key] = retargeter
        return retargeter

    def step(self, now_s: float | None = None) -> TeleopCommand | None:
        if self.phase not in ("connecting", "running"):
            return None

        step_t0 = time.perf_counter()
        try:
            tick_s = time.monotonic() if now_s is None else float(now_s)
            self.stats.ticks += 1

            self._drain_connect_result(tick_s)
            self._drain_tool_result(tick_s)

            if self._connection_state == "connected":
                lease_err = self._sink_lease_error()
                if lease_err is not None:
                    self._handle_transport_drop(lease_err, tick_s, context="lease")

            for trigger in self._triggers:
                for event in trigger.poll(tick_s):
                    if not self._handle_trigger(event, tick_s=tick_s):
                        return None

            if self._connection_state != "connected":
                self._set_motion_stopped(True)
                if self._arm_input is not None:
                    self._arm_input.poll(tick_s)
                if self._hand_input is not None:
                    self._hand_input.poll(tick_s)
                if (
                    not self._connect_in_flight
                    and self._next_retry_at is not None
                    and tick_s >= self._next_retry_at
                ):
                    self._launch_connect_worker()
                return TeleopCommand()

            if self._hold_requested:
                self._apply_hold_in_step(tick_s)
                if self._arm_input is not None:
                    self._arm_input.poll(tick_s)
                if self._hand_input is not None:
                    self._hand_input.poll(tick_s)
                return TeleopCommand()

            arm_targets: dict[str, Pose] = {}
            arm_joint_targets: dict[str, tuple[float, ...]] = {}
            hand_targets: dict[str, tuple[float, ...]] = {}
            teach_locked = self._free_drive_active or self._pending_action == "TEACH ON"

            if self._arm_input is not None:
                arm_samples = self._arm_input.poll(tick_s)
                with self._sidecar_lock:
                    if self.sidecar is not None and not self.sidecar.closed:
                        for side, sample in arm_samples.items():
                            if self._last_sidecar_arm_stamp.get(side) != sample.stamp_s:
                                self._last_sidecar_arm_stamp[side] = sample.stamp_s
                                self.sidecar.write_arm(sample)

                groups_to_stop: list[str] = []
                disengaged_sides: list[ArmSide] = []
                for side, arm_prof in self.profile.arms.items():
                    mapper = self._arm_mappers[side]
                    sample = arm_samples.get(side)
                    if sample is None:
                        continue

                    if teach_locked:
                        continue
                    if self._clutch_override[side]:
                        if mapper.state == "clutched":
                            mapper.begin_align()
                    elif self.config.require_grip:
                        if sample.gripped:
                            if mapper.state == "clutched" and self.grip_released[side]:
                                mapper.begin_align()
                        else:
                            self.grip_released[side] = True
                            if mapper.state in ("aligning", "engaged", "paused"):
                                was_active = mapper.state in ("aligning", "engaged")
                                mapper.set_clutched()
                                if was_active:
                                    groups_to_stop.append(arm_prof.group)
                                    disengaged_sides.append(side)
                    else:
                        if mapper.state == "clutched" and self.grip_released[side]:
                            mapper.begin_align()

                if groups_to_stop:
                    try:
                        self.sink.stop("controlled_stop", groups=groups_to_stop)
                    except Exception as exc:
                        if self._handle_sink_error(
                            exc,
                            tick_s=tick_s,
                            context="stop",
                            sides=disengaged_sides,
                        ):
                            return TeleopCommand()
                if disengaged_sides and not self._hands_independent:
                    self._reset_hand_retargeters(disengaged_sides)
                for side in disengaged_sides:
                    self._emit_recording_marker(
                        "clutch_paused",
                        {"side": side, "target": "arm", "source": "grip"},
                    )

                any_aligning = any(
                    self._arm_mappers[side].state == "aligning"
                    for side in self.profile.arms
                )
                snapshot = None
                if any_aligning:
                    try:
                        snapshot = self.sink.observe(self.profile.arm_groups(), ())
                    except Exception as exc:
                        if self._handle_sink_error(
                            exc, tick_s=tick_s, context="observe"
                        ):
                            return TeleopCommand()
                        snapshot = None

                paused_groups: list[str] = []
                paused_sides: list[ArmSide] = []
                engaged_paused_sides: list[ArmSide] = []
                for side, arm_prof in self.profile.arms.items():
                    mapper = self._arm_mappers[side]
                    prev_state = mapper.state
                    sample = arm_samples.get(side)
                    if isinstance(mapper, JointArmMapper):
                        joint_sample = (
                            sample if isinstance(sample, ArmJointSample) else None
                        )
                        robot_joints = (
                            snapshot.arm_joints.get(arm_prof.group)
                            if snapshot is not None
                            else None
                        )
                        target_q = mapper.step(joint_sample, robot_joints, tick_s)
                        if target_q is not None:
                            arm_joint_targets[arm_prof.group] = target_q
                    else:
                        pose_sample = (
                            sample if isinstance(sample, ArmInputSample) else None
                        )
                        robot_pose = (
                            snapshot.arm_poses.get(arm_prof.group)
                            if snapshot is not None
                            else None
                        )
                        target_pose = mapper.step(pose_sample, robot_pose, tick_s)
                        if target_pose is not None:
                            arm_targets[arm_prof.group] = target_pose

                    if prev_state != "engaged" and mapper.state == "engaged":
                        self._record_event(
                            "INFO",
                            f"arm.{side}",
                            f"Arm {side} ({arm_prof.group}) engaged",
                        )
                        logger.info(
                            "Arm %s (%s) engaged",
                            side,
                            arm_prof.group,
                        )
                        if prev_state == "paused":
                            self._emit_recording_marker(
                                "clutch_engaged",
                                {
                                    "side": side,
                                    "target": "arm",
                                    "source": (
                                        "input_recovery"
                                        if self._clutch_override[side]
                                        else "grip"
                                    ),
                                },
                            )
                        elif not self._clutch_override[side]:
                            self._emit_recording_marker(
                                "clutch_engaged",
                                {"side": side, "target": "arm", "source": "grip"},
                            )
                    if (
                        prev_state in ("aligning", "engaged")
                        and mapper.state == "paused"
                    ):
                        self._record_event(
                            "WARN",
                            f"arm.{side}",
                            f"Arm {side} ({arm_prof.group}) paused (sample_present={sample is not None})",
                        )
                        logger.warning(
                            "Arm %s (%s) paused (sample_present=%s)",
                            side,
                            arm_prof.group,
                            sample is not None,
                        )
                        paused_groups.append(arm_prof.group)
                        paused_sides.append(side)
                        if prev_state == "engaged":
                            engaged_paused_sides.append(side)

                if paused_groups:
                    try:
                        self.sink.stop("controlled_stop", groups=paused_groups)
                    except Exception as exc:
                        if self._handle_sink_error(
                            exc, tick_s=tick_s, context="stop", sides=paused_sides
                        ):
                            return TeleopCommand()
                if paused_sides and not self._hands_independent:
                    self._reset_hand_retargeters(paused_sides)
                for side in engaged_paused_sides:
                    self._emit_recording_marker(
                        "clutch_paused",
                        {"side": side, "target": "arm", "source": "input_timeout"},
                    )

            if self._hand_input is not None:
                hand_samples = self._hand_input.poll(tick_s)
                with self._sidecar_lock:
                    if self.sidecar is not None and not self.sidecar.closed:
                        for sample in hand_samples.values():
                            self.sidecar.write_hand(sample)

                active_hands: dict[ArmSide, bool] = {
                    side: False for side in self.profile.hands
                }
                if not self._hands_clutched:
                    any_arm_engaged = any(
                        m.state == "engaged" for m in self._arm_mappers.values()
                    )
                    for side, sample in hand_samples.items():
                        hand_prof = self.profile.hands.get(side)
                        if hand_prof is None:
                            continue
                        if self._hands_independent:
                            side_active = True
                        elif self._arm_input is None:
                            side_active = not self._hand_only_disengaged
                        elif side in self._arm_mappers:
                            side_active = self._arm_mappers[side].state == "engaged"
                        else:
                            side_active = any_arm_engaged
                        if not side_active:
                            continue
                        active_hands[side] = True
                        retargeter = self._get_hand_retargeter(side, sample, hand_prof)
                        positions = retargeter.retarget(sample, hand_prof)
                        if positions is not None:
                            hand_targets[hand_prof.group] = positions
                            with self._telemetry_lock:
                                self._hand_last_positions[side] = positions
                        else:
                            with self._telemetry_lock:
                                self._hand_retarget_drops[side] = (
                                    self._hand_retarget_drops.get(side, 0) + 1
                                )
                with self._telemetry_lock:
                    self._hand_active = active_hands

            cmd = TeleopCommand(
                arm_poses=arm_targets,
                arm_joints=arm_joint_targets,
                hand_joints=hand_targets,
                ttl_s=self.config.servo_ttl_s,
                max_linear_step_m=self.config.max_linear_step_m,
                max_angular_step_rad=self.config.max_angular_step_rad,
                max_joint_step_rad=self.config.max_joint_step_rad,
            )
            if not cmd.is_empty():
                try:
                    self.sink.send_servo(cmd)
                except Exception as exc:
                    affected_sides = [
                        side
                        for side, arm_prof in self.profile.arms.items()
                        if arm_prof.group in cmd.arm_poses
                        or arm_prof.group in cmd.arm_joints
                    ]
                    if self._handle_sink_error(
                        exc,
                        tick_s=tick_s,
                        context="send_servo",
                        sides=affected_sides or None,
                    ):
                        return TeleopCommand()
                    return None
                self.stats.commands_sent += 1
                self._set_motion_stopped(False)
                with self._sidecar_lock:
                    if self.sidecar is not None and not self.sidecar.closed:
                        self.sidecar.record_command(tick_s, cmd)
                return cmd
            still_active = any(
                m.state in ("aligning", "engaged") for m in self._arm_mappers.values()
            ) or any(self._hand_active.values())
            self._set_motion_stopped(not still_active)
            return None
        finally:
            step_ms = (time.perf_counter() - step_t0) * 1000.0
            now_mono = time.monotonic()
            with self._telemetry_lock:
                self._step_ms_sum += step_ms
                self._step_ms_count += 1
                if step_ms > self._step_ms_max:
                    self._step_ms_max = step_ms
                self._step_stamps.append(now_mono)

    def snapshot(self) -> SessionSnapshot:
        """Return an immutable thread-safe observability snapshot for dashboards/logs."""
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

        now_mono = time.monotonic()
        with self._telemetry_lock:
            profile = self.profile
            arm_mappers = dict(self._arm_mappers)
            step_count = self._step_ms_count
            step_ms_avg = self._step_ms_sum / step_count if step_count > 0 else 0.0
            step_ms_max = self._step_ms_max
            overrun_count = self._overrun_count
            stamps = tuple(self._step_stamps)
            events = tuple(self._events)
            rec_started = self._recording_started_monotonic_s
            hand_last_positions = dict(self._hand_last_positions)
            hand_retarget_drops = dict(self._hand_retarget_drops)
            hand_active = dict(self._hand_active)
            conn_state = self._connection_state
            conn_error = self._connection_error
            next_retry_mono = self._next_retry_mono
            free_drive_active = self._free_drive_active
            available_tools = self._available_tools
            pending_action = self._pending_action

        actual_hz = 0.0
        if len(stamps) >= 2:
            span = stamps[-1] - stamps[0]
            if span > 0.0:
                actual_hz = (len(stamps) - 1) / span

        loop_telemetry = LoopTelemetry(
            rate_hz=float(self.config.rate_hz),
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
                clutched=self._hands_clutched,
                active=bool(hand_active.get(side, False) and not self._hands_clutched),
                retargeter=self._resolved_hand_retargeter_name(side),
                dof=len(hand_prof.canonical_joints),
                min_rad=min_rad,
                max_rad=max_rad,
                retarget_drops=hand_retarget_drops.get(side, 0),
                input_health=hand_diag.get(side),
            )

        recording_elapsed_s: float | None = None
        if self.recording_active and rec_started is not None:
            recording_elapsed_s = max(0.0, now_mono - rec_started)

        next_retry_s: float | None = None
        if conn_state == "reconnecting" and next_retry_mono is not None:
            next_retry_s = max(0.0, next_retry_mono - now_mono)

        return SessionSnapshot(
            profile=profile.name,
            target=self.config.target,
            phase=self.phase,
            trace_id=self.stats.trace_id,
            lease_epoch=self.stats.lease_epoch,
            recording_active=self.recording_active,
            recording_run_id=self.active_run_id,
            recording_elapsed_s=recording_elapsed_s,
            episodes_started=self.stats.episodes_started,
            episodes_completed=self.stats.episodes_completed,
            episodes_discarded=self.stats.episodes_discarded,
            hands_clutched=self._hands_clutched,
            hands_independent=self._hands_independent,
            loop=loop_telemetry,
            arms=arms,
            hands=hands,
            servo=servo_telemetry,
            events=events,
            connection_state=conn_state,
            connection_error=conn_error,
            next_retry_s=next_retry_s,
            free_drive_active=free_drive_active,
            available_tools=available_tools,
            pending_action=pending_action,
        )

    def request_stop(self) -> None:
        """Request a running `run()` loop to exit cleanly and invoke `close()`."""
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
                self._shutdown_signal = signum
                self._stop_event.set()

            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_signal)
                except (ValueError, OSError):
                    pass

        with _trace_scope_cm(trace_id):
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
                            with self._telemetry_lock:
                                self._overrun_count += 1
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

    def _resolve_sidecar_placement(
        self,
        *,
        effective_run_id: str,
        raw_run_dir: Any,
        sent_start_sidecar_path: bool,
    ) -> tuple[Path | None, str | None, str | None, bool]:
        """Determine local sidecar file path and manifest linkage metadata.

        Returns ``(local_path, manifest_path, sidecar_origin, clear_start_path)``.
        """
        run_dir_str = raw_run_dir.strip() if isinstance(raw_run_dir, str) else ""
        run_dir_path = Path(run_dir_str) if run_dir_str else None
        sidecar_dir = self.config.recording.sidecar_dir

        if sidecar_dir is None or _is_run_dir_sentinel(sidecar_dir):
            wants_run_dir = (
                _is_run_dir_sentinel(sidecar_dir)
                or self.config.recording.sidecar_in_run_dir
            )
            if not wants_run_dir or run_dir_path is None:
                return None, None, None, False
            if _is_local_writable_dir(run_dir_path):
                local_path = (run_dir_path / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()
                return local_path, DEFAULT_RUN_DIR_SIDECAR_FILENAME, None, False
            if _is_run_dir_sentinel(sidecar_dir):
                logger.warning(
                    "Requested run_dir sidecar placement, but %s is not locally writable",
                    run_dir_path,
                )
            return None, None, None, False

        local_path = (Path(sidecar_dir) / f"{effective_run_id}.jsonl").resolve()
        if run_dir_path is not None and not run_dir_path.is_dir():
            logger.info(
                "Cross-host recording detected (run_dir %s not mounted locally); "
                "keeping sidecar local at %s and marking teleop_sidecar_origin='remote_host'",
                run_dir_path,
                local_path,
            )
            return local_path, None, "remote_host", sent_start_sidecar_path

        if run_dir_path is not None:
            resolved_run_dir = run_dir_path.resolve()
            if local_path.is_relative_to(resolved_run_dir):
                rel_path = local_path.relative_to(resolved_run_dir).as_posix()
                return local_path, rel_path, None, False

        return local_path, str(local_path), None, False

    def start_episode(
        self,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        *,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        with self._sidecar_lock:
            if self.recording_active:
                raise RuntimeError("Recording episode is already active")
            if self._attached_run_id is not None:
                raise RuntimeError(
                    "External sidecar is attached; call push_sidecar() before starting a teleop-owned episode"
                )
            self._teleop_starting_recording = True

        try:
            self._reset_hand_retargeters()
            tags: dict[str, str] = {
                **self.config.recording.tags,
                **(dict(extra_tags) if extra_tags is not None else {}),
            }
            metadata, episode_traceparent = self._build_sidecar_metadata(
                extra_metadata=extra_metadata,
                traceparent=traceparent,
            )
            use_live_sidecar = self._should_stream_live_sidecar()
            use_stream_sidecar = use_live_sidecar or (
                self.config.recording.stream_sidecar
                and self._sink_supports_upload_sidecar()
                and (
                    self.config.recording.sidecar_dir is not None
                    or self.config.recording.sidecar_in_run_dir
                )
            )
            sent_start_sidecar_path = False
            if (
                not use_stream_sidecar
                and self.config.recording.sidecar_dir is not None
                and not _is_run_dir_sentinel(self.config.recording.sidecar_dir)
                and run_id is not None
            ):
                metadata["teleop_sidecar_path"] = str(
                    (
                        Path(self.config.recording.sidecar_dir) / f"{run_id}.jsonl"
                    ).resolve()
                )
                sent_start_sidecar_path = True

            start_kwargs: dict[str, Any] = {
                "run_id": run_id,
                "collection_mode": self.config.recording.collection_mode,
                "tags": tags,
                "metadata": metadata,
            }
            if _sink_accepts_kwarg(self.sink.start_recording, "traceparent"):
                start_kwargs["traceparent"] = episode_traceparent
            if self.config.recording.task is not None:
                start_kwargs["task"] = self.config.recording.task
            if self.config.recording.task_id is not None:
                start_kwargs["task_id"] = self.config.recording.task_id
            if self.config.recording.operator_id is not None:
                start_kwargs["operator_id"] = self.config.recording.operator_id

            eff_episode_kind = (
                episode_kind
                if episode_kind is not None
                else self.config.recording.episode_kind
            )
            eff_contains_recovery = (
                contains_recovery
                if contains_recovery is not None
                else self.config.recording.contains_recovery
            )
            eff_failure_mode = (
                failure_mode
                if failure_mode is not None
                else self.config.recording.failure_mode
            )
            eff_retention_policy = (
                retention_policy
                if retention_policy is not None
                else self.config.recording.retention_policy
            )
            eff_assignment_id = (
                assignment_id
                if assignment_id is not None
                else self.config.recording.assignment_id
            )
            eff_scene_id = (
                scene_id if scene_id is not None else self.config.recording.scene_id
            )
            for key, value in (
                ("episode_kind", eff_episode_kind),
                ("contains_recovery", eff_contains_recovery),
                ("failure_mode", eff_failure_mode),
                ("retention_policy", eff_retention_policy),
                ("assignment_id", eff_assignment_id),
                ("scene_id", eff_scene_id),
            ):
                if value is not None:
                    start_kwargs[key] = value

            res = self.sink.start_recording(**start_kwargs)
            effective_run_id = str(
                res.get("run_id")
                or run_id
                or f"episode_{self.stats.episodes_started + 1}"
            )

            staging_dir: Path | None = None
            if use_stream_sidecar:
                sidecar_dir = self.config.recording.sidecar_dir
                if sidecar_dir is not None and not _is_run_dir_sentinel(sidecar_dir):
                    local_sidecar_path: Path | None = (
                        Path(sidecar_dir) / f"{effective_run_id}.jsonl"
                    ).resolve()
                elif use_live_sidecar:
                    local_sidecar_path = None
                else:
                    staging_dir = Path(
                        tempfile.mkdtemp(prefix="stator_teleop_sidecar_")
                    )
                    local_sidecar_path = (
                        staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME
                    ).resolve()
                manifest_sidecar_path: str | None = None
                sidecar_origin: str | None = None
                clear_start_path = False
            else:
                (
                    local_sidecar_path,
                    manifest_sidecar_path,
                    sidecar_origin,
                    clear_start_path,
                ) = self._resolve_sidecar_placement(
                    effective_run_id=effective_run_id,
                    raw_run_dir=res.get("run_dir"),
                    sent_start_sidecar_path=sent_start_sidecar_path,
                )

            raw_episode_uuid = res.get("episode_uuid")
            episode_uuid = (
                raw_episode_uuid.strip()
                if isinstance(raw_episode_uuid, str) and raw_episode_uuid.strip()
                else None
            )

            new_sidecar: JsonlInputSidecar | None = None
            new_live: LiveSidecarStream | None = None
            if local_sidecar_path is not None or use_live_sidecar:
                sidecar_metadata = dict(metadata)
                if manifest_sidecar_path is not None:
                    sidecar_metadata["teleop_sidecar_path"] = manifest_sidecar_path
                elif clear_start_path:
                    sidecar_metadata.pop("teleop_sidecar_path", None)
                if sidecar_origin is not None:
                    sidecar_metadata["teleop_sidecar_origin"] = sidecar_origin
                try:
                    if use_live_sidecar:
                        new_sidecar, new_live = self._open_live_sidecar_for_run(
                            effective_run_id,
                            local_path=local_sidecar_path,
                            metadata=sidecar_metadata,
                            episode_uuid=episode_uuid,
                        )
                    else:
                        assert local_sidecar_path is not None
                        new_sidecar = JsonlInputSidecar(
                            local_sidecar_path,
                            run_id=effective_run_id,
                            metadata=sidecar_metadata,
                            episode_uuid=episode_uuid,
                        )
                except Exception as exc:
                    if staging_dir is not None:
                        self._cleanup_sidecar_staging_dir(staging_dir)
                    logger.error(
                        "Sidecar init failed for %s at %s (%s); rolling back remote recording",
                        effective_run_id,
                        local_sidecar_path,
                        exc,
                    )
                    try:
                        self._sink_stop_recording(
                            outcome="aborted",
                            outcome_reason="sidecar_init_failed",
                            expected_run_id=effective_run_id,
                        )
                    except Exception as rollback_exc:
                        logger.warning(
                            "Rollback stop_recording failed for %s: %s",
                            effective_run_id,
                            rollback_exc,
                        )
                    self._record_event(
                        "ERROR",
                        "recorder",
                        f"Sidecar init failed for {effective_run_id}; aborted remote recording",
                    )
                    raise

            with self._sidecar_lock:
                prev_sidecar = self.sidecar
                prev_live = self._live_sidecar
                self.sidecar = new_sidecar
                self._live_sidecar = new_live
                self._last_sidecar_arm_stamp.clear()
                prev_staging = self._sidecar_staging_dir
                self._sidecar_staging_dir = staging_dir
                self._sidecar_stream_enabled = use_stream_sidecar
                self._active_sidecar_manifest_path = manifest_sidecar_path
                self._active_sidecar_origin = sidecar_origin
                self._clear_start_sidecar_path = clear_start_path
                self._interrupted_run_id = None
                self.recording_active = True
                self.active_run_id = effective_run_id
                self.active_episode_uuid = episode_uuid
                self.active_traceparent = episode_traceparent
            if prev_sidecar is not None:
                prev_sidecar.close()
            if prev_live is not None:
                prev_live.abort(join_timeout_s=0.5)
            if prev_staging is not None and prev_staging != staging_dir:
                self._cleanup_sidecar_staging_dir(prev_staging)
        finally:
            with self._sidecar_lock:
                self._teleop_starting_recording = False

        with self._telemetry_lock:
            self._recording_started_monotonic_s = time.monotonic()
        self.stats.episodes_started += 1
        self._record_event("INFO", "recorder", f"Episode started: {effective_run_id}")

        preflight_warnings = check_cartesian_action_sources(
            self.profile,
            sidecar_enabled=new_sidecar is not None,
            action_sources=res.get("action_sources"),
        )
        for warning in preflight_warnings:
            logger.warning("Action-source preflight: %s", warning)
            self._record_event("WARN", "preflight", warning)

        try:
            self._sink_mark_recording(
                "episode_start",
                {
                    "collection_mode": self.config.recording.collection_mode,
                    "run_id": effective_run_id,
                },
                expected_run_id=effective_run_id,
            )
        except Exception as exc:
            logger.warning("Failed to emit episode_start marker: %s", exc)
            self._record_event(
                "WARN",
                "recorder",
                f"Marker episode_start failed: {exc}",
            )

        return res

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
        if not self.recording_active:
            return None

        run_id = self.active_run_id
        active_traceparent = self.active_traceparent
        with self._sidecar_lock:
            sidecar = self.sidecar
            live_stream = self._live_sidecar
            sidecar_path = (
                str(sidecar.path.resolve())
                if sidecar is not None and sidecar.path is not None
                else None
            )
            manifest_sidecar_path = self._active_sidecar_manifest_path
            sidecar_origin = self._active_sidecar_origin
            clear_start_sidecar_path = self._clear_start_sidecar_path
            use_stream_sidecar = self._sidecar_stream_enabled
            staging_dir = self._sidecar_staging_dir

        mark_payload: dict[str, Any] = {"outcome": outcome}
        if outcome_reason is not None:
            mark_payload["outcome_reason"] = outcome_reason
        if run_id is not None:
            mark_payload["run_id"] = run_id

        res: dict[str, Any]
        upload_res: dict[str, Any] | None = None
        try:
            self._flush_markers(timeout_s=1.0)
            try:
                self._sink_mark_recording(
                    "episode_end",
                    mark_payload,
                    expected_run_id=run_id,
                )
            except Exception as exc:
                logger.warning("Failed to emit episode_end marker: %s", exc)
                self._record_event(
                    "WARN",
                    "recorder",
                    f"Marker episode_end failed: {exc}",
                )
            finally:
                self._reset_hand_retargeters()
                with self._sidecar_lock:
                    self.sidecar = None
                    self._live_sidecar = None
                    if run_id is not None:
                        self._completed_sidecar_runs.append(run_id)
                if sidecar is not None:
                    sidecar.close()

            if live_stream is not None and run_id is not None:
                try:
                    upload_res = live_stream.finish(timeout_s=10.0)
                    manifest_sidecar_path = str(upload_res.get("relative_path") or "")
                    if not manifest_sidecar_path:
                        manifest_sidecar_path = None
                except Exception as exc:
                    logger.warning(
                        "Live StreamSidecar finish failed for %s: %s", run_id, exc
                    )
                    self._record_event(
                        "WARN",
                        "recorder",
                        f"StreamSidecar upload failed for {run_id}: {exc}",
                    )
                    if staging_dir is None:
                        sidecar_origin = "remote_host"
            elif (
                use_stream_sidecar
                and sidecar is not None
                and sidecar.path is not None
                and run_id is not None
            ):
                try:
                    payload = sidecar.path.read_bytes()
                    upload_res = self._sink_upload_sidecar(
                        run_id=run_id,
                        payload=payload,
                        stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
                    )
                    manifest_sidecar_path = str(upload_res.get("relative_path") or "")
                    if not manifest_sidecar_path:
                        manifest_sidecar_path = None
                except Exception as exc:
                    logger.warning(
                        "StreamSidecar upload failed for %s: %s", run_id, exc
                    )
                    self._record_event(
                        "WARN",
                        "recorder",
                        f"StreamSidecar upload failed for {run_id}: {exc}",
                    )
                    if staging_dir is None:
                        sidecar_origin = "remote_host"

            metadata_update: dict[str, Any] = {
                "hand_retargeters": self._hand_retargeter_metadata(),
            }
            time_sync_meta = self._sink_time_sync_metadata()
            if time_sync_meta is not None:
                metadata_update.update(time_sync_meta)
            if manifest_sidecar_path is not None:
                metadata_update["teleop_sidecar_path"] = manifest_sidecar_path
            elif clear_start_sidecar_path:
                metadata_update["teleop_sidecar_path"] = None
            elif (
                sidecar_path is not None
                and sidecar_origin is None
                and staging_dir is None
            ):
                metadata_update["teleop_sidecar_path"] = sidecar_path
            if upload_res is not None:
                if upload_res.get("sha256_hex"):
                    metadata_update["teleop_sidecar_sha256"] = upload_res["sha256_hex"]
                if "bytes_written" in upload_res:
                    metadata_update["teleop_sidecar_bytes"] = int(
                        upload_res["bytes_written"]
                    )
            if sidecar_origin is not None:
                metadata_update["teleop_sidecar_origin"] = sidecar_origin

            res = self._sink_stop_recording(
                outcome=outcome,
                outcome_reason=outcome_reason,
                metadata_update=metadata_update,
                expected_run_id=run_id,
                episode_kind=episode_kind,
                contains_recovery=contains_recovery,
                failure_mode=failure_mode,
                retention_policy=retention_policy,
                assignment_id=assignment_id,
            )
        finally:
            with self._sidecar_lock:
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
                self.active_traceparent = None
                self._active_sidecar_manifest_path = None
                self._active_sidecar_origin = None
                self._clear_start_sidecar_path = False
                self._sidecar_stream_enabled = False
            self._cleanup_sidecar_staging_dir(staging_dir)
            with self._telemetry_lock:
                self._recording_started_monotonic_s = None

        summary: dict[str, Any] = dict(res)
        if run_id is not None:
            summary.setdefault("run_id", run_id)
        if active_traceparent is not None:
            summary["traceparent"] = active_traceparent
        summary["outcome"] = outcome
        if outcome_reason is not None:
            summary["outcome_reason"] = outcome_reason
        if upload_res is not None:
            summary["sidecar_upload"] = dict(upload_res)
            summary["sidecar_path"] = upload_res.get("relative_path") or sidecar_path
            with self._sidecar_lock:
                self._sidecar_uploads.append(dict(upload_res))
        elif sidecar_path is not None and staging_dir is None:
            summary["sidecar_path"] = sidecar_path
        self.stats.recording_runs.append(summary)

        if outcome == "discard":
            self.stats.episodes_discarded += 1
        elif outcome in ("success", "fail"):
            self.stats.episodes_completed += 1

        ev_level: EventLevel = (
            "WARN" if outcome in ("discard", "fail", "aborted") else "INFO"
        )
        self._record_event(
            ev_level,
            "recorder",
            f"Episode stopped ({outcome}): {run_id or 'unknown'}",
        )

        return res

    def cancel_episode(self, *, reason: str | None = None) -> dict[str, Any] | None:
        """Cancel an active teleop-owned recording via DataAcquisitionService.CancelAcquisition."""
        if not self.recording_active:
            return None

        with self._sidecar_lock:
            run_id = self.active_run_id
            sidecar = self.sidecar
            live_stream = self._live_sidecar
            staging_dir = self._sidecar_staging_dir
            self.sidecar = None
            self._live_sidecar = None
            if run_id is not None:
                self._completed_sidecar_runs.append(run_id)
        try:
            self._discard_queued_markers()
            self._reset_hand_retargeters()
            if sidecar is not None:
                sidecar.close()
            if live_stream is not None:
                live_stream.abort(join_timeout_s=1.0)
            res = self._sink_cancel_recording(expected_run_id=run_id, reason=reason)
        finally:
            with self._sidecar_lock:
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
                self.active_traceparent = None
                self._active_sidecar_manifest_path = None
                self._active_sidecar_origin = None
                self._clear_start_sidecar_path = False
                self._sidecar_stream_enabled = False
            self._cleanup_sidecar_staging_dir(staging_dir)
            with self._telemetry_lock:
                self._recording_started_monotonic_s = None

        self._record_event(
            "WARN",
            "recorder",
            f"Episode canceled: {run_id or 'unknown'} ({reason or 'canceled'})",
        )
        return res

    def attach_sidecar(
        self,
        run_id: str,
        *,
        episode_uuid: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> JsonlInputSidecar:
        """Attach a teleop_input.jsonl sidecar to an external supervisor-owned run_id.

        Does NOT call StartAcquisition and does NOT require the 'recording' lease.
        When connected with live streaming enabled, opens a live ``StreamSidecar``
        RPC immediately; call ``push_sidecar()`` (or let the server transition to
        ``FINALIZING`` / ``close()``) to finalize and commit the sidecar.
        """
        cleaned_run_id = run_id.strip() if isinstance(run_id, str) else ""
        if not cleaned_run_id:
            raise ValueError("run_id must be a non-empty string")
        with self._sidecar_lock:
            if self.recording_active:
                raise RuntimeError(
                    "Cannot attach external sidecar while teleop owns an active recording"
                )
            if self._attached_run_id is not None:
                raise RuntimeError(
                    f"External sidecar already attached to run_id {self._attached_run_id!r}"
                )

        use_live = (
            self._connection_state == "connected" and self._should_stream_live_sidecar()
        )
        staging_dir: Path | None = None
        sidecar_dir = self.config.recording.sidecar_dir
        local_path: Path | None
        if sidecar_dir is not None and not _is_run_dir_sentinel(sidecar_dir):
            local_path = (Path(sidecar_dir) / f"{cleaned_run_id}.jsonl").resolve()
        elif use_live:
            local_path = None
        else:
            staging_dir = Path(tempfile.mkdtemp(prefix="stator_teleop_sidecar_"))
            local_path = (staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()

        sidecar_metadata, _ = self._build_sidecar_metadata(
            extra_metadata=metadata,
            traceparent=traceparent,
        )
        new_live: LiveSidecarStream | None = None
        try:
            if use_live:
                new_sidecar, new_live = self._open_live_sidecar_for_run(
                    cleaned_run_id,
                    local_path=local_path,
                    metadata=sidecar_metadata,
                    episode_uuid=episode_uuid,
                )
            else:
                assert local_path is not None
                new_sidecar = JsonlInputSidecar(
                    local_path,
                    run_id=cleaned_run_id,
                    metadata=sidecar_metadata,
                    episode_uuid=episode_uuid,
                )
        except Exception:
            if staging_dir is not None:
                self._cleanup_sidecar_staging_dir(staging_dir)
            raise

        race_error: str | None = None
        with self._sidecar_lock:
            if self._closed:
                race_error = "Cannot attach external sidecar after session close"
            elif self.recording_active or self._teleop_starting_recording:
                race_error = "Cannot attach external sidecar while teleop owns an active recording"
            elif self._attached_run_id is not None:
                race_error = f"External sidecar already attached to run_id {self._attached_run_id!r}"
            else:
                self.sidecar = new_sidecar
                self._live_sidecar = new_live
                self._last_sidecar_arm_stamp.clear()
                self._attached_run_id = cleaned_run_id
                self._attached_episode_uuid = episode_uuid
                self._auto_followed_run_id = None
                self._attached_seen_active = False
                self._sidecar_staging_dir = staging_dir
        if race_error is not None:
            try:
                new_sidecar.close()
            except Exception:
                pass
            if new_live is not None:
                new_live.abort(join_timeout_s=0.5)
            if staging_dir is not None:
                self._cleanup_sidecar_staging_dir(staging_dir)
            raise RuntimeError(race_error)
        self._record_event(
            "INFO",
            "sidecar",
            f"Attached sidecar to external recording run: {cleaned_run_id}",
        )
        return new_sidecar

    def push_sidecar(
        self,
        *,
        run_id: str | None = None,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        timeout_s: float = 10.0,
    ) -> dict[str, Any] | None:
        """Close the attached external sidecar and finalize it via StreamSidecar (no recording lease)."""
        with self._sidecar_lock:
            target_run_id = run_id or self._attached_run_id
            sidecar = self.sidecar
            live_stream = self._live_sidecar
            staging_dir = self._sidecar_staging_dir
            if sidecar is None or not target_run_id:
                return None
            self.sidecar = None
            self._live_sidecar = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._auto_followed_run_id = None
            self._attached_seen_active = False
            self._sidecar_staging_dir = None
            self._completed_sidecar_runs.append(target_run_id)

        try:
            sidecar.close()
            if (
                live_stream is not None
                and target_run_id == live_stream.run_id
                and stream_name == DEFAULT_RUN_DIR_SIDECAR_FILENAME
            ):
                upload_res = live_stream.finish(timeout_s=timeout_s)
            else:
                if live_stream is not None:
                    live_stream.abort(join_timeout_s=0.5)
                if sidecar.path is None:
                    raise RuntimeError(
                        "Cannot re-upload live-only sidecar to a different run_id or stream_name"
                    )
                payload = sidecar.path.read_bytes()
                upload_res = self._sink_upload_sidecar(
                    run_id=target_run_id,
                    payload=payload,
                    stream_name=stream_name,
                )
        finally:
            self._cleanup_sidecar_staging_dir(staging_dir)

        with self._sidecar_lock:
            self._sidecar_uploads.append(dict(upload_res))
        self._record_event(
            "INFO",
            "sidecar",
            f"Pushed sidecar for {target_run_id} ({upload_res.get('bytes_written', 0)} bytes)",
        )
        return upload_res

    def _finalize_exit_telemetry(self) -> None:
        try:
            snap = self.snapshot()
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

    def close(self) -> None:
        if self._closed:
            self.phase = "stopped"
            return
        self._finalize_exit_telemetry()
        self._closed = True
        self._stop_acquisition_watcher(join_timeout_s=1.0)
        with self._worker_lock:
            self._connect_generation += 1
            pending_connect = self._connect_result
            self._connect_result = None
            connect_thread = self._connect_thread
            tool_thread = self._tool_thread
            disconnect_thread = self._disconnect_thread

        if (
            pending_connect is not None
            and pending_connect.created_arm_input is not None
        ):
            try:
                pending_connect.created_arm_input.close()
            except Exception:
                pass

        for worker in (tool_thread, connect_thread, disconnect_thread):
            if worker is not None and worker.is_alive():
                worker.join(timeout=0.5)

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
            if self.recording_active and fd_tools:
                self._emit_recording_marker(
                    "free_drive_exited",
                    {
                        "side": _side_label(_sides_from_arm_tools(fd_tools)),
                        "ok": all_fd_ok,
                    },
                )

        if self.recording_active:
            if self._connection_state == "connected":
                try:
                    self.stop_episode(
                        outcome="aborted",
                        outcome_reason="session_closed",
                    )
                except Exception:
                    self.recording_active = False
                    self.active_run_id = None
                    self.active_episode_uuid = None
                    self.active_traceparent = None
            else:
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
                self.active_traceparent = None
        elif self._attached_run_id is not None and self.sidecar is not None:
            if self._connection_state == "connected" and (
                self._live_sidecar is not None or self._sink_supports_upload_sidecar()
            ):
                try:
                    self.push_sidecar(timeout_s=2.5)
                except Exception as exc:
                    logger.warning("Failed to push attached sidecar on close: %s", exc)
            else:
                with self._sidecar_lock:
                    self._attached_run_id = None
                    self._attached_episode_uuid = None
                    self._auto_followed_run_id = None
                    self._attached_seen_active = False

        self._stop_marker_worker(timeout_s=0.5)
        self._interrupted_run_id = None

        with self._sidecar_lock:
            rem_sidecar = self.sidecar
            rem_live = self._live_sidecar
            self.sidecar = None
            self._live_sidecar = None
        if rem_sidecar is not None:
            try:
                rem_sidecar.close()
            except Exception:
                pass
        if rem_live is not None:
            rem_live.abort(join_timeout_s=0.5)
        self._cleanup_sidecar_staging_dir()

        self._clutch_all_locally()
        self._close_local_adapters()

        try:
            self.sink.close()
        except Exception:
            pass
        finally:
            self.phase = "stopped"
            with self._hold_lock:
                self._motion_stopped = True
                now_rfc = utc_now_rfc3339()
                self._hold_updated_at = now_rfc
                if self._hold_requested:
                    self._held = True
                    self._hold_applied = True
                    self._hold_confirmed_at = now_rfc
                self._hold_confirmed_event.set()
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
                self._recording_started_monotonic_s = None
                self._hand_active = {side: False for side in self.profile.hands}
            self._record_event("INFO", "session", "Session closed")
