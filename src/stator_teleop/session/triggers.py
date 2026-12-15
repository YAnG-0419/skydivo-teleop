"""Operator trigger routing, clutch transitions, and background arm-tool runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import threading
from typing import Any

from stator_teleop.core import ArmSide, TriggerEvent
from stator_teleop.session.telemetry import trace_scope_cm
from stator_teleop.sink import is_transport_error
from stator_teleop.sink.base import verify_stop_confirmed

logger = logging.getLogger(__name__)


def normalize_marker_source(source: str | None) -> str:
    raw = (source or "").strip().lower()
    if not raw:
        return "trigger"
    if "pedal" in raw:
        return "pedal"
    if "keyboard" in raw or raw == "kb":
        return "keyboard"
    return raw


def side_label(sides: Sequence[ArmSide], *, explicit: ArmSide | None = None) -> str:
    if explicit is not None:
        return explicit
    unique = set(sides)
    if unique == {"left", "right"} or not unique:
        return "both"
    return next(iter(unique))


def sides_from_arm_tools(tool_names: Sequence[str]) -> tuple[ArmSide, ...]:
    sides: list[ArmSide] = []
    for name in tool_names:
        parts = name.split(".")
        if len(parts) >= 2 and parts[1] in ("left", "right"):
            side: ArmSide = parts[1]  # type: ignore[assignment]
            if side not in sides:
                sides.append(side)
    return tuple(sides)


@dataclass(frozen=True, slots=True)
class ToolCallOutcome:
    tool_name: str
    ok: bool
    detail: str
    transport_error: Exception | None = None


@dataclass(frozen=True, slots=True)
class ToolActionResult:
    action: str
    outcomes: tuple[ToolCallOutcome, ...]


class ToolActionRunner:
    """Runs slow arm recovery / free-drive tool RPCs on a background thread off the 60 Hz tick."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._in_flight: bool = False
        self._thread: threading.Thread | None = None
        self._result: ToolActionResult | None = None

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def launch(
        self,
        *,
        action: str,
        calls: Sequence[tuple[str, dict[str, Any]]],
        pre_stop_groups: Sequence[str],
        trace_id: str,
        stop_fn: Callable[[str, Sequence[str]], None],
        call_tool_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]],
        is_closed_fn: Callable[[], bool],
    ) -> bool:
        with self._lock:
            if self._in_flight or is_closed_fn():
                return False
            self._in_flight = True
            self._result = None
        call_list = tuple((name, dict(payload)) for name, payload in calls)
        stop_groups = tuple(pre_stop_groups)
        thread = threading.Thread(
            target=self._worker,
            args=(
                action,
                call_list,
                stop_groups,
                trace_id,
                stop_fn,
                call_tool_fn,
                is_closed_fn,
            ),
            name=f"teleop-tool-{action}",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return True

    def _worker(
        self,
        action: str,
        calls: tuple[tuple[str, dict[str, Any]], ...],
        pre_stop_groups: tuple[str, ...],
        trace_id: str,
        stop_fn: Callable[[str, Sequence[str]], None],
        call_tool_fn: Callable[[str, Mapping[str, Any]], dict[str, Any]],
        is_closed_fn: Callable[[], bool],
    ) -> None:
        outcomes: list[ToolCallOutcome] = []
        with trace_scope_cm(trace_id):
            if pre_stop_groups:
                try:
                    stop_fn("controlled_stop", pre_stop_groups)
                except Exception as exc:
                    if is_transport_error(exc):
                        outcomes.append(
                            ToolCallOutcome(
                                tool_name="stop",
                                ok=False,
                                detail=str(exc),
                                transport_error=exc,
                            )
                        )
                        with self._lock:
                            self._in_flight = False
                            if not is_closed_fn():
                                self._result = ToolActionResult(
                                    action=action, outcomes=tuple(outcomes)
                                )
                        return
                    logger.warning(
                        "Best-effort stop before %s ignored non-transport error: %s",
                        action,
                        exc,
                    )

            for tool_name, payload in calls:
                if is_closed_fn():
                    break
                try:
                    res = call_tool_fn(tool_name, payload)
                    msg = str(res.get("message") or "ok")
                    outcomes.append(
                        ToolCallOutcome(tool_name=tool_name, ok=True, detail=msg)
                    )
                except Exception as exc:
                    outcomes.append(
                        ToolCallOutcome(
                            tool_name=tool_name,
                            ok=False,
                            detail=str(exc),
                            transport_error=exc if is_transport_error(exc) else None,
                        )
                    )
                    if is_transport_error(exc):
                        break

        with self._lock:
            self._in_flight = False
            if not is_closed_fn():
                self._result = ToolActionResult(action=action, outcomes=tuple(outcomes))

    def drain_result(self) -> ToolActionResult | None:
        with self._lock:
            result = self._result
            self._result = None
            return result

    def join(self, *, timeout_s: float = 0.5) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)


def engage_clutch(
    session: Any, event: TriggerEvent, *, tick_s: float | None = None
) -> None:
    del tick_s
    sides = session._target_sides(event.side)
    transitioned = False
    if event.side is None:
        if not sides and (
            not session._global_pedal_clutched
            or (not session._hands_independent and session._hand_only_disengaged)
        ):
            transitioned = True
        session._global_pedal_clutched = True
        if not session._hands_independent:
            session._hand_only_disengaged = False
    for side in sides:
        mapper = session._arm_mappers[side]
        if not session._clutch_override[side] and mapper.state not in (
            "aligning",
            "engaged",
        ):
            transitioned = True
        session._clutch_override[side] = True
        if mapper.state != "engaged":
            mapper.begin_align()
    if transitioned:
        target = (
            "hand"
            if (
                session._arm_input is None
                and session._hand_input is not None
                and not session._hands_independent
            )
            else "arm"
        )
        session._emit_recording_marker(
            "clutch_engaged",
            {
                "side": side_label(sides, explicit=event.side),
                "target": target,
                "source": normalize_marker_source(event.source),
            },
        )


def release_clutch(
    session: Any, event: TriggerEvent, *, tick_s: float | None = None
) -> None:
    now_s = event.stamp_s if tick_s is None else tick_s
    sides = session._target_sides(event.side)
    transitioned = False
    for side in sides:
        mapper = session._arm_mappers[side]
        if session._clutch_override[side] or mapper.state in ("aligning", "engaged"):
            transitioned = True
        session._clutch_override[side] = False
        session.grip_released[side] = False
        mapper.set_clutched()
    if event.side is None:
        if not sides and (
            session._global_pedal_clutched
            or (not session._hands_independent and not session._hand_only_disengaged)
        ):
            transitioned = True
        session._global_pedal_clutched = False
        if not session._hands_independent:
            session._hand_only_disengaged = True
    else:
        session._global_pedal_clutched = any(session._clutch_override.values())

    include_hands = not session._hands_independent
    stop_groups = session._groups_for_sides(
        None if event.side is None else (event.side,),
        include_hands=include_hands,
    )
    if stop_groups or include_hands:
        requested = stop_groups or None
        try:
            stop_res = session.sink.stop("controlled_stop", groups=requested)
            verify_stop_confirmed(
                stop_res,
                level="controlled_stop",
                requested_groups=requested,
                allow_none=True,
            )
        except Exception as exc:
            session._hold.mark_motion_unknown(requested)
            if session._handle_sink_error(
                exc, tick_s=now_s, context="stop", sides=sides
            ):
                return
        else:
            session._hold.mark_motion_stopped(requested)
    if include_hands:
        session._reset_hand_retargeters(None if event.side is None else (event.side,))

    if transitioned:
        target = (
            "hand"
            if (
                session._arm_input is None
                and session._hand_input is not None
                and not session._hands_independent
            )
            else "arm"
        )
        session._emit_recording_marker(
            "clutch_paused",
            {
                "side": side_label(sides, explicit=event.side),
                "target": target,
                "source": normalize_marker_source(event.source),
            },
        )


def handle_trigger(
    session: Any, event: TriggerEvent, *, tick_s: float | None = None
) -> bool:
    """Process a single TriggerEvent without blocking on episode recording I/O.

    Returns False if the session stopped.
    """
    now_s = event.stamp_s if tick_s is None else tick_s
    kind = event.kind
    source = event.source or "trigger"

    if kind == "stop":
        session._write_sidecar_trigger(event)
        session._homing.cancel(reason="stop")
        session._clutch_all_locally()
        session._cancel_servo(only_if_in_flight=True)
        if session._connection_state == "connected":
            stop_groups = tuple(
                dict.fromkeys(
                    (*session._active_groups(), *session._hold.unstopped_groups)
                )
            )
            try:
                stop_res = session.sink.stop(
                    "controlled_stop", groups=stop_groups or None
                )
                verify_stop_confirmed(
                    stop_res,
                    level="controlled_stop",
                    requested_groups=stop_groups or None,
                    allow_none=True,
                )
            except Exception as exc:
                session._hold.mark_motion_unknown(stop_groups or None)
                logger.warning("Ignoring stop RPC error during shutdown: %s", exc)
            else:
                session._hold.mark_motion_stopped(None)
        session.phase = "stopped"
        session._record_event("INFO", source, "Trigger stop: stopping session")
        logger.info("Trigger %s (source=%s): stopping session", kind, event.source)
        return False

    if kind == "reconnect":
        session._write_sidecar_trigger(event)
        if session._connection_state == "connected":
            session._record_event("INFO", source, "Already connected to server")
        elif session._connection.in_flight:
            session._record_event("INFO", source, "Connect attempt already in flight")
        else:
            session._record_event(
                "INFO", source, f"Reconnecting to {session.config.target} now"
            )
            session._launch_connect_worker()
        return True

    if kind == "home_release":
        session._write_sidecar_trigger(event)
        outcome = session._homing.on_hold_released(now_s)
        if outcome is not None:
            session._handle_homing_outcome(outcome, tick_s=now_s)
        return True

    if kind == "hold_toggle":
        session._write_sidecar_trigger(event)
        if session._hold.is_inhibited:
            session.request_resume(reason=f"trigger:{source}")
        elif session._connection_state != "connected":
            session._record_event(
                "WARN",
                source,
                "Ignoring hold_toggle: server not connected (press 'x' to retry or 'q' to quit)",
            )
        else:
            session._cancel_servo(only_if_in_flight=True)
            session._hold.begin_immediate_hold(reason=f"trigger:{source}")
            session._apply_hold_in_step(now_s, force_stop=True)
        return True

    if session._connection_state != "connected":
        session._record_event(
            "WARN",
            source,
            f"Ignoring {kind}: server not connected (press 'x' to retry or 'q' to quit)",
        )
        return True

    if kind == "home_hold":
        session._write_sidecar_trigger(event)
        if session._hold.is_inhibited:
            session._record_event(
                "WARN", source, "Session is held; resume before Hold-to-Home"
            )
            return True
        if session._free_drive_active or session._pending_action == "TEACH ON":
            session._record_event(
                "WARN", source, "Exit teach mode (g) before Hold-to-Home"
            )
            return True
        if session._homing.on_hold_pressed(now_s):
            session._record_event(
                "INFO",
                source,
                f"Hold-to-Home arming (keep holding {session.config.home_hold_s:.2f}s)...",
            )
        return True

    if kind == "recover_arms":
        session._write_sidecar_trigger(event)
        session._cancel_homing(now_s, reason="recover_arms")
        if session._tool_runner.in_flight:
            session._record_event(
                "WARN",
                source,
                f"Action already in progress: {session._pending_action}",
            )
            return True
        session._clutch_arms_locally()
        recover_tools = session._matching_arm_tools("recover")
        if not recover_tools:
            session._record_event(
                "WARN", source, "No arm.*.recover tools exposed by workcell"
            )
            return True
        session._record_event(
            "INFO",
            source,
            f"Recovering arms ({', '.join(recover_tools)})...",
        )
        session._emit_recording_marker(
            "arm_recovery_started",
            {
                "side": side_label(sides_from_arm_tools(recover_tools)),
                "source": normalize_marker_source(source),
            },
        )
        session._launch_tool_worker(
            action="recover_arms",
            pending_label="RECOVERING",
            calls=[(name, {}) for name in recover_tools],
        )
        return True

    if kind == "teach_toggle":
        session._write_sidecar_trigger(event)
        session._cancel_homing(now_s, reason="teach_toggle")
        if session._tool_runner.in_flight:
            session._record_event(
                "WARN",
                source,
                f"Action already in progress: {session._pending_action}",
            )
            return True
        fd_tools = session._matching_arm_tools("free_drive")
        if not fd_tools:
            session._record_event(
                "WARN", source, "No arm.*.free_drive tools exposed by workcell"
            )
            return True
        if not session._free_drive_active:
            session._clutch_arms_locally()
            session._record_event(
                "INFO",
                source,
                f"Enabling teach mode ({', '.join(fd_tools)})...",
            )
            session._launch_tool_worker(
                action="teach_on",
                pending_label="TEACH ON",
                calls=[(name, {"data": True}) for name in fd_tools],
                pre_stop_groups=session._active_arm_groups(),
            )
        else:
            session._record_event(
                "INFO",
                source,
                f"Disabling teach mode ({', '.join(fd_tools)})...",
            )
            session._launch_tool_worker(
                action="teach_off",
                pending_label="TEACH OFF",
                calls=[(name, {"data": False}) for name in fd_tools],
            )
        return True

    if (
        session._free_drive_active or session._pending_action == "TEACH ON"
    ) and kind in (
        "clutch_hold",
        "clutch_toggle",
        "left_clutch_toggle",
        "right_clutch_toggle",
    ):
        session._record_event(
            "WARN", source, "Exit teach mode (g) before engaging arms"
        )
        return True

    if session._hold.is_inhibited and kind in (
        "clutch_hold",
        "clutch_toggle",
        "left_clutch_toggle",
        "right_clutch_toggle",
        "hand_clutch_toggle",
    ):
        session._record_event(
            "WARN", source, "Session is held; resume before engaging clutches"
        )
        return True

    # F5 / R09: Recording start/stop triggers enqueue ordered, run-identified intents
    # onto the single serialized recording worker without blocking the 60 Hz tick.
    if kind == "episode_start":
        payload = event.payload
        run_id = payload.get("run_id")
        extra_tags = payload.get("tags")
        extra_metadata = payload.get("metadata")
        enqueued = session._recording.enqueue_start_episode(
            run_id=str(run_id) if run_id is not None else None,
            extra_tags=extra_tags if isinstance(extra_tags, Mapping) else None,
            extra_metadata=(
                extra_metadata if isinstance(extra_metadata, Mapping) else None
            ),
            trigger_event=event,
        )
        if not enqueued:
            session._write_sidecar_trigger(event)
        return True

    if kind == "record_toggle":
        reason = event.payload.get("outcome_reason")
        session._recording.enqueue_toggle_recording(
            outcome="success",
            outcome_reason=str(reason) if reason is not None else None,
            trigger_event=event,
        )
        return True

    if session._homing.is_active and kind in (
        "clutch_hold",
        "clutch_release",
        "clutch_toggle",
        "left_clutch_toggle",
        "right_clutch_toggle",
        "hand_clutch_toggle",
    ):
        session._cancel_homing(now_s, reason=f"trigger:{kind}")

    session._write_sidecar_trigger(event)

    if kind == "clutch_hold":
        engage_clutch(session, event, tick_s=now_s)
    elif kind == "clutch_release":
        release_clutch(session, event, tick_s=now_s)
    elif kind == "clutch_toggle":
        sides = session._target_sides(event.side)
        if sides:
            engaged = any(
                session._clutch_override[s]
                or session._arm_mappers[s].state in ("aligning", "engaged")
                for s in sides
            )
        else:
            engaged = session.pedal_clutched
        if engaged:
            release_clutch(session, event, tick_s=now_s)
        else:
            engage_clutch(session, event, tick_s=now_s)
    elif kind in ("left_clutch_toggle", "right_clutch_toggle"):
        side: ArmSide = "left" if kind == "left_clutch_toggle" else "right"
        side_event = TriggerEvent(
            kind="clutch_toggle",
            stamp_s=event.stamp_s,
            side=side,
            source=event.source,
            payload=event.payload,
        )
        sides = session._target_sides(side)
        if sides:
            engaged = any(
                session._clutch_override[s]
                or session._arm_mappers[s].state in ("aligning", "engaged")
                for s in sides
            )
            if engaged:
                release_clutch(session, side_event, tick_s=now_s)
            else:
                engage_clutch(session, side_event, tick_s=now_s)
    elif kind == "hand_clutch_toggle":
        session._hands_independent = True
        hand_side_label = side_label(
            list(session.profile.hands.keys()), explicit=event.side
        )
        if session._hands_clutched:
            session._hands_clutched = False
            session._hand_only_disengaged = False
            session._emit_recording_marker(
                "clutch_engaged",
                {
                    "side": hand_side_label,
                    "target": "hand",
                    "source": normalize_marker_source(event.source),
                },
            )
        else:
            session._hands_clutched = True
            session._hand_only_disengaged = True
            hand_groups = session._active_hand_groups()
            if hand_groups:
                try:
                    stop_res = session.sink.stop("controlled_stop", groups=hand_groups)
                    verify_stop_confirmed(
                        stop_res,
                        level="controlled_stop",
                        requested_groups=hand_groups,
                        allow_none=True,
                    )
                except Exception as exc:
                    session._hold.mark_motion_unknown(hand_groups)
                    if session._handle_sink_error(
                        exc, tick_s=now_s, context="stop", clutch_arms=False
                    ):
                        return True
                else:
                    with session._telemetry_lock:
                        session._hand_active = {
                            side: False for side in session.profile.hands
                        }
                    session._hold.mark_motion_stopped(hand_groups)
            session._reset_hand_retargeters()
            session._emit_recording_marker(
                "clutch_paused",
                {
                    "side": hand_side_label,
                    "target": "hand",
                    "source": normalize_marker_source(event.source),
                },
            )
    elif kind == "takeover":
        try:
            epoch = session._connection.acquire_body_lease(
                mode="takeover",
                stop_on_takeover=True,
            )
            session.stats.lease_epoch = epoch
            session.stats.takeovers += 1
            active_groups = session._active_groups()
            if active_groups:
                session.sink.start_servo(
                    active_groups, ttl_s=session.config.servo_ttl_s
                )
            for mapper in session._arm_mappers.values():
                if mapper.state == "engaged":
                    mapper.begin_align()
            if session.recording_active or session.attached_run_id is not None:
                session._emit_recording_marker(
                    "takeover",
                    {"source": event.source, "lease_epoch": epoch},
                )
        except Exception as exc:
            session._handle_sink_error(exc, tick_s=now_s, context="takeover")
            return True
    elif kind == "episode_success":
        reason = event.payload.get("outcome_reason")
        session._recording.enqueue_stop_episode(
            outcome="success",
            outcome_reason=str(reason) if reason is not None else None,
        )
    elif kind == "episode_discard":
        reason = event.payload.get("outcome_reason")
        session._recording.enqueue_stop_episode(
            outcome="discard",
            outcome_reason=(str(reason) if reason is not None else "operator_discard"),
        )
    elif kind == "mode_next":
        session._emit_recording_marker(
            "mode_next",
            {"source": event.source, "payload": dict(event.payload)},
        )

    side_suffix = f" side={event.side}" if event.side is not None else ""
    session._record_event(
        "INFO",
        source,
        f"{kind}{side_suffix} -> arms={session.arm_states} hands={'HOLD' if session._hands_clutched else 'LIVE'}",
    )
    logger.info(
        "Trigger %s (source=%s side=%s) -> arms=%s hands_clutched=%s recording=%s",
        kind,
        event.source,
        event.side,
        session.arm_states,
        session._hands_clutched,
        session.recording_active,
    )
    return True
