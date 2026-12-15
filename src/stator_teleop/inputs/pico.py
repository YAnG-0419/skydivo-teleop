from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import logging
import math
import threading
import time
from typing import Any

from stator_teleop.core import (
    ArmInputSample,
    ArmSide,
    EventEntry,
    EventLevel,
    InputHealth,
    InputHealthStatus,
    TriggerEvent,
    TriggerKind,
)
from stator_teleop.mapping import (
    GripHysteresis,
    HeadingCalibrationEvent,
    PicoHeadingCalibrator,
    openxr_to_torso_pose,
)

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")

DEFAULT_PICO_BUTTON_MAP: dict[str, TriggerKind] = {
    "X": "record_toggle",
    "Y": "episode_discard",
}

DEFAULT_PICO_HOLD_MAP: dict[str, tuple[TriggerKind, TriggerKind]] = {
    "LEFT_TRIGGER": ("home_hold", "home_release"),
}

_PICO_TRIGGER_GETTERS: dict[str, str] = {
    "LEFT_TRIGGER": "get_left_trigger",
    "RIGHT_TRIGGER": "get_right_trigger",
}

_PICO_BUTTON_GETTERS: dict[str, str] = {
    "A": "get_A_button",
    "B": "get_B_button",
    "X": "get_X_button",
    "Y": "get_Y_button",
    "LEFT_MENU": "get_left_menu_button",
    "RIGHT_MENU": "get_right_menu_button",
    "LEFT_AXIS_CLICK": "get_left_axis_click",
    "RIGHT_AXIS_CLICK": "get_right_axis_click",
}

_HEADING_EVENT_MESSAGES: dict[HeadingCalibrationEvent, tuple[int, str]] = {
    "first_a_required": (
        logging.WARNING,
        "PICO heading not calibrated yet: face forward and press right A first (B recalibrates after initial A).",
    ),
    "a_held_at_start": (
        logging.WARNING,
        "PICO right A button was held at startup: release A, face forward, and press A to calibrate heading.",
    ),
    "grips_held": (
        logging.WARNING,
        "PICO heading capture blocked: release controller grips before pressing %s.",
    ),
    "invalid_head": (
        logging.WARNING,
        "PICO heading capture rejected: headset orientation missing or pitched too steeply; look forward and retry.",
    ),
    "captured_release_button": (
        logging.INFO,
        "PICO heading captured: release %s (with grips neutral) to engage.",
    ),
    "ready": (
        logging.INFO,
        "PICO heading calibration ready (press right B anytime to recalibrate).",
    ),
    "recalibrating": (
        logging.INFO,
        "PICO heading cleared: face forward and press right B to recalibrate.",
    ),
}

_HEADING_EVENT_CODES: dict[HeadingCalibrationEvent, str] = {
    "first_a_required": "PICO_HEADING_UNCALIBRATED",
    "a_held_at_start": "PICO_HEADING_UNCALIBRATED",
    "grips_held": "PICO_HEADING_CAPTURE_BLOCKED",
    "invalid_head": "PICO_HEADING_CAPTURE_BLOCKED",
    "captured_release_button": "PICO_HEADING_CAPTURED",
    "ready": "PICO_HEADING_CALIBRATED",
    "recalibrating": "PICO_HEADING_RECALIBRATING",
}

_SDK_LOCK = threading.Lock()
_SHARED_SDK: Any | None = None
_SHARED_SDK_REFCOUNT: int = 0
_SHARED_SDK_RECONNECTING: bool = False


def _acquire_shared_sdk() -> Any:
    global _SHARED_SDK, _SHARED_SDK_REFCOUNT
    with _SDK_LOCK:
        if _SHARED_SDK_REFCOUNT == 0:
            try:
                import xrobotoolkit_sdk as sdk_module
            except ImportError as exc:
                raise RuntimeError(
                    "xrobotoolkit_sdk is required for Pico adapters when no sdk is "
                    "injected. Install with: uv sync --extra pico"
                ) from exc
            sdk_module.init()
            _SHARED_SDK = sdk_module
        _SHARED_SDK_REFCOUNT += 1
        return _SHARED_SDK


def _release_shared_sdk() -> None:
    global _SHARED_SDK, _SHARED_SDK_REFCOUNT
    with _SDK_LOCK:
        if _SHARED_SDK_REFCOUNT <= 0:
            return
        _SHARED_SDK_REFCOUNT -= 1
        if _SHARED_SDK_REFCOUNT == 0 and _SHARED_SDK is not None:
            sdk = _SHARED_SDK
            _SHARED_SDK = None
            sdk.close()


def _trigger_shared_sdk_reconnect() -> bool:
    """Schedule a non-blocking close()+init() reconnect on the shared SDK."""
    global _SHARED_SDK_RECONNECTING
    with _SDK_LOCK:
        if _SHARED_SDK is None or _SHARED_SDK_REFCOUNT <= 0 or _SHARED_SDK_RECONNECTING:
            return False
        _SHARED_SDK_RECONNECTING = True

    def _worker() -> None:
        global _SHARED_SDK_RECONNECTING
        try:
            with _SDK_LOCK:
                sdk = _SHARED_SDK
                if sdk is None or _SHARED_SDK_REFCOUNT <= 0:
                    return
                logger.warning(
                    "No fresh PICO poses received; reconnecting xrobotoolkit_sdk..."
                )
                try:
                    sdk.close()
                except Exception as exc:
                    logger.warning("PICO SDK close during reconnect failed: %s", exc)
                try:
                    sdk.init()
                except Exception as exc:
                    logger.warning("PICO SDK init during reconnect failed: %s", exc)
        finally:
            with _SDK_LOCK:
                _SHARED_SDK_RECONNECTING = False

    thread = threading.Thread(target=_worker, name="pico-sdk-reconnect", daemon=True)
    thread.start()
    return True


class PicoArmInput:
    """Read-only Pico VR controller arm input adapter over xrobotoolkit_sdk."""

    def __init__(
        self,
        sdk: Any | None = None,
        sides: Sequence[ArmSide] = ("left", "right"),
        operator_frame: str = "torso",
        low: float = 0.35,
        high: float = 0.65,
        stale_timeout_s: float = 0.35,
        calibrate_heading: bool = False,
        ignore_grip: bool = False,
        reconnect_interval_s: float | None = None,
    ) -> None:
        if not operator_frame:
            raise ValueError("operator_frame must be non-empty")
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")
        resolved_reconnect = (
            (3.0 if sdk is None else 0.0)
            if reconnect_interval_s is None
            else float(reconnect_interval_s)
        )
        if not math.isfinite(resolved_reconnect) or resolved_reconnect < 0.0:
            raise ValueError("reconnect_interval_s must be finite and >= 0.0")

        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown arm side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)

        self._injected_sdk: Any | None = sdk
        self._sdk: Any | None = sdk
        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)
        self._operator_frame = operator_frame
        self._stale_timeout_s = float(stale_timeout_s)
        self._ignore_grip = bool(ignore_grip)
        self._reconnect_interval_s = resolved_reconnect
        self._hysteresis: dict[ArmSide, GripHysteresis] = {
            side: GripHysteresis(
                low=low,
                high=high,
                stale_timeout_s=stale_timeout_s,
            )
            for side in self._sides
        }
        self._heading: PicoHeadingCalibrator | None = (
            PicoHeadingCalibrator(grip_neutral_threshold=low)
            if calibrate_heading
            else None
        )
        self._started = False
        self._last_stamp_ns: int = 0
        self._last_fresh_s: float | None = None
        self._last_poll_s: float | None = None
        self._last_reconnect_s: float | None = None
        self._latest_samples: dict[ArmSide, ArmInputSample] = {}
        self._heading_prompt_logged: bool = False
        self._diag_lock = threading.Lock()
        self._sdk_stale: bool = True
        self._reconnecting: bool = False
        self._disconnected_announced: bool = False
        self._error_count: int = 0
        self._last_error: str | None = None
        self._side_tracking_ok: dict[ArmSide, bool] = {
            side: False for side in self._sides
        }
        self._side_read_count: dict[ArmSide, int] = {side: 0 for side in self._sides}
        self._side_dropped_count: dict[ArmSide, int] = {side: 0 for side in self._sides}
        self._side_stamps: dict[ArmSide, deque[float]] = {
            side: deque(maxlen=32) for side in self._sides
        }
        self._side_last_stamp_s: dict[ArmSide, float | None] = {
            side: None for side in self._sides
        }
        self._events: deque[EventEntry] = deque(maxlen=64)

    @property
    def name(self) -> str:
        return "pico"

    @property
    def heading_ready(self) -> bool:
        return True if self._heading is None else self._heading.ready

    def start(self) -> None:
        if not self._started:
            if self._injected_sdk is None:
                self._sdk = _acquire_shared_sdk()
            else:
                self._sdk = self._injected_sdk
                self._sdk.init()
            self._started = True

        self._last_stamp_ns = 0
        self._last_fresh_s = None
        self._last_poll_s = None
        self._last_reconnect_s = None
        self._latest_samples.clear()
        self._heading_prompt_logged = False
        with self._diag_lock:
            self._sdk_stale = True
            self._reconnecting = False
            self._disconnected_announced = False
            self._error_count = 0
            self._last_error = None
            self._side_tracking_ok = {side: False for side in self._sides}
            self._side_read_count = {side: 0 for side in self._sides}
            self._side_dropped_count = {side: 0 for side in self._sides}
            self._side_stamps = {side: deque(maxlen=32) for side in self._sides}
            self._side_last_stamp_s = {side: None for side in self._sides}
            self._events.clear()
        for hyst in self._hysteresis.values():
            hyst.reset()
        if self._heading is not None:
            self._heading.reset()

    def _emit_event(self, level: EventLevel, code: str, message: str) -> None:
        now_ns = time.time_ns()
        entry = EventEntry(
            timestamp_s=now_ns * 1e-9,
            level=level,
            source=self.name,
            message=message,
            code=code,
            timestamp_ns=now_ns,
        )
        with self._diag_lock:
            self._events.append(entry)

    def drain_events(self) -> list[EventEntry]:
        """Drain structured PICO lifecycle/heading events without blocking."""
        with self._diag_lock:
            if not self._events:
                return []
            out = list(self._events)
            self._events.clear()
            return out

    def _is_reconnecting(self) -> bool:
        with self._diag_lock:
            if self._reconnecting:
                return True
        if self._injected_sdk is None:
            with _SDK_LOCK:
                return _SHARED_SDK_RECONNECTING
        return False

    def _mark_all_stale(self) -> None:
        self._latest_samples.clear()
        with self._diag_lock:
            self._sdk_stale = True
            for side in self._sides:
                self._side_tracking_ok[side] = False
            should_announce = not self._disconnected_announced
            self._disconnected_announced = True
        if should_announce:
            self._emit_event(
                "WARN",
                "PICO_DISCONNECTED",
                "PICO stream disconnected (no fresh poses)",
            )
        for hyst in self._hysteresis.values():
            hyst.mark_stale()

    def _maybe_reconnect(self, now_f: float) -> None:
        if self._reconnect_interval_s <= 0.0:
            return
        if self._last_reconnect_s is None:
            self._last_reconnect_s = now_f
            return
        if (now_f - self._last_reconnect_s) < self._reconnect_interval_s:
            return
        self._last_reconnect_s = now_f
        self._last_stamp_ns = 0
        if self._injected_sdk is None:
            if _trigger_shared_sdk_reconnect():
                self._emit_event(
                    "WARN",
                    "PICO_RECONNECTING",
                    "No fresh PICO poses received; reconnecting xrobotoolkit_sdk",
                )
        elif self._sdk is not None:
            self._emit_event(
                "WARN",
                "PICO_RECONNECTING",
                "No fresh PICO poses received; reconnecting PICO SDK",
            )
            with self._diag_lock:
                self._reconnecting = True
            try:
                try:
                    self._sdk.close()
                except Exception as exc:
                    with self._diag_lock:
                        self._error_count += 1
                        self._last_error = f"SDK close failed: {exc}"
                    logger.warning("PICO SDK close during reconnect failed: %s", exc)
                try:
                    self._sdk.init()
                except Exception as exc:
                    with self._diag_lock:
                        self._error_count += 1
                        self._last_error = f"SDK init failed: {exc}"
                    logger.warning("PICO SDK init during reconnect failed: %s", exc)
            finally:
                with self._diag_lock:
                    self._reconnecting = False

    def _reset_all_hysteresis(self) -> None:
        for hyst in self._hysteresis.values():
            hyst.reset()

    def _read_raw_grip(self, side: ArmSide) -> float | None:
        if self._ignore_grip:
            return 0.0
        raw_grip_obj = (
            self._sdk.get_left_grip() if side == "left" else self._sdk.get_right_grip()
        )
        return None if raw_grip_obj is None else float(raw_grip_obj)

    def _log_heading_event(
        self, event: HeadingCalibrationEvent, active_key: str
    ) -> None:
        level, msg = _HEADING_EVENT_MESSAGES[event]
        formatted = msg % active_key if "%s" in msg else msg
        logger.log(level, "%s", formatted)
        ev_level: EventLevel = "WARN" if level >= logging.WARNING else "INFO"
        code = _HEADING_EVENT_CODES.get(event, "PICO_HEADING_EVENT")
        self._emit_event(ev_level, code, formatted)

    def _update_heading(self, raw_grips: Mapping[ArmSide, float | None]) -> bool:
        assert self._heading is not None
        assert self._sdk is not None
        a_down = bool(self._sdk.get_A_button())
        b_down = bool(self._sdk.get_B_button())
        grip_values = tuple(
            float("nan") if raw_grips[side] is None else raw_grips[side]
            for side in self._sides
        )

        head_quat: tuple[float, float, float, float] | None = None
        raw_head = self._sdk.get_headset_pose()
        if raw_head is not None:
            try:
                head_pose = openxr_to_torso_pose(
                    raw_head, frame_id=self._operator_frame
                )
            except (TypeError, ValueError):
                head_quat = None
            else:
                head_quat = (head_pose.qx, head_pose.qy, head_pose.qz, head_pose.qw)

        event = self._heading.observe(a_down, b_down, grip_values, head_quat)
        if event is not None:
            self._log_heading_event(event, self._heading.active_key)
        return self._heading.ready

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        if self._sdk is None:
            raise RuntimeError("PicoArmInput is not started; call start() first")
        if not math.isfinite(now_s):
            self._mark_all_stale()
            return {}

        if self._heading is not None and not self._heading_prompt_logged:
            self._heading_prompt_logged = True
            prompt_msg = (
                "PICO heading calibration enabled: face forward with grips released "
                "and press right A."
            )
            logger.info("%s", prompt_msg)
            self._emit_event("INFO", "PICO_HEADING_PROMPT", prompt_msg)

        now_f = float(now_s)
        with self._diag_lock:
            self._last_poll_s = now_f
        stamp_ns = int(self._sdk.get_time_stamp_ns())
        if stamp_ns <= 0 or stamp_ns <= self._last_stamp_ns:
            if (
                self._last_fresh_s is None
                or now_f < self._last_fresh_s
                or (now_f - self._last_fresh_s) > self._stale_timeout_s
            ):
                self._mark_all_stale()
                self._maybe_reconnect(now_f)
                return {}
            if not self.heading_ready:
                return {}
            return dict(self._latest_samples)

        self._last_stamp_ns = stamp_ns
        self._last_fresh_s = now_f
        self._last_reconnect_s = now_f
        with self._diag_lock:
            was_disconnected = self._disconnected_announced
            self._sdk_stale = False
            self._disconnected_announced = False
        if was_disconnected:
            self._emit_event("INFO", "PICO_RECONNECTED", "PICO stream reconnected")

        raw_grips = {side: self._read_raw_grip(side) for side in self._sides}
        if self._heading is not None and not self._update_heading(raw_grips):
            self._latest_samples.clear()
            self._reset_all_hysteresis()
            return {}

        samples: dict[ArmSide, ArmInputSample] = {}
        for side in self._sides:
            raw_pose = (
                self._sdk.get_left_controller_pose()
                if side == "left"
                else self._sdk.get_right_controller_pose()
            )
            if raw_pose is None:
                self._hysteresis[side].mark_stale()
                with self._diag_lock:
                    self._side_tracking_ok[side] = False
                    self._side_dropped_count[side] = (
                        self._side_dropped_count.get(side, 0) + 1
                    )
                continue
            try:
                pose = openxr_to_torso_pose(raw_pose, frame_id=self._operator_frame)
            except (TypeError, ValueError):
                self._hysteresis[side].mark_stale()
                with self._diag_lock:
                    self._side_tracking_ok[side] = False
                    self._side_dropped_count[side] = (
                        self._side_dropped_count.get(side, 0) + 1
                    )
                continue

            if self._heading is not None:
                pose = self._heading.transform_pose(pose)

            raw_grip = raw_grips[side]
            if raw_grip is None:
                gripped = self._hysteresis[side].update(float("nan"), now_f)
            else:
                gripped = self._hysteresis[side].update(raw_grip, now_f)

            with self._diag_lock:
                self._side_tracking_ok[side] = True
                self._side_read_count[side] = self._side_read_count.get(side, 0) + 1
                self._side_last_stamp_s[side] = now_f
                self._side_stamps.setdefault(side, deque(maxlen=32)).append(now_f)

            samples[side] = ArmInputSample(
                side=side,
                pose=pose,
                gripped=gripped,
                stamp_s=now_f,
                raw_grip=raw_grip,
            )
        self._latest_samples = dict(samples)
        return samples

    def diagnostics(self) -> dict[ArmSide, InputHealth]:
        """Return per-side read-only health snapshots without blocking I/O."""
        reconnecting = self._is_reconnecting()
        heading_uncalibrated = self._heading is not None and not self._heading.ready
        with self._diag_lock:
            started = self._started
            sdk_stale = self._sdk_stale
            last_fresh = self._last_fresh_s
            last_poll = self._last_poll_s
            error_count = self._error_count
            last_error = self._last_error
            tracking_by_side = dict(self._side_tracking_ok)
            reads_by_side = dict(self._side_read_count)
            dropped_by_side = dict(self._side_dropped_count)
            last_stamp_by_side = dict(self._side_last_stamp_s)
            stamps_by_side = {
                side: tuple(stamps) for side, stamps in self._side_stamps.items()
            }

        disconnected = (
            not started
            or sdk_stale
            or last_fresh is None
            or (
                last_poll is not None
                and (
                    last_poll < last_fresh
                    or (last_poll - last_fresh) > self._stale_timeout_s
                )
            )
        )

        out: dict[ArmSide, InputHealth] = {}
        for side in self._sides:
            status: InputHealthStatus
            if reconnecting:
                status = "RECONNECTING"
            elif disconnected:
                status = "DISCONNECTED"
            elif heading_uncalibrated:
                status = "UNCALIBRATED"
            elif not tracking_by_side.get(side, False):
                status = "TRACKING_LOST"
            else:
                status = "READY"

            stale = status in ("DISCONNECTED", "RECONNECTING", "TRACKING_LOST")
            side_stamp = last_stamp_by_side.get(side)
            ref_stamp = (
                last_fresh
                if status == "UNCALIBRATED" and side_stamp is None
                else side_stamp
            )
            sample_age_s: float | None = None
            if ref_stamp is not None and last_poll is not None:
                sample_age_s = max(0.0, last_poll - ref_stamp)

            hz = 0.0
            stamps = stamps_by_side.get(side, ())
            if not stale and len(stamps) >= 2:
                span = stamps[-1] - stamps[0]
                if span > 0.0:
                    hz = (len(stamps) - 1) / span

            out[side] = InputHealth(
                device=self.name,
                side=side,
                alive=started,
                hz=hz,
                sample_age_s=sample_age_s,
                stale=stale,
                read_count=reads_by_side.get(side, 0),
                error_count=error_count,
                glitch_count=0,
                dropped_count=dropped_by_side.get(side, 0),
                last_error=last_error,
                status=status,
            )
        return out

    def close(self) -> None:
        if self._started:
            if self._injected_sdk is None:
                self._sdk = None
                _release_shared_sdk()
            elif self._sdk is not None:
                self._sdk.close()
        self._started = False
        self._last_stamp_ns = 0
        self._last_fresh_s = None
        self._last_poll_s = None
        self._last_reconnect_s = None
        self._latest_samples.clear()
        self._heading_prompt_logged = False
        with self._diag_lock:
            self._sdk_stale = True
            self._reconnecting = False
            self._disconnected_announced = False
            self._side_tracking_ok = {side: False for side in self._sides}
        self._reset_all_hysteresis()
        if self._heading is not None:
            self._heading.reset()


class PicoTriggerSource:
    """Read-only non-blocking trigger source reading PICO VR buttons and analog triggers."""

    def __init__(
        self,
        sdk: Any | None = None,
        button_map: Mapping[str, TriggerKind] | None = None,
        *,
        hold_map: Mapping[str, tuple[TriggerKind, TriggerKind]] | None = None,
        trigger_low: float = 0.35,
        trigger_high: float = 0.65,
        stale_timeout_s: float = 0.35,
    ) -> None:
        raw_map = DEFAULT_PICO_BUTTON_MAP if button_map is None else button_map
        normalized: dict[str, TriggerKind] = {}
        for btn, kind in raw_map.items():
            key = str(btn).strip().upper()
            if key not in _PICO_BUTTON_GETTERS:
                supported = ", ".join(sorted(_PICO_BUTTON_GETTERS))
                raise ValueError(f"Unknown PICO button {btn!r}; supported: {supported}")
            normalized[key] = kind

        raw_hold = DEFAULT_PICO_HOLD_MAP if hold_map is None else hold_map
        normalized_hold: dict[str, tuple[TriggerKind, TriggerKind]] = {}
        for trig, pair in raw_hold.items():
            key = str(trig).strip().upper()
            if key not in _PICO_TRIGGER_GETTERS:
                supported = ", ".join(sorted(_PICO_TRIGGER_GETTERS))
                raise ValueError(
                    f"Unknown PICO analog trigger {trig!r}; supported: {supported}"
                )
            press_kind, release_kind = pair
            normalized_hold[key] = (press_kind, release_kind)

        if (
            not math.isfinite(trigger_low)
            or not math.isfinite(trigger_high)
            or not (0.0 <= trigger_low < trigger_high <= 1.0)
        ):
            raise ValueError(
                "trigger_low and trigger_high must be finite with 0.0 <= trigger_low < trigger_high <= 1.0"
            )
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")

        self._injected_sdk: Any | None = sdk
        self._sdk: Any | None = sdk
        self._button_map: dict[str, TriggerKind] = normalized
        self._hold_map: dict[str, tuple[TriggerKind, TriggerKind]] = normalized_hold
        self._trigger_low = float(trigger_low)
        self._trigger_high = float(trigger_high)
        self._stale_timeout_s = float(stale_timeout_s)
        self._started = False
        self._last_stamp_ns: int = 0
        self._last_fresh_s: float | None = None
        self._prev_pressed: dict[str, bool] = {btn: True for btn in self._button_map}
        self._trigger_armed: dict[str, bool] = {trig: False for trig in self._hold_map}
        self._trigger_active: dict[str, bool] = {trig: False for trig in self._hold_map}

    @property
    def name(self) -> str:
        return "pico"

    def start(self) -> None:
        if not self._started:
            if self._injected_sdk is None:
                self._sdk = _acquire_shared_sdk()
            else:
                self._sdk = self._injected_sdk
                self._sdk.init()
            self._started = True

        self._last_stamp_ns = 0
        self._last_fresh_s = None
        self._prev_pressed = {btn: True for btn in self._button_map}
        self._trigger_armed = {trig: False for trig in self._hold_map}
        self._trigger_active = {trig: False for trig in self._hold_map}

    def _release_active_holds(self, now_f: float, *, reason: str) -> list[TriggerEvent]:
        events: list[TriggerEvent] = []
        for trig, (_, release_kind) in self._hold_map.items():
            if self._trigger_active.get(trig, False):
                self._trigger_active[trig] = False
                self._trigger_armed[trig] = False
                events.append(
                    TriggerEvent(
                        kind=release_kind,
                        stamp_s=now_f,
                        side=None,
                        source=self.name,
                        payload={"trigger": trig, "reason": reason},
                    )
                )
        return events

    def poll(self, now_s: float) -> list[TriggerEvent]:
        if not self._started or self._sdk is None or not math.isfinite(now_s):
            return []

        now_f = float(now_s)
        stamp_ns = int(self._sdk.get_time_stamp_ns())
        if stamp_ns <= 0 or stamp_ns <= self._last_stamp_ns:
            if any(self._trigger_active.values()) and (
                self._last_fresh_s is None
                or now_f < self._last_fresh_s
                or (now_f - self._last_fresh_s) > self._stale_timeout_s
            ):
                return self._release_active_holds(now_f, reason="stale")
            return []
        self._last_stamp_ns = stamp_ns
        self._last_fresh_s = now_f

        events: list[TriggerEvent] = []
        for btn, kind in self._button_map.items():
            getter = getattr(self._sdk, _PICO_BUTTON_GETTERS[btn], None)
            if not callable(getter):
                continue
            pressed = bool(getter())
            was_pressed = self._prev_pressed.get(btn, True)
            self._prev_pressed[btn] = pressed
            if pressed and not was_pressed:
                events.append(
                    TriggerEvent(
                        kind=kind,
                        stamp_s=now_f,
                        side=None,
                        source=self.name,
                        payload={"button": btn},
                    )
                )

        for trig, (press_kind, release_kind) in self._hold_map.items():
            getter = getattr(self._sdk, _PICO_TRIGGER_GETTERS[trig], None)
            if not callable(getter):
                continue
            raw_obj = getter()
            raw_val: float | None = None
            if raw_obj is not None:
                try:
                    candidate = float(raw_obj)
                except (TypeError, ValueError):
                    candidate = float("nan")
                if math.isfinite(candidate):
                    raw_val = candidate
            if raw_val is None:
                if self._trigger_active.get(trig, False):
                    self._trigger_active[trig] = False
                    self._trigger_armed[trig] = False
                    events.append(
                        TriggerEvent(
                            kind=release_kind,
                            stamp_s=now_f,
                            side=None,
                            source=self.name,
                            payload={"trigger": trig, "value": None},
                        )
                    )
                continue
            if not self._trigger_armed.get(trig, False):
                if raw_val <= self._trigger_low:
                    self._trigger_armed[trig] = True
                continue
            if not self._trigger_active.get(trig, False):
                if raw_val >= self._trigger_high:
                    self._trigger_active[trig] = True
                    events.append(
                        TriggerEvent(
                            kind=press_kind,
                            stamp_s=now_f,
                            side=None,
                            source=self.name,
                            payload={"trigger": trig, "value": raw_val},
                        )
                    )
            elif raw_val <= self._trigger_low:
                self._trigger_active[trig] = False
                events.append(
                    TriggerEvent(
                        kind=release_kind,
                        stamp_s=now_f,
                        side=None,
                        source=self.name,
                        payload={"trigger": trig, "value": raw_val},
                    )
                )
        return events

    def close(self) -> None:
        if self._started:
            if self._injected_sdk is None:
                self._sdk = None
                _release_shared_sdk()
            elif self._sdk is not None:
                self._sdk.close()
        self._started = False
        self._last_stamp_ns = 0
        self._last_fresh_s = None
        self._prev_pressed = {btn: True for btn in self._button_map}
        self._trigger_armed = {trig: False for trig in self._hold_map}
        self._trigger_active = {trig: False for trig in self._hold_map}
