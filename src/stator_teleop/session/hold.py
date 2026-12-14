"""PackML hold and remote motion-stop confirmation state machine.

Separates hold confirmation semantics from the 60 Hz TeleopSession step loop
and ensures ``motion_stopped=True`` is never reported unless remote motion was
either never started or explicitly confirmed stopped by ``sink.stop()``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import threading
import time
from typing import Any, Literal

from stator_teleop.session.control_bridge import (
    DEFAULT_HOLD_TIMEOUT_S,
    utc_now_rfc3339,
)

HoldState = Literal["running", "holding", "held", "hold_failed"]
MotionState = Literal["confirmed_stopped", "active", "unknown"]


@dataclass(frozen=True, slots=True)
class HoldApplyRequest:
    """Snapshot of a pending hold request for the control-loop thread to apply."""

    generation: int
    reason: str | None
    request_id: str | None
    was_motion_stopped: bool


class HoldController:
    """Thread-safe PackML HOLD / UNHOLD confirmation state machine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._generation: int = 0
        self._state: HoldState = "running"
        self._unscoped_motion_state: MotionState = "confirmed_stopped"
        self._active_groups: set[str] = set()
        self._unknown_groups: set[str] = set()
        self._reason: str | None = None
        self._request_id: str | None = None
        self._error: str | None = None
        self._updated_at: str = utc_now_rfc3339()
        self._confirmed_at: str | None = None

    def _derive_motion_state_locked(self) -> MotionState:
        if self._unscoped_motion_state == "unknown" or self._unknown_groups:
            return "unknown"
        if self._unscoped_motion_state == "active" or self._active_groups:
            return "active"
        return "confirmed_stopped"

    @property
    def state(self) -> HoldState:
        with self._lock:
            return self._state

    @property
    def motion_state(self) -> MotionState:
        with self._lock:
            return self._derive_motion_state_locked()

    @property
    def unstopped_groups(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._active_groups | self._unknown_groups)

    @property
    def held(self) -> bool:
        with self._lock:
            return self._state == "held"

    @property
    def motion_stopped(self) -> bool:
        with self._lock:
            return self._derive_motion_state_locked() == "confirmed_stopped"

    @property
    def is_inhibited(self) -> bool:
        """True while a hold is pending, confirmed, or failed-unconfirmed."""
        with self._lock:
            return self._state in ("holding", "held", "hold_failed")

    @property
    def needs_apply(self) -> bool:
        """True while the control loop must execute a remote stop confirmation."""
        with self._lock:
            return self._state == "holding"

    def mark_motion_active(self, groups: Sequence[str] | None = None) -> None:
        with self._lock:
            prev = self._derive_motion_state_locked()
            if groups is None:
                self._unscoped_motion_state = "active"
            else:
                for group in groups:
                    self._unknown_groups.discard(group)
                    self._active_groups.add(group)
            if self._derive_motion_state_locked() != prev:
                self._updated_at = utc_now_rfc3339()

    def mark_motion_stopped(self, groups: Sequence[str] | None = None) -> None:
        with self._lock:
            prev = self._derive_motion_state_locked()
            if groups is None:
                self._active_groups.clear()
                self._unknown_groups.clear()
                self._unscoped_motion_state = "confirmed_stopped"
            else:
                for group in groups:
                    self._active_groups.discard(group)
                    self._unknown_groups.discard(group)
            if self._derive_motion_state_locked() != prev:
                self._updated_at = utc_now_rfc3339()

    def mark_motion_unknown(self, groups: Sequence[str] | None = None) -> None:
        with self._lock:
            prev = self._derive_motion_state_locked()
            if groups is None:
                self._unscoped_motion_state = "unknown"
            else:
                for group in groups:
                    self._active_groups.discard(group)
                    self._unknown_groups.add(group)
            if self._derive_motion_state_locked() != prev:
                self._updated_at = utc_now_rfc3339()

    def on_transport_drop(self, *, error: str, was_active: bool = False) -> None:
        """Update remote stop certainty and fail any in-flight hold on transport drop."""
        with self._cond:
            now_rfc = utc_now_rfc3339()
            if self._active_groups:
                self._unknown_groups.update(self._active_groups)
                self._active_groups.clear()
            if self._derive_motion_state_locked() != "confirmed_stopped" or was_active:
                self._unscoped_motion_state = "unknown"
                self._updated_at = now_rfc
            if self._state == "holding":
                self._unscoped_motion_state = "unknown"
                self._state = "hold_failed"
                self._error = (
                    f"transport disconnected without remote stop confirmation: {error}"
                )
                self._updated_at = now_rfc
                self._cond.notify_all()

    def on_session_closed(self) -> None:
        """Finalize hold state on session close without fabricating stop confirmation."""
        with self._cond:
            now_rfc = utc_now_rfc3339()
            self._updated_at = now_rfc
            current_motion = self._derive_motion_state_locked()
            if self._state == "holding":
                if current_motion == "confirmed_stopped":
                    self._state = "held"
                    self._error = None
                    self._confirmed_at = now_rfc
                else:
                    self._unknown_groups.update(self._active_groups)
                    self._active_groups.clear()
                    self._unscoped_motion_state = "unknown"
                    self._state = "hold_failed"
                    self._error = "session closed without remote stop confirmation"
                self._cond.notify_all()
            elif current_motion == "active":
                self._unknown_groups.update(self._active_groups)
                self._active_groups.clear()
                if self._unscoped_motion_state == "active":
                    self._unscoped_motion_state = "unknown"

    def control_status(
        self,
        recording_status: tuple[bool, str | None, str | None],
    ) -> dict[str, Any]:
        """Return thread-safe status payload for ``GET /v1/session/status``."""
        with self._lock:
            held = self._state == "held"
            motion_stopped = self._derive_motion_state_locked() == "confirmed_stopped"
            updated_at = self._updated_at
        rec_active, active_run_id, active_episode_uuid = recording_status
        return {
            "ok": True,
            "held": held,
            "motion_stopped": motion_stopped,
            "recording_active": rec_active,
            "active_run_id": active_run_id,
            "active_episode_uuid": active_episode_uuid,
            "updated_at": updated_at,
        }

    def begin_apply(self) -> HoldApplyRequest | None:
        """Snapshot an in-flight hold request for the control loop to execute."""
        with self._lock:
            if self._state != "holding":
                return None
            return HoldApplyRequest(
                generation=self._generation,
                reason=self._reason,
                request_id=self._request_id,
                was_motion_stopped=(
                    self._derive_motion_state_locked() == "confirmed_stopped"
                ),
            )

    def begin_immediate_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> HoldApplyRequest | None:
        """Transition into ``holding`` from the control-loop thread without blocking."""
        with self._cond:
            if (
                self._state == "held"
                and self._derive_motion_state_locked() == "confirmed_stopped"
            ):
                return None
            self._generation += 1
            self._state = "holding"
            self._reason = reason
            self._request_id = request_id
            self._error = None
            self._updated_at = utc_now_rfc3339()
            return HoldApplyRequest(
                generation=self._generation,
                reason=self._reason,
                request_id=self._request_id,
                was_motion_stopped=(
                    self._derive_motion_state_locked() == "confirmed_stopped"
                ),
            )

    def confirm_hold(self, generation: int) -> bool:
        """Confirm that remote motion is stopped for the matching hold generation."""
        with self._cond:
            if self._generation != generation or self._state != "holding":
                return False
            now_rfc = utc_now_rfc3339()
            self._active_groups.clear()
            self._unknown_groups.clear()
            self._unscoped_motion_state = "confirmed_stopped"
            self._updated_at = now_rfc
            self._state = "held"
            self._error = None
            self._confirmed_at = now_rfc
            self._cond.notify_all()
            return True

    def fail_hold(self, generation: int, *, error: str) -> bool:
        """Record a failed remote stop confirmation and wake any waiting caller."""
        with self._cond:
            if self._generation != generation or self._state != "holding":
                return False
            now_rfc = utc_now_rfc3339()
            self._unscoped_motion_state = "unknown"
            self._updated_at = now_rfc
            self._state = "hold_failed"
            self._error = error
            self._cond.notify_all()
            return True

    def request_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
        timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
        is_loop_connected: Callable[[], bool],
        is_idle_or_stopped: Callable[[], bool],
        clutch_all_locally: Callable[[], None],
        recording_status: Callable[[], tuple[bool, str | None, str | None]],
        on_offline_confirmed: Callable[[str | None, str | None], None],
        on_offline_failed: Callable[[str], None],
    ) -> dict[str, Any]:
        """Request a confirmed PackML hold and wait for control-loop acknowledgement."""
        with self._cond:
            if (
                self._state == "held"
                and self._derive_motion_state_locked() == "confirmed_stopped"
            ):
                confirmed_at = self._confirmed_at or self._updated_at
                eff_rec, eff_run_id, _ = recording_status()
                return {
                    "ok": True,
                    "held": True,
                    "motion_stopped": True,
                    "confirmed_at": confirmed_at,
                    "recording_active": eff_rec,
                    "active_run_id": eff_run_id,
                }

            needs_loop_ack = is_loop_connected()
            idle_or_stopped = is_idle_or_stopped()

            if not needs_loop_ack:
                now_rfc = utc_now_rfc3339()
                self._reason = reason
                self._request_id = request_id
                self._updated_at = now_rfc
                if (
                    idle_or_stopped
                    and self._derive_motion_state_locked() == "confirmed_stopped"
                ):
                    clutch_all_locally()
                    self._generation += 1
                    self._state = "held"
                    self._error = None
                    self._confirmed_at = now_rfc
                    self._cond.notify_all()
                    eff_rec, eff_run_id, _ = recording_status()
                    offline_outcome = "confirmed"
                    err_msg = ""
                else:
                    if idle_or_stopped:
                        clutch_all_locally()
                    self._generation += 1
                    self._state = "hold_failed"
                    err_msg = (
                        "session closed without remote stop confirmation"
                        if idle_or_stopped
                        else "transport disconnected without remote stop confirmation"
                    )
                    self._error = err_msg
                    self._cond.notify_all()
                    eff_rec = False
                    eff_run_id = None
                    offline_outcome = "failed"
            else:
                offline_outcome = ""
                err_msg = ""
                now_rfc = ""
                eff_rec = False
                eff_run_id = None
                if self._state != "holding":
                    self._generation += 1
                    self._state = "holding"
                    self._error = None
                self._reason = reason
                self._request_id = request_id
                req_gen = self._generation

        if offline_outcome == "confirmed":
            on_offline_confirmed(reason, request_id)
            return {
                "ok": True,
                "held": True,
                "motion_stopped": True,
                "confirmed_at": now_rfc,
                "recording_active": eff_rec,
                "active_run_id": eff_run_id,
            }
        if offline_outcome == "failed":
            on_offline_failed(err_msg)
            return {
                "ok": False,
                "held": False,
                "motion_stopped": False,
                "error": err_msg,
                "status_code": 503,
            }

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._state == "holding" and self._generation == req_gen:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            if (
                self._state == "held"
                and self._derive_motion_state_locked() == "confirmed_stopped"
            ):
                confirmed_at = self._confirmed_at or self._updated_at
                eff_rec, eff_run_id, _ = recording_status()
                return {
                    "ok": True,
                    "held": True,
                    "motion_stopped": True,
                    "confirmed_at": confirmed_at,
                    "recording_active": eff_rec,
                    "active_run_id": eff_run_id,
                }
            if self._state == "hold_failed":
                return {
                    "ok": False,
                    "held": False,
                    "motion_stopped": False,
                    "error": self._error or "remote stop confirmation failed",
                    "status_code": 503,
                }
            if self._generation != req_gen:
                return {
                    "ok": False,
                    "held": False,
                    "motion_stopped": False,
                    "error": "hold request superseded before confirmation",
                    "status_code": 503,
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
        recording_status: Callable[[], tuple[bool, str | None, str | None]],
        on_resumed: Callable[[str | None, str | None], None],
    ) -> dict[str, Any]:
        """Clear an active or failed hold while keeping clutches disengaged."""
        with self._cond:
            was_held = self._state != "running"
            self._generation += 1
            self._state = "running"
            self._reason = None
            self._request_id = None
            self._error = None
            now_rfc = utc_now_rfc3339()
            self._updated_at = now_rfc
            self._cond.notify_all()
            eff_rec, eff_run_id, _ = recording_status()

        if was_held:
            on_resumed(reason, request_id)

        return {
            "ok": True,
            "held": False,
            "confirmed_at": now_rfc,
            "recording_active": eff_rec,
            "active_run_id": eff_run_id,
        }
