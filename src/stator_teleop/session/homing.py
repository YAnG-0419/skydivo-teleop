"""Dead-man Hold-to-Home joint-space trajectory controller for TeleopSession."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Literal

from stator_teleop.core import EmbodimentProfile, RobotStateSnapshot, TeleopCommand

HomeState = Literal["idle", "arming", "moving", "completed_wait_release"]
HomingStatus = Literal["idle", "arming", "moving", "homed", "aborted"]
HomeOutcomeKind = Literal[
    "started",
    "completed",
    "cancelled",
    "disarmed",
    "released",
    "noop",
    "failed",
]

# Peak derivative of 5th-order minimum-jerk polynomial s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5.
_QUINTIC_PEAK_VEL_FACTOR: float = 1.875
_AT_HOME_TOL_RAD: float = 1e-4


@dataclass(frozen=True, slots=True)
class HomeOutcome:
    """Discrete lifecycle transition emitted by HoldToHomeController."""

    kind: HomeOutcomeKind
    reason: str
    groups: tuple[str, ...] = ()
    error: Exception | None = None


@dataclass(frozen=True, slots=True)
class HomeTickResult:
    """Result of one non-blocking HoldToHomeController tick."""

    command: TeleopCommand | None = None
    outcome: HomeOutcome | None = None


def _quintic_scale(tau: float) -> float:
    t = min(1.0, max(0.0, tau))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _observed_joints_for_group(
    snapshot: RobotStateSnapshot,
    group: str,
    *,
    is_hand: bool,
) -> tuple[float, ...] | None:
    if is_hand:
        return snapshot.hand_positions.get(group)
    return snapshot.arm_joints.get(group)


class HoldToHomeController:
    """Non-blocking dead-man Hold-to-Home joint-space interpolator.

    Requires continuous trigger hold for ``hold_s`` seconds before arming and
    interpolating smoothly toward ``home_joints`` via joint-space servo targets.
    Releasing the trigger at any instant, or encountering a timeout, fault,
    tracking lag, or missing config, cancels cleanly without raising.
    """

    def __init__(
        self,
        *,
        hold_s: float = 0.8,
        max_speed_rad_s: float = 0.35,
        min_duration_s: float = 0.5,
        timeout_margin_s: float = 2.0,
        tracking_check_interval_s: float = 0.25,
        max_tracking_lag_rad: float | None = 0.5,
    ) -> None:
        if not math.isfinite(hold_s) or hold_s < 0.0:
            raise ValueError("hold_s must be finite and >= 0.0")
        if not math.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0.0:
            raise ValueError("max_speed_rad_s must be finite and > 0.0")
        if not math.isfinite(min_duration_s) or min_duration_s <= 0.0:
            raise ValueError("min_duration_s must be finite and > 0.0")
        if not math.isfinite(timeout_margin_s) or timeout_margin_s <= 0.0:
            raise ValueError("timeout_margin_s must be finite and > 0.0")
        if (
            not math.isfinite(tracking_check_interval_s)
            or tracking_check_interval_s <= 0.0
        ):
            raise ValueError("tracking_check_interval_s must be finite and > 0.0")
        if max_tracking_lag_rad is not None and (
            not math.isfinite(max_tracking_lag_rad) or max_tracking_lag_rad <= 0.0
        ):
            raise ValueError(
                "max_tracking_lag_rad must be None or a finite float > 0.0"
            )

        self._hold_s = float(hold_s)
        self._max_speed_rad_s = float(max_speed_rad_s)
        self._min_duration_s = float(min_duration_s)
        self._timeout_margin_s = float(timeout_margin_s)
        self._tracking_check_interval_s = float(tracking_check_interval_s)
        self._max_tracking_lag_rad = (
            None if max_tracking_lag_rad is None else float(max_tracking_lag_rad)
        )

        self._state: HomeState = "idle"
        self._status_label: HomingStatus = "idle"
        self._hold_started_s: float | None = None
        self._move_started_s: float | None = None
        self._duration_s: float = 0.0
        self._last_tracking_check_s: float | None = None
        self._arm_groups: tuple[str, ...] = ()
        self._hand_groups: tuple[str, ...] = ()
        self._start_joints: dict[str, tuple[float, ...]] = {}
        self._target_joints: dict[str, tuple[float, ...]] = {}
        self._last_commanded: dict[str, tuple[float, ...]] = {}

    @property
    def state(self) -> HomeState:
        return self._state

    @property
    def status_label(self) -> HomingStatus:
        return self._status_label

    def clear_aborted_status(self) -> None:
        if self._state == "idle" and self._status_label == "aborted":
            self._status_label = "idle"

    @property
    def is_moving(self) -> bool:
        return self._state == "moving"

    @property
    def is_active(self) -> bool:
        return self._state in ("arming", "moving", "completed_wait_release")

    @property
    def active_groups(self) -> tuple[str, ...]:
        return (*self._arm_groups, *self._hand_groups)

    def _clear_trajectory(self) -> None:
        self._hold_started_s = None
        self._move_started_s = None
        self._duration_s = 0.0
        self._last_tracking_check_s = None
        self._arm_groups = ()
        self._hand_groups = ()
        self._start_joints.clear()
        self._target_joints.clear()
        self._last_commanded.clear()

    def on_hold_pressed(self, now_s: float) -> bool:
        if not math.isfinite(now_s) or self._state != "idle":
            return False
        self._clear_trajectory()
        self._state = "arming"
        self._status_label = "arming"
        self._hold_started_s = float(now_s)
        return True

    def on_hold_released(self, now_s: float) -> HomeOutcome | None:
        del now_s
        if self._state == "idle":
            return None
        if self._state == "arming":
            self._clear_trajectory()
            self._state = "idle"
            self._status_label = "idle"
            return HomeOutcome(
                kind="disarmed",
                reason="trigger released before hold threshold",
            )
        if self._state == "completed_wait_release":
            self._clear_trajectory()
            self._state = "idle"
            self._status_label = "idle"
            return HomeOutcome(
                kind="released",
                reason="trigger released",
            )
        groups = self.active_groups
        self._clear_trajectory()
        self._state = "idle"
        self._status_label = "aborted"
        return HomeOutcome(
            kind="cancelled",
            reason="trigger released",
            groups=groups,
        )

    def cancel(self, *, reason: str) -> HomeOutcome | None:
        if self._state == "idle":
            return None
        if self._state == "moving":
            groups = self.active_groups
            self._clear_trajectory()
            self._state = "idle"
            self._status_label = "aborted"
            return HomeOutcome(
                kind="cancelled",
                reason=reason,
                groups=groups,
            )
        self._clear_trajectory()
        self._state = "idle"
        self._status_label = "idle"
        return HomeOutcome(kind="disarmed", reason=reason)

    def _build_command(
        self,
        scale: float,
        *,
        ttl_s: float,
        max_joint_step_rad: float | None,
    ) -> TeleopCommand:
        arm_joints: dict[str, tuple[float, ...]] = {}
        hand_joints: dict[str, tuple[float, ...]] = {}
        for group in self._arm_groups:
            start = self._start_joints[group]
            target = self._target_joints[group]
            q = tuple(s + scale * (t - s) for s, t in zip(start, target, strict=True))
            arm_joints[group] = q
            self._last_commanded[group] = q
        for group in self._hand_groups:
            start = self._start_joints[group]
            target = self._target_joints[group]
            q = tuple(s + scale * (t - s) for s, t in zip(start, target, strict=True))
            hand_joints[group] = q
            self._last_commanded[group] = q
        return TeleopCommand(
            arm_joints=arm_joints,
            hand_joints=hand_joints,
            ttl_s=ttl_s,
            max_joint_step_rad=max_joint_step_rad,
        )

    def _finish_waiting_release(self, *, status: HomingStatus = "idle") -> None:
        self._clear_trajectory()
        self._state = "completed_wait_release"
        self._status_label = status

    def tick(
        self,
        now_s: float,
        *,
        profile: EmbodimentProfile,
        home_joints: Mapping[str, tuple[float, ...]],
        observe_fn: Callable[[Sequence[str], Sequence[str]], RobotStateSnapshot],
        ttl_s: float,
        max_joint_step_rad: float | None = None,
    ) -> HomeTickResult:
        if not math.isfinite(now_s):
            return HomeTickResult()

        now_f = float(now_s)
        if self._state == "arming":
            if self._hold_started_s is None:
                self._state = "idle"
                self._status_label = "idle"
                return HomeTickResult()
            if (
                now_f < self._hold_started_s
                or (now_f - self._hold_started_s) + 1e-9 < self._hold_s
            ):
                return HomeTickResult()

            profile_arms = set(profile.arm_groups())
            profile_hands = set(profile.hand_groups())
            arm_groups = tuple(g for g in home_joints if g in profile_arms)
            hand_groups = tuple(g for g in home_joints if g in profile_hands)
            all_groups = (*arm_groups, *hand_groups)
            if not all_groups:
                self._finish_waiting_release(status="idle")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="noop",
                        reason="no home_joints configured for active profile",
                    )
                )

            try:
                snapshot = observe_fn(arm_groups, hand_groups)
            except Exception as exc:
                self._finish_waiting_release(status="aborted")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="failed",
                        reason=f"observe failed before homing: {exc}",
                        groups=all_groups,
                        error=exc,
                    )
                )

            blocking_faults = snapshot.blocking_faults()
            if blocking_faults:
                faults = ", ".join(blocking_faults)
                self._finish_waiting_release(status="aborted")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="failed",
                        reason=f"active faults block homing: {faults}",
                        groups=all_groups,
                    )
                )

            start_joints: dict[str, tuple[float, ...]] = {}
            target_joints: dict[str, tuple[float, ...]] = {}
            max_delta = 0.0
            for group, is_hand in (
                *((g, False) for g in arm_groups),
                *((g, True) for g in hand_groups),
            ):
                obs = _observed_joints_for_group(snapshot, group, is_hand=is_hand)
                target = tuple(float(v) for v in home_joints[group])
                if obs is None or len(obs) != len(target):
                    obs_len = 0 if obs is None else len(obs)
                    self._finish_waiting_release(status="aborted")
                    return HomeTickResult(
                        outcome=HomeOutcome(
                            kind="failed",
                            reason=(
                                f"missing or mismatched joint state for {group!r} "
                                f"(observed={obs_len}, home={len(target)})"
                            ),
                            groups=all_groups,
                        )
                    )
                if not all(math.isfinite(v) for v in obs):
                    self._finish_waiting_release(status="aborted")
                    return HomeTickResult(
                        outcome=HomeOutcome(
                            kind="failed",
                            reason=f"non-finite observed joint state for {group!r}",
                            groups=all_groups,
                        )
                    )
                start_joints[group] = obs
                target_joints[group] = target
                for s_val, t_val in zip(obs, target, strict=True):
                    max_delta = max(max_delta, abs(t_val - s_val))

            if max_delta <= _AT_HOME_TOL_RAD:
                self._finish_waiting_release(status="homed")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="completed",
                        reason="already at home",
                        groups=all_groups,
                    )
                )

            duration_s = max(
                self._min_duration_s,
                (_QUINTIC_PEAK_VEL_FACTOR * max_delta) / self._max_speed_rad_s,
            )
            self._arm_groups = arm_groups
            self._hand_groups = hand_groups
            self._start_joints = start_joints
            self._target_joints = target_joints
            self._last_commanded = dict(start_joints)
            self._move_started_s = now_f
            self._duration_s = duration_s
            self._last_tracking_check_s = now_f
            self._state = "moving"
            self._status_label = "moving"
            cmd = self._build_command(
                0.0,
                ttl_s=ttl_s,
                max_joint_step_rad=max_joint_step_rad,
            )
            return HomeTickResult(
                command=cmd,
                outcome=HomeOutcome(
                    kind="started",
                    reason=(
                        f"homing {len(all_groups)} group(s) "
                        f"(max_delta={max_delta:.3f} rad, duration={duration_s:.2f}s)"
                    ),
                    groups=all_groups,
                ),
            )

        if self._state != "moving" or self._move_started_s is None:
            return HomeTickResult()

        elapsed = now_f - self._move_started_s
        if elapsed < 0.0 or elapsed > (self._duration_s + self._timeout_margin_s):
            groups = self.active_groups
            self._finish_waiting_release(status="aborted")
            return HomeTickResult(
                outcome=HomeOutcome(
                    kind="cancelled",
                    reason="homing timeout exceeded",
                    groups=groups,
                )
            )

        if (
            self._last_tracking_check_s is not None
            and (now_f - self._last_tracking_check_s) >= self._tracking_check_interval_s
        ):
            self._last_tracking_check_s = now_f
            groups = self.active_groups
            try:
                snapshot = observe_fn(self._arm_groups, self._hand_groups)
            except Exception as exc:
                self._finish_waiting_release(status="aborted")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="cancelled",
                        reason=f"observe failed during homing: {exc}",
                        groups=groups,
                        error=exc,
                    )
                )
            blocking_faults = snapshot.blocking_faults()
            if blocking_faults:
                faults = ", ".join(blocking_faults)
                self._finish_waiting_release(status="aborted")
                return HomeTickResult(
                    outcome=HomeOutcome(
                        kind="cancelled",
                        reason=f"active faults during homing: {faults}",
                        groups=groups,
                    )
                )
            if self._max_tracking_lag_rad is not None:
                max_lag = 0.0
                for group, is_hand in (
                    *((g, False) for g in self._arm_groups),
                    *((g, True) for g in self._hand_groups),
                ):
                    obs = _observed_joints_for_group(snapshot, group, is_hand=is_hand)
                    cmd_prev = self._last_commanded.get(group)
                    if obs is None or cmd_prev is None or len(obs) != len(cmd_prev):
                        continue
                    for o_val, c_val in zip(obs, cmd_prev, strict=True):
                        if math.isfinite(o_val):
                            max_lag = max(max_lag, abs(o_val - c_val))
                if max_lag > self._max_tracking_lag_rad:
                    self._finish_waiting_release(status="aborted")
                    return HomeTickResult(
                        outcome=HomeOutcome(
                            kind="cancelled",
                            reason=(
                                f"tracking lag {max_lag:.3f} rad exceeded "
                                f"{self._max_tracking_lag_rad:.3f} rad"
                            ),
                            groups=groups,
                        )
                    )

        tau = min(1.0, elapsed / self._duration_s) if self._duration_s > 0.0 else 1.0
        scale = _quintic_scale(tau)
        cmd = self._build_command(
            scale,
            ttl_s=ttl_s,
            max_joint_step_rad=max_joint_step_rad,
        )
        if tau >= 1.0:
            groups = self.active_groups
            self._finish_waiting_release(status="homed")
            return HomeTickResult(
                command=cmd,
                outcome=HomeOutcome(
                    kind="completed",
                    reason="reached home",
                    groups=groups,
                ),
            )
        return HomeTickResult(command=cmd)


__all__ = [
    "HoldToHomeController",
    "HomeOutcome",
    "HomeOutcomeKind",
    "HomeState",
    "HomeTickResult",
    "HomingStatus",
]
