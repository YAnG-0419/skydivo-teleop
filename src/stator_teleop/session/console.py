"""Discrete, operator-confirmed joint commands. The workcell owns all servo ticks."""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import secrets
import threading
import time
from typing import Any

from stator.core.state import StateSnapshot
from stator_teleop.core.console import (
    CAR_LIMITS,
    GROUPS,
    ControlPolicy,
    Limits,
    Positions,
    finite,
    resolve_targets,
    validate_state,
)
from stator_teleop.core.types import TeleopCommand
from stator_teleop.session.poses import PoseFrames
from stator_teleop.sink import StatorControlSink
from stator_teleop.sink.stator.transport import format_fault

LIVE_SERVO_HZ = 30.0
LIVE_SERVO_TTL_S = 0.40
LIVE_ARM_VEL_RAD_S = 0.40
LIVE_HAND_VEL_RAD_S = 2.50
LIVE_ARM_MAX_JUMP_RAD = 0.35


@dataclass(frozen=True)
class Feedback:
    session: str
    ticks: dict[str, int]
    received: float
    q: Positions
    age: float
    faults: tuple[str, ...]
    snapshot: StateSnapshot | None = None


def station_limits(sink: StatorControlSink, policy: ControlPolicy | None) -> Limits:
    spec = sink.describe_spec()
    if spec.robot_type.replace("-", "_") != "franka_wuji" or (
        policy and policy.robot_id != spec.robot_id
    ):
        raise ValueError(f"Unexpected station {spec.robot_type}/{spec.robot_id}")
    limits = {}
    for name, joints in GROUPS.items():
        group = spec.group(name)
        if sorted(group.joint_names) != sorted(joints):
            raise ValueError(f"{name}: unexpected joint names")
        if policy and (
            "joint" not in group.supported_spaces or not group.supports("move_ptp")
        ):
            raise ValueError(f"{name}: joint move_ptp unavailable")
        for j in group.joints:
            if j.unit != "rad":
                raise ValueError(f"{j.name}: expected rad, got {j.unit}")
            lo, hi = j.lower, j.upper
            if spec.robot_id == "car":
                ref_lo, ref_hi = CAR_LIMITS[j.name]
                if lo is None and hi is None:
                    lo, hi = ref_lo, ref_hi
                elif finite(lo) and finite(hi):
                    lo, hi = max(lo, ref_lo), min(hi, ref_hi)
            if not finite(lo) or not finite(hi) or lo >= hi:
                if policy:
                    raise ValueError(f"{j.name}: missing or invalid rad limits")
                continue
            limits[j.name] = (lo, hi)
    return limits


def feedback(snap: StateSnapshot, started: float) -> Feedback:
    q, ticks = {}, {}
    age = 0.0
    for group, names in GROUPS.items():
        sample = snap.groups.get(group)
        if not sample or sample.group != group or set(sample.positions) != set(names):
            raise ValueError(f"{group}: missing or unexpected feedback")
        for name in names:
            if sample.units.get(name) != "rad" or not finite(sample.positions[name]):
                raise ValueError(f"{name}: invalid rad feedback")
            q[name] = sample.positions[name]
        tick = sample.stamp.server_monotonic_ns
        if not tick or tick <= 0 or tick > snap.server_monotonic_ns:
            raise ValueError(f"{group}: invalid monotonic timestamp")
        ticks[group] = tick
        if not finite(sample.stamp.age_s) or sample.stamp.age_s < 0:
            raise ValueError(f"{group}: invalid age")
        age = max(age, sample.stamp.age_s, (snap.server_monotonic_ns - tick) * 1e-9)
    faults = tuple(format_fault(f) for f in snap.active_faults)
    if snap.phase in ("faulted", "stopping"):
        faults += (snap.phase,)
    return Feedback(snap.session_id, ticks, started, q, age, faults, snap)


class JointConsole:
    """Samples are single-use for writes. No command queue, takeover, or retry."""

    def __init__(
        self,
        *,
        sink: StatorControlSink | None = None,
        policy: ControlPolicy | None = None,
        demo: Positions | None = None,
        calibration: Path | None = None,
    ):
        self.sink, self.policy = sink, policy
        if sink is None:
            if (
                policy
                or not demo
                or set(demo) != {j for names in GROUPS.values() for j in names}
            ):
                raise ValueError(
                    "Demo requires a complete offline fixture and no control policy"
                )
            self.robot_id, self.mode = "offline", "demo"
            self.limits = CAR_LIMITS.copy()
            self._group_order = {name: tuple(names) for name, names in GROUPS.items()}
            self._demo = demo.copy()
            validate_state(self._demo, self.limits)
        else:
            self.limits = station_limits(sink, policy)
            spec = sink.describe_spec()
            self.robot_id = spec.robot_id
            self._group_order = {
                name: tuple(spec.group(name).joint_names) for name in GROUPS
            }
            self.mode = "control" if policy else "monitor"
        self.frames = PoseFrames(self.robot_id, calibration)
        self._lock = threading.Lock()
        self._moving = False
        self._halted = False
        self._revoke_lock = threading.Lock()
        self._epoch: int | None = None
        self._session: str | None = None
        self._stop_failure = ""
        self._generation = 0
        self._seq = 0
        self._samples: OrderedDict[str, Feedback] = OrderedDict()
        self._live = False
        self._live_error = ""
        self._live_cmd_q: Positions = {}
        self._live_goal_q: Positions = {}
        self._live_stop_event = threading.Event()
        self._live_thread: threading.Thread | None = None

    def _read(self) -> Feedback:
        if self.sink:
            start = time.monotonic()
            f = feedback(self.sink.joint_snapshot(tuple(GROUPS)), start)
            with self._lock:
                if not f.session or self._session not in (None, f.session):
                    self._samples.clear()
                    self._halted = True
                    raise ValueError("Station session changed. Restart console")
                self._session = f.session
            return f
        with self._lock:
            return Feedback("demo", {}, time.monotonic(), self._demo.copy(), 0, ())

    def state(self) -> dict[str, Any]:
        with self._lock:
            generation = self._generation
        try:
            f = self._read()
            poses = self.frames.state(f.q)
        except Exception:
            with self._lock:
                self._samples.clear()
                self._generation += 1
            raise
        with self._lock:
            self._seq += 1
            age = f.age + time.monotonic() - f.received
            error = ", ".join(f.faults)
            if self.policy and age > self.policy.max_age_s:
                error = f"Feedback too old ({age:.3f} s)"
            if self.policy and not error:
                try:
                    validate_state(f.q, self.limits)
                except ValueError as exc:
                    error = str(exc)
            if error:
                self._samples.clear()
                self._generation += 1
            token = None
            if self._halted:
                error = self._stop_failure or "控制已锁定，请检查工位后点击「解除锁定」"
            elif self._live_error and not error:
                error = self._live_error
            if (
                self.mode != "monitor"
                and not error
                and not self._moving
                and not self._live
                and generation == self._generation
            ):
                token = secrets.token_urlsafe(16)
                self._samples[token] = f
                if len(self._samples) > 64:
                    self._samples.popitem(last=False)
            live = self._live
            locked = self._halted
            live_targets = self._live_goal_q.copy() if live else None
        live_poses = (
            self.frames.state(live_targets)["poses_6dof"] if live_targets else None
        )
        return dict(
            mode=self.mode,
            robot_id=self.robot_id,
            sample=token,
            seq=self._seq,
            stamp_ns=str(time.monotonic_ns()),
            groups=GROUPS,
            limits_rad=self.limits,
            source_stamp_ns={g: str(t) for g, t in f.ticks.items()},
            positions_rad=f.q,
            **poses,
            age_s=age,
            busy=self._moving,
            live=live,
            locked=locked,
            live_targets_rad=live_targets,
            live_poses_6dof=live_poses,
            error=error,
            max_step_rad=self.policy.max_step_rad if self.policy else None,
            max_age_s=self.policy.max_age_s if self.policy else None,
        )

    def ik(self, payload: dict) -> dict:
        sample = payload.get("sample")
        if sample is None:
            start = time.monotonic()
            f = (
                feedback(self.sink.joint_snapshot(tuple(GROUPS)), start)
                if self.sink
                else self._read()
            )
        else:
            with self._lock:
                f = self._samples.get(sample)
            if not f:
                raise ValueError("Invalid or expired sample")
        if self.policy and (
            f.faults or f.age + time.monotonic() - f.received > self.policy.max_age_s
        ):
            raise ValueError("Faulted or expired feedback")
        return self.frames.preview(payload, f.q, self.limits, self.policy)

    def move_pose(self, payload: dict) -> dict:
        if not isinstance(payload.get("sample"), str) or self.mode == "monitor":
            raise ValueError("Read-only or missing sample")
        result = self.ik(payload)
        if not result["policy_ok"]:
            raise ValueError(result["reason"])
        return self.move(payload["sample"], result["targets_rad"])

    def _check(self, f: Feedback, previous: Feedback) -> None:
        assert self.policy and self.sink
        if f.faults or self.sink.lease_error:
            raise ValueError(f"Faults: {f.faults}, lease: {self.sink.lease_error}")
        if (
            f.session != previous.session
            or not f.session
            or any(f.ticks[g] <= previous.ticks[g] for g in GROUPS)
        ):
            raise ValueError("Station changed or feedback did not advance")
        if f.age + time.monotonic() - f.received > self.policy.max_age_s:
            raise ValueError("Stale joint feedback")
        with self._lock:
            if self._halted:
                raise ValueError("Control locked")

    def move(self, sample: str, changes: Positions) -> dict[str, Any]:
        with self._lock:
            if self.mode == "monitor" or self._halted or self._moving or self._live:
                raise ValueError("Read-only, locked, live or busy")
            old = self._samples.get(sample)
            if not old:
                raise ValueError("Invalid or expired sample")
            targets = resolve_targets(old.q, changes, self.limits, self.policy)
            self._samples.clear()
            self._generation += 1
            if not self.sink:
                self._demo.update(changes)
                return {"demo": True}
            self._moving = True
        try:
            return self._execute(old, changes, targets)
        finally:
            with self._lock:
                self._moving = False
                self._generation += 1

    def _execute(
        self, old: Feedback, changes: Positions, targets: dict[str, Positions]
    ) -> dict[str, Any]:
        sink, p = self.sink, self.policy
        assert sink and p
        if old.age + time.monotonic() - old.received > p.max_age_s:
            raise ValueError("Sample expired")
        epoch = sink.acquire_lease(mode="exclusive")
        with self._lock:
            self._epoch = epoch
        sent = False
        try:
            f = self._read()
            self._check(f, old)
            assert f.snapshot
            lease = f.snapshot.active_leases.get("body")
            if not lease or lease.lease_epoch != epoch or lease.session_id != f.session:
                raise ValueError("Body lease not confirmed")
            if any(
                abs(f.q[j] - old.q[j]) > p.tolerance_rad
                for values in targets.values()
                for j in values
            ):
                raise ValueError("Measured pose changed since preview")
            targets = resolve_targets(f.q, changes, self.limits, p)
            stamp = min(
                (s.stamp for s in f.snapshot.groups.values()),
                key=lambda s: s.server_monotonic_ns or 0,
            )
            for dry_run in (True, False):
                self._check(f, old)
                if old.age + time.monotonic() - old.received > p.max_age_s:
                    raise ValueError("Sample expired before dispatch")
                sent = not dry_run
                result = sink.move_joints(
                    targets,
                    stamp=stamp,
                    duration_s=p.duration_s,
                    max_age_s=p.max_age_s,
                    dry_run=dry_run,
                )
                if (
                    result.status != "succeeded"
                    or result.dry_run != dry_run
                    or result.replayed
                ):
                    raise RuntimeError(
                        f"Unconfirmed Move: {result.status} {result.error_code} {result.error}"
                    )
            after = self._read()
            self._check(after, f)
            validate_state(after.q, self.limits)
            errors = {
                j: abs(after.q[j] - value)
                for values in targets.values()
                for j, value in values.items()
            }
            worst = max(errors, key=errors.get)
            if errors[worst] > p.tolerance_rad:
                raise RuntimeError(
                    f"{worst}: feedback error {errors[worst]:.6f} > {p.tolerance_rad} rad"
                )
            return dict(
                operation_id=result.operation_id,
                worst_joint=worst,
                error_rad=errors[worst],
            )
        except Exception:
            if sent:
                with self._lock:
                    self._halted = True
            raise
        finally:
            self._release()

    def _stop_live_thread(self) -> None:
        with self._lock:
            was_live = self._live
            self._live = False
            self._live_stop_event.set()
            thread = self._live_thread
            self._live_thread = None
        if was_live and self.sink is not None:
            try:
                self.sink.cancel_servo(only_if_in_flight=True)
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _release(self) -> bool:
        # ReleaseLease atomically revokes the epoch at the gateway, also stopping its
        # active groups. A late Move cannot claim the revoked lease. Do not wait for
        # the Move RPC here; it may itself be blocked waiting for the robot.
        with self._revoke_lock:
            with self._lock:
                epoch, self._epoch = self._epoch, None
            if epoch is None:
                return False
            assert self.sink
            try:
                return self.sink.revoke_joint_lease(epoch)
            except Exception as exc:
                with self._lock:
                    self._halted = True
                    self._stop_failure = f"停止未确认，请检查硬件。{exc}"
                raise

    def unlock(self) -> dict[str, Any]:
        with self._lock:
            if self.mode == "monitor":
                raise ValueError("Read only")
            if self._moving or self._live:
                raise ValueError("Cannot unlock while busy or live")
        f = self._read()
        if f.faults:
            raise ValueError(f"Station still has active faults: {f.faults}")
        validate_state(f.q, self.limits)
        with self._lock:
            self._halted = False
            self._stop_failure = ""
            self._live_error = ""
            self._samples.clear()
            self._generation += 1
        return {"locked": False}

    def live_start(self) -> dict[str, Any]:
        with self._lock:
            if self.mode == "monitor":
                raise ValueError("Read only")
            if self._moving:
                raise ValueError("Discrete move in progress")
            if self._live:
                return {"live": True, "locked": False}
        f = self._read()
        if f.faults:
            raise ValueError(f"Active faults: {f.faults}")
        if (
            self.policy
            and f.age + time.monotonic() - f.received > self.policy.max_age_s
        ):
            raise ValueError("Stale joint feedback")
        validate_state(f.q, self.limits)
        if self.sink is None:
            with self._lock:
                self._halted = False
                self._stop_failure = ""
                self._live_error = ""
                self._samples.clear()
                self._live_cmd_q = f.q.copy()
                self._live_goal_q = f.q.copy()
                self._live = True
                self._generation += 1
            return {"live": True, "locked": False, "demo": True}
        sink = self.sink
        epoch = sink.acquire_lease(mode="exclusive")
        with self._lock:
            self._epoch = epoch
        try:
            sink.start_servo(tuple(GROUPS), ttl_s=LIVE_SERVO_TTL_S)
        except Exception:
            self._release()
            raise
        with self._lock:
            self._halted = False
            self._stop_failure = ""
            self._live_error = ""
            self._samples.clear()
            self._live_cmd_q = f.q.copy()
            self._live_goal_q = f.q.copy()
            self._live_stop_event = threading.Event()
            self._live = True
            self._generation += 1
            thread = threading.Thread(
                target=self._servo_loop,
                args=(self._live_stop_event,),
                name="console-live-servo",
                daemon=True,
            )
            self._live_thread = thread
        thread.start()
        return {"live": True, "locked": False}

    def live_stop(self) -> dict[str, Any]:
        with self._lock:
            if self.mode == "monitor":
                raise ValueError("Read only")
            was_live = self._live
        self._stop_live_thread()
        confirmed = False
        if was_live and self.sink is not None:
            try:
                confirmed = self._release()
            finally:
                try:
                    self.sink.release_lease(resource="body")
                except Exception:
                    pass
        with self._lock:
            self._samples.clear()
            self._generation += 1
        return {"live": False, "locked": self._halted, "stop_rpc_confirmed": confirmed}

    def _servo_loop(self, stop_event: threading.Event) -> None:
        assert self.sink is not None
        period = 1.0 / LIVE_SERVO_HZ
        arm_step = LIVE_ARM_VEL_RAD_S * period
        hand_step = LIVE_HAND_VEL_RAD_S * period
        arm_groups = ("left_arm", "right_arm")
        hand_groups = ("left_hand", "right_hand")
        next_tick = time.monotonic()
        while not stop_event.is_set():
            if self.sink.lease_error is not None:
                with self._lock:
                    self._live = False
                    self._live_error = f"租约中断：{self.sink.lease_error}"
                    self._generation += 1
                break
            with self._lock:
                if not self._live:
                    break
                cmd_q = self._live_cmd_q
                goal_q = self._live_goal_q
                for group, names in GROUPS.items():
                    max_delta = arm_step if group.endswith("_arm") else hand_step
                    for j in names:
                        lo, hi = self.limits[j]
                        cur = cmd_q[j]
                        tgt = min(hi, max(lo, goal_q[j]))
                        diff = tgt - cur
                        if diff > max_delta:
                            cur += max_delta
                        elif diff < -max_delta:
                            cur -= max_delta
                        else:
                            cur = tgt
                        cmd_q[j] = min(hi, max(lo, cur))
                arm_joints = {
                    g: tuple(cmd_q[j] for j in self._group_order[g]) for g in arm_groups
                }
                hand_joints = {
                    g: tuple(cmd_q[j] for j in self._group_order[g])
                    for g in hand_groups
                }
            cmd = TeleopCommand(
                arm_joints=arm_joints,
                hand_joints=hand_joints,
                ttl_s=LIVE_SERVO_TTL_S,
                max_joint_step_rad=0.15,
            )
            try:
                self.sink.send_servo(cmd)
            except Exception as exc:
                if not stop_event.is_set():
                    with self._lock:
                        self._live = False
                        self._live_error = f"实时伺服已停止：{exc}"
                        self._generation += 1
                break
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                stop_event.wait(delay)
            else:
                next_tick = time.monotonic()
        if not stop_event.is_set():
            try:
                self._release()
            except Exception:
                pass
            try:
                self.sink.release_lease(resource="body")
            except Exception:
                pass

    def live_target(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not self._live:
                raise ValueError("Live control is not active")
            current_goal = self._live_goal_q.copy()
        updates: Positions = {}
        ik_info: dict[str, Any] | None = None
        if "targets_rad" in payload:
            raw = payload["targets_rad"]
            if (
                not isinstance(raw, dict)
                or not raw
                or not raw.keys() <= self.limits.keys()
            ):
                raise ValueError("Expected nonempty targets_rad keyed by known joints")
            resolve_targets(current_goal, raw, self.limits, None)
            updates.update(raw)
        if "arms" in payload or "hands_rad" in payload:
            preview = self.frames.preview(
                {
                    "frame": payload.get("frame", "arm_base"),
                    "arms": payload.get("arms", {}),
                    "hands_rad": payload.get("hands_rad", {}),
                },
                current_goal,
                self.limits,
                policy=None,
            )
            ik_info = preview
            if not preview["policy_ok"]:
                raise ValueError(preview["reason"] or "IK target unreachable")
            for side in payload.get("arms", {}):
                names = GROUPS[side + "_arm"]
                jump = max(
                    abs(preview["targets_rad"][j] - current_goal[j]) for j in names
                )
                if jump > LIVE_ARM_MAX_JUMP_RAD:
                    raise ValueError(
                        f"{side} IK jump {jump:.4f} exceeds {LIVE_ARM_MAX_JUMP_RAD} rad"
                    )
            updates.update(preview["targets_rad"])
        if not updates:
            raise ValueError("No targets provided")
        with self._lock:
            if not self._live:
                raise ValueError("Live control stopped")
            self._live_goal_q.update(updates)
            if self.sink is None:
                self._demo.update(updates)
                self._live_cmd_q.update(updates)
            goal_copy = self._live_goal_q.copy()
        return dict(
            ok=True,
            targets_rad=updates,
            poses_6dof=self.frames.state(goal_copy)["poses_6dof"],
            ik=ik_info,
        )

    def live_jog(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not self._live:
                raise ValueError("Live control is not active")
            current_goal = self._live_goal_q.copy()
        side = payload.get("side")
        frame = payload.get("frame", "arm_base")
        dxyz = payload.get("dxyz_m", [0.0, 0.0, 0.0])
        drpy = payload.get("drpy_rad", [0.0, 0.0, 0.0])
        targets, info = self.frames.jog_arm(
            side=side,
            frame=frame,
            dxyz_m=dxyz,
            drpy_rad=drpy,
            q=current_goal,
            limits=self.limits,
        )
        if not info.get("reachable") or not targets:
            raise ValueError(info.get("reason") or "Jog target unreachable")
        with self._lock:
            if not self._live:
                raise ValueError("Live control stopped")
            self._live_goal_q.update(targets)
            if self.sink is None:
                self._demo.update(targets)
                self._live_cmd_q.update(targets)
            goal_copy = self._live_goal_q.copy()
        return dict(
            ok=True,
            side=side,
            targets_rad=targets,
            poses_6dof=self.frames.state(goal_copy)["poses_6dof"],
            ik=info,
        )

    def stop(self) -> dict[str, bool]:
        with self._lock:
            if self.mode == "monitor":
                raise ValueError("Read only")
            was_live = self._live
        self._stop_live_thread()
        with self._lock:
            self._halted = bool(self.sink)
            self._samples.clear()
            self._generation += 1
        confirmed = self._release()
        if was_live and self.sink is not None:
            try:
                self.sink.release_lease(resource="body")
            except Exception:
                pass
        return {"locked": bool(self.sink), "stop_rpc_confirmed": confirmed}
