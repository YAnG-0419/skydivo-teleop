"""Servo stream, state observation, and stop control over stator-client."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import threading
from typing import Any

from stator.core.control import ServoCommand, ServoSetpoint, ServoTarget
from stator.core.errors import StatorValidationError
from stator.core.geometry import Pose3D as StatorPose3D
from stator_teleop.core import (
    Pose,
    RobotStateSnapshot,
    ServoTelemetry,
    TeleopCommand,
)

from ..base import verify_stop_confirmed
from .transport import StatorTransport, format_fault


class StatorServo:
    """Manages persistent ServoSession, state observation, stop, and bounded reply timeouts."""

    def __init__(
        self,
        transport: StatorTransport,
        *,
        servo_reply_timeout_s: float | None = None,
    ) -> None:
        self._transport = transport
        self._servo_reply_timeout_s = servo_reply_timeout_s
        self._servo: Any | None = None
        self._servo_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._send_flag_lock = threading.Lock()
        self._send_in_flight: bool = False
        self._observe_errors: int = 0
        self._send_errors: int = 0

    @property
    def active_session(self) -> Any | None:
        return self._servo

    def cancel_servo(self, *, only_if_in_flight: bool = False) -> None:
        """Lock-free cancellation of any in-flight StreamExecute RPC."""
        if only_if_in_flight:
            with self._send_flag_lock:
                if not self._send_in_flight:
                    return
        servo = self._servo
        if servo is None:
            return
        cancel_fn = getattr(servo, "cancel", None)
        if callable(cancel_fn):
            try:
                cancel_fn()
            except Exception:
                pass

    def detach_servo(self) -> Any | None:
        """Atomically detach and return the current servo session without blocking."""
        with self._servo_lock:
            servo = self._servo
            self._servo = None
            return servo

    @staticmethod
    def close_detached_servo(
        servo: Any | None,
        *,
        suppress_errors: bool = False,
        cancel: bool = False,
    ) -> None:
        if servo is None:
            return
        try:
            if cancel:
                try:
                    servo.close(cancel=True)
                except TypeError:
                    cancel_fn = getattr(servo, "cancel", None)
                    if callable(cancel_fn):
                        try:
                            cancel_fn()
                        except Exception:
                            pass
                    servo.close()
            else:
                servo.close()
        except Exception:
            if not suppress_errors:
                raise

    def close_servo(
        self, *, suppress_errors: bool = False, cancel: bool = False
    ) -> None:
        servo = self.detach_servo()
        self.close_detached_servo(servo, suppress_errors=suppress_errors, cancel=cancel)

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        client = self._transport.require_client()
        requested_groups = list(dict.fromkeys([*arm_groups, *hand_groups]))
        try:
            snap = client.observe(groups=requested_groups, include_image_manifest=False)
        except Exception:
            with self._stats_lock:
                self._observe_errors += 1
            raise

        arm_poses: dict[str, Pose] = {}
        arm_joints: dict[str, tuple[float, ...]] = {}
        snap_groups = getattr(snap, "groups", None)
        latest_sample_mono_ns = 0
        for group in arm_groups:
            try:
                q_arm = snap.q(group)
            except StatorValidationError:
                q_arm = None
            if q_arm is not None and len(q_arm) > 0:
                arm_joints[group] = tuple(float(v) for v in q_arm)

            if isinstance(snap_groups, Mapping):
                sample = snap_groups.get(group)
                if sample is not None:
                    sample_mono = getattr(sample.stamp, "server_monotonic_ns", None)
                    if (
                        isinstance(sample_mono, int)
                        and sample_mono > latest_sample_mono_ns
                    ):
                        latest_sample_mono_ns = sample_mono
                if sample is None or sample.tcp_pose is None:
                    continue
            try:
                p = snap.pose(group)
            except StatorValidationError:
                continue
            if p is None:
                continue
            arm_poses[group] = Pose(
                frame_id=p.frame_id,
                x=float(p.x),
                y=float(p.y),
                z=float(p.z),
                qx=float(p.qx),
                qy=float(p.qy),
                qz=float(p.qz),
                qw=float(p.qw),
            )

        hand_positions: dict[str, tuple[float, ...]] = {}
        for group in hand_groups:
            if isinstance(snap_groups, Mapping):
                sample = snap_groups.get(group)
                if sample is not None:
                    sample_mono = getattr(sample.stamp, "server_monotonic_ns", None)
                    if (
                        isinstance(sample_mono, int)
                        and sample_mono > latest_sample_mono_ns
                    ):
                        latest_sample_mono_ns = sample_mono
            try:
                q = snap.q(group)
            except StatorValidationError:
                continue
            hand_positions[group] = tuple(float(v) for v in q)

        raw_mono_ns = getattr(snap, "server_monotonic_ns", None)
        if isinstance(raw_mono_ns, int) and raw_mono_ns > 0:
            server_monotonic_ns = raw_mono_ns
        elif latest_sample_mono_ns > 0:
            server_monotonic_ns = latest_sample_mono_ns
        else:
            server_monotonic_ns = 0
        stamp_s = (
            server_monotonic_ns * 1e-9
            if server_monotonic_ns > 0
            else float(getattr(snap, "server_monotonic_s", 0.0))
        )

        raw_faults = getattr(snap, "active_faults", ()) or ()
        active_faults = tuple(format_fault(f) for f in raw_faults)

        active_acq = getattr(snap, "active_acquisition", None)
        active_run_id: str | None = None
        if (
            active_acq is not None
            and getattr(active_acq, "state", "idle")
            in ("starting", "recording", "finalizing")
            and getattr(active_acq, "run_id", "")
        ):
            active_run_id = str(active_acq.run_id)

        return RobotStateSnapshot(
            arm_poses=arm_poses,
            hand_positions=hand_positions,
            stamp_s=stamp_s,
            arm_joints=arm_joints,
            server_monotonic_ns=server_monotonic_ns,
            active_faults=active_faults,
            active_run_id=active_run_id,
        )

    def start_servo(
        self,
        groups: Sequence[str],
        *,
        ttl_s: float,
        reply_timeout_s: float | None = None,
    ) -> None:
        client = self._transport.require_client()
        self.close_servo(suppress_errors=True, cancel=True)
        eff_reply_timeout = (
            reply_timeout_s
            if reply_timeout_s is not None
            else (
                self._servo_reply_timeout_s
                if self._servo_reply_timeout_s is not None
                else self._transport.rpc_timeout_s
            )
        )
        session = client.servo_session(
            groups=list(groups),
            ttl_s=ttl_s,
            stop_on_exit=True,
            reply_timeout_s=eff_reply_timeout,
        )
        if hasattr(session, "__enter__"):
            session = session.__enter__()
        with self._servo_lock:
            self._servo = session

    def send_servo(self, command: TeleopCommand) -> None:
        if command.is_empty():
            return
        if self._servo is None:
            raise RuntimeError("Servo session is not active; call start_servo() first")
        targets: list[ServoTarget] = []
        for group, pose in command.arm_poses.items():
            targets.append(
                ServoTarget(
                    group=group,
                    pose=StatorPose3D(
                        frame_id=pose.frame_id,
                        x=pose.x,
                        y=pose.y,
                        z=pose.z,
                        qx=pose.qx,
                        qy=pose.qy,
                        qz=pose.qz,
                        qw=pose.qw,
                    ),
                    max_linear_step_m=command.max_linear_step_m,
                    max_angular_step_rad=command.max_angular_step_rad,
                )
            )
        for group, joints in command.arm_joints.items():
            targets.append(
                ServoTarget(
                    group=group,
                    joints=list(joints),
                    max_joint_step_rad=command.max_joint_step_rad,
                )
            )
        for group, joints in command.hand_joints.items():
            targets.append(
                ServoTarget(
                    group=group,
                    joints=list(joints),
                    max_joint_step_rad=command.max_joint_step_rad,
                )
            )
        servo_cmd = ServoCommand(
            setpoint=ServoSetpoint(targets=tuple(targets)),
            ttl_s=command.ttl_s,
        )
        with self._send_flag_lock:
            self._send_in_flight = True
        try:
            self._servo.send(servo_cmd)
        except Exception:
            with self._stats_lock:
                self._send_errors += 1
            raise
        finally:
            with self._send_flag_lock:
                self._send_in_flight = False

    def servo_stats(self) -> ServoTelemetry | None:
        servo = self._servo
        with self._stats_lock:
            observe_errors = self._observe_errors
            send_errors = self._send_errors

        if servo is None:
            if observe_errors == 0 and send_errors == 0:
                return None
            return ServoTelemetry(
                observe_errors=observe_errors,
                send_errors=send_errors,
            )

        raw = getattr(servo, "stats", None)
        if callable(raw):
            raw = raw()
        if raw is None:
            return ServoTelemetry(
                observe_errors=observe_errors,
                send_errors=send_errors,
            )

        return ServoTelemetry(
            frames_sent=int(getattr(raw, "frames_sent", 0)),
            accepted_count=int(getattr(raw, "accepted_count", 0)),
            rejected_count=int(getattr(raw, "rejected_count", 0)),
            avg_rtt_ms=float(getattr(raw, "avg_rtt_ms", 0.0)),
            p99_rtt_ms=float(getattr(raw, "p99_rtt_ms", 0.0)),
            max_rtt_ms=float(getattr(raw, "max_rtt_ms", 0.0)),
            last_rtt_ms=float(getattr(raw, "last_rtt_ms", 0.0)),
            max_gap_ms=float(getattr(raw, "max_gap_ms", 0.0)),
            last_error_code=str(getattr(raw, "last_error_code", "")),
            observe_errors=observe_errors,
            send_errors=send_errors,
        )

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        client = self._transport.require_client()
        requested_groups = list(groups) if groups is not None else None
        result = client.stop(
            level,
            groups=requested_groups,
        )
        verify_stop_confirmed(
            result,
            level=level,
            requested_groups=requested_groups,
            allow_none=False,
        )
