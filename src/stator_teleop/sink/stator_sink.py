from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import threading
from typing import Any

from stator.client import RobotClient
from stator.core.control import ServoCommand, ServoSetpoint, ServoTarget, ToolCallResult
from stator.core.errors import (
    StatorLeaseError,
    StatorTimeoutUnknownError,
    StatorTransportError,
    StatorValidationError,
)
from stator.core.geometry import Pose3D as StatorPose3D
from stator_teleop.core import (
    AcquireMode,
    ArmControlSpace,
    EpisodeKind,
    EpisodeOutcome,
    Pose,
    RetentionPolicy,
    RobotStateSnapshot,
    ServoTelemetry,
    TeleopCommand,
)

_REQUIRED_RECORDER_TOOLS: tuple[str, ...] = (
    "recorder.start",
    "recorder.mark",
    "recorder.stop",
)

_TRANSPORT_GRPC_CODES: frozenset[str] = frozenset({"UNAVAILABLE", "DEADLINE_EXCEEDED"})


def is_transport_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a transport disconnect rather than a robot/controller fault."""
    if isinstance(exc, StatorTransportError):
        return True
    if isinstance(exc, (StatorTimeoutUnknownError, StatorLeaseError)):
        return False
    if isinstance(exc, ConnectionError):
        return True
    code = getattr(exc, "status_code", None)
    if code is None:
        code_fn = getattr(exc, "code", None)
        if callable(code_fn):
            try:
                code = code_fn()
            except Exception:
                code = None
    code_name = getattr(code, "name", None)
    if isinstance(code_name, str) and code_name.upper() in _TRANSPORT_GRPC_CODES:
        return True
    return False


class StatorControlSink:
    """ControlSink implementation over stator.client.RobotClient."""

    def __init__(
        self,
        target: str,
        client_id: str = "stator_teleop",
        lease_s: float = 15.0,
        rpc_timeout_s: float = 10.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._target = target
        self._client_id = client_id
        self._lease_s = lease_s
        self._rpc_timeout_s = rpc_timeout_s
        self._client_factory = client_factory or RobotClient
        self._client: Any | None = None
        self._servo: Any | None = None
        self._lease_epoch: int | None = None
        self._stats_lock = threading.Lock()
        self._observe_errors: int = 0
        self._send_errors: int = 0

    def __enter__(self) -> StatorControlSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError(
                "StatorControlSink is not connected; call connect() first"
            )
        return self._client

    def _close_servo(self, *, suppress_errors: bool = False) -> None:
        servo = self._servo
        self._servo = None
        if servo is None:
            return
        try:
            servo.close()
        except Exception:
            if not suppress_errors:
                raise

    @staticmethod
    def _unwrap_tool_result(tool_name: str, res: ToolCallResult) -> dict[str, Any]:
        if not res.ok:
            code = f" [{res.error_code}]" if res.error_code else ""
            msg = res.error_message or "tool call failed"
            raise RuntimeError(f"{tool_name} failed{code}: {msg}")
        if isinstance(res.result, Mapping):
            return dict(res.result)
        if res.result is None:
            return {}
        return {"result": res.result}

    def connect(self) -> None:
        if self._client is not None:
            self.disconnect()
        client = self._client_factory(
            target=self._target,
            client_id=self._client_id,
            lease_s=self._lease_s,
            acquire_lease=False,
            rpc_timeout_s=self._rpc_timeout_s,
        )
        try:
            client.describe()
        except Exception:
            try:
                client.close()
            except Exception:
                pass
            raise
        self._client = client

    def disconnect(self) -> None:
        """Tear down servo and client safely so connect() can be retried cleanly."""
        self._close_servo(suppress_errors=True)
        client = self._client
        self._client = None
        self._lease_epoch = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    @property
    def lease_error(self) -> Exception | None:
        client = self._client
        if client is None:
            return None
        err = getattr(client, "lease_error", None)
        return err if isinstance(err, Exception) else None

    def list_tools(self) -> tuple[str, ...]:
        client = self._client
        if client is None:
            return ()
        try:
            tool_specs = client.tools.list()
        except Exception:
            return ()
        return tuple(str(tool.name) for tool in tool_specs)

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        client = self._require_client()
        res = client.tools.call(name, dict(payload) if payload is not None else {})
        return self._unwrap_tool_result(name, res)

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        spec = client.spec
        groups_by_name = {grp.name: grp for grp in spec.groups}

        issues: list[str] = []
        arms_info: dict[str, dict[str, Any]] = {}
        hands_info: dict[str, dict[str, Any]] = {}

        for name in arm_groups:
            space: ArmControlSpace = (
                arm_spaces.get(name, "cartesian")
                if arm_spaces is not None
                else "cartesian"
            )
            required_cap = "servo_joint" if space == "joint" else "servo_pose"
            grp = groups_by_name.get(name)
            if grp is None:
                arms_info[name] = {
                    "exists": False,
                    "control_space": space,
                    "supports_servo_pose": False,
                    "supports_servo_joint": False,
                    "capabilities": [],
                    "allowed_modes": [],
                    "base_frame": None,
                    "tip_frame": None,
                    "dof": 0,
                }
                issues.append(f"arm group {name!r} not found in robot spec")
                continue

            caps = list(grp.capabilities)
            modes = list(grp.allowed_modes)
            supports_pose = (
                bool(grp.supports("servo_pose"))
                if hasattr(grp, "supports")
                else "servo_pose" in caps
            )
            supports_joint = (
                bool(grp.supports("servo_joint"))
                if hasattr(grp, "supports")
                else "servo_joint" in caps
            )
            arms_info[name] = {
                "exists": True,
                "control_space": space,
                "supports_servo_pose": supports_pose,
                "supports_servo_joint": supports_joint,
                "capabilities": caps,
                "allowed_modes": modes,
                "base_frame": grp.base_frame,
                "tip_frame": grp.tip_frame,
                "dof": len(grp.joints),
            }
            has_required = supports_joint if space == "joint" else supports_pose
            if not has_required:
                issues.append(
                    f"arm group {name!r} missing required capability {required_cap!r} "
                    f"(capabilities={caps}, allowed_modes={modes})"
                )

        for name in hand_groups:
            grp = groups_by_name.get(name)
            if grp is None:
                hands_info[name] = {
                    "exists": False,
                    "supports_servo_joint": False,
                    "capabilities": [],
                    "allowed_modes": [],
                    "dof": 0,
                }
                issues.append(f"hand group {name!r} not found in robot spec")
                continue

            caps = list(grp.capabilities)
            modes = list(grp.allowed_modes)
            supports_joint = (
                bool(grp.supports("servo_joint"))
                if hasattr(grp, "supports")
                else "servo_joint" in caps
            )
            hands_info[name] = {
                "exists": True,
                "supports_servo_joint": supports_joint,
                "capabilities": caps,
                "allowed_modes": modes,
                "dof": len(grp.joints),
            }
            if not supports_joint:
                issues.append(
                    f"hand group {name!r} missing required capability 'servo_joint' "
                    f"(capabilities={caps}, allowed_modes={modes})"
                )

        try:
            tool_specs = client.tools.list()
            tool_names = {tool.name for tool in tool_specs}
            recorder_available = all(
                name in tool_names for name in _REQUIRED_RECORDER_TOOLS
            )
        except Exception:
            recorder_available = False

        return {
            "ok": not issues,
            "robot_type": spec.robot_type,
            "robot_id": spec.robot_id,
            "arms": arms_info,
            "hands": hands_info,
            "recorder_available": recorder_available,
            "issues": issues,
        }

    def acquire_lease(
        self,
        *,
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        client = self._require_client()
        info = client.acquire_lease(
            mode=mode,
            stop_on_takeover=stop_on_takeover,
            auto_renew=True,
        )
        self._lease_epoch = int(info.lease_epoch)
        return self._lease_epoch

    def release_lease(self) -> None:
        try:
            self._close_servo(suppress_errors=True)
        finally:
            client = self._client
            had_lease = self._lease_epoch is not None or (
                client is not None and getattr(client, "lease", None) is not None
            )
            self._lease_epoch = None
            if client is not None and had_lease:
                client.release_lease()

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        client = self._require_client()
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
        for group in arm_groups:
            try:
                q_arm = snap.q(group)
            except StatorValidationError:
                q_arm = None
            if q_arm is not None and len(q_arm) > 0:
                arm_joints[group] = tuple(float(v) for v in q_arm)

            if isinstance(snap_groups, Mapping):
                sample = snap_groups.get(group)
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
            try:
                q = snap.q(group)
            except StatorValidationError:
                continue
            hand_positions[group] = tuple(float(v) for v in q)

        stamp_s = float(getattr(snap, "server_monotonic_s", 0.0))
        return RobotStateSnapshot(
            arm_poses=arm_poses,
            hand_positions=hand_positions,
            stamp_s=stamp_s,
            arm_joints=arm_joints,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        client = self._require_client()
        self._close_servo(suppress_errors=True)
        session = client.servo_session(
            groups=list(groups),
            ttl_s=ttl_s,
            stop_on_exit=True,
        )
        if hasattr(session, "__enter__"):
            session = session.__enter__()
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
        try:
            self._servo.send(servo_cmd)
        except Exception:
            with self._stats_lock:
                self._send_errors += 1
            raise

    def servo_stats(self) -> ServoTelemetry | None:
        """Read client-side servo RPC stats and observe/send error counters."""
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
        client = self._require_client()
        client.stop(
            level,
            groups=list(groups) if groups is not None else None,
        )

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = None,
        task_id: str | None = None,
        operator_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        kwargs: dict[str, Any] = {"collection_mode": collection_mode}
        if run_id is not None:
            kwargs["run_id"] = run_id
        if task is not None:
            kwargs["task"] = task
        if task_id is not None:
            kwargs["task_id"] = task_id
        if operator_id is not None:
            kwargs["operator_id"] = operator_id
        if tags is not None:
            kwargs["tags"] = dict(tags)
        if metadata is not None:
            kwargs["metadata"] = dict(metadata)
        if episode_kind is not None:
            kwargs["episode_kind"] = episode_kind
        if contains_recovery is not None:
            kwargs["contains_recovery"] = bool(contains_recovery)
        if failure_mode is not None:
            kwargs["failure_mode"] = failure_mode
        if retention_policy is not None:
            kwargs["retention_policy"] = retention_policy
        if assignment_id is not None:
            kwargs["assignment_id"] = assignment_id
        if scene_id is not None:
            kwargs["scene_id"] = scene_id
        res = client.tools.call("recorder.start", **kwargs)
        return self._unwrap_tool_result("recorder.start", res)

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        kwargs: dict[str, Any] = {
            "kind": kind,
            "payload": dict(payload or {}),
        }
        if expected_run_id is not None:
            kwargs["expected_run_id"] = expected_run_id
        res = client.tools.call("recorder.mark", **kwargs)
        return self._unwrap_tool_result("recorder.mark", res)

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        diagnose: bool = False,
        expected_run_id: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        kwargs: dict[str, Any] = {"diagnose": bool(diagnose)}
        if outcome is not None:
            kwargs["outcome"] = outcome
        if outcome_reason is not None:
            kwargs["outcome_reason"] = outcome_reason
        if tags_update is not None:
            kwargs["tags_update"] = dict(tags_update)
        if metadata_update is not None:
            kwargs["metadata_update"] = dict(metadata_update)
        if expected_run_id is not None:
            kwargs["expected_run_id"] = expected_run_id
        if episode_kind is not None:
            kwargs["episode_kind"] = episode_kind
        if contains_recovery is not None:
            kwargs["contains_recovery"] = bool(contains_recovery)
        if failure_mode is not None:
            kwargs["failure_mode"] = failure_mode
        if retention_policy is not None:
            kwargs["retention_policy"] = retention_policy
        if assignment_id is not None:
            kwargs["assignment_id"] = assignment_id
        res = client.tools.call("recorder.stop", **kwargs)
        return self._unwrap_tool_result("recorder.stop", res)

    def status_recording(self) -> dict[str, Any]:
        client = self._require_client()
        res = client.tools.call("recorder.status")
        return self._unwrap_tool_result("recorder.status", res)

    def close(self) -> None:
        try:
            self.release_lease()
        except Exception:
            pass
        client = self._client
        self._client = None
        self._lease_epoch = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
