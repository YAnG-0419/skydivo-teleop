from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from stator.core.acquisition import (
    AcquisitionServiceInfo,
    AcquisitionStatus,
    ActiveAcquisitionSummary,
    MarkEventResult,
    SidecarChunk,
    SidecarResult,
)
from stator.core.control import (
    JointVector,
    LeaseInfo,
    ServoCommand,
    StopResult,
    ToolCallResult,
    ToolSpec,
)
from stator.core.embodiment import (
    PROTOCOL_REVISION,
    CommandCapability,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.errors import StatorClientError
from stator.core.faults import Fault, FaultId
from stator.core.geometry import Pose3D, Stamp
from stator.core.state import InspectResult, JointGroupSample, StateSnapshot
from stator.core.tls import TlsConfig
from stator_teleop.core import (
    SHARPA_UNPREFIXED_JOINTS,
    ArmInputSample,
    HandInputSample,
    Pose,
    TeleopCommand,
    TlsSettings,
    TriggerEvent,
)
from stator_teleop.sink import JsonlInputSidecar, StatorControlSink


def _make_joint_specs(prefix: str, names: Sequence[str]) -> tuple[JointSpec, ...]:
    return tuple(JointSpec(name=f"{prefix}_{n}", unit="rad") for n in names)


def _make_spec(
    *,
    arm_caps: tuple[CommandCapability, ...] = ("servo_pose", "move_ptp"),
    arm_modes: tuple[str, ...] = ("servo_pose", "joint_trajectory"),
    hand_caps: tuple[CommandCapability, ...] = ("servo_joint",),
    include_right_hand: bool = True,
) -> EmbodimentSpec:
    arm_joints = tuple(f"j{i}" for i in range(1, 8))
    groups: list[MotionGroupSpec] = [
        MotionGroupSpec(
            name="left_arm",
            joints=_make_joint_specs("left", arm_joints),
            allowed_modes=arm_modes,
            base_frame="torso",
            tip_frame="TCP_Link_L",
            supported_spaces=("joint", "cartesian"),
            capabilities=arm_caps,
        ),
        MotionGroupSpec(
            name="right_arm",
            joints=_make_joint_specs("right", arm_joints),
            allowed_modes=arm_modes,
            base_frame="torso",
            tip_frame="TCP_Link_R",
            supported_spaces=("joint", "cartesian"),
            capabilities=arm_caps,
        ),
        MotionGroupSpec(
            name="left_hand",
            joints=_make_joint_specs("left", SHARPA_UNPREFIXED_JOINTS),
            allowed_modes=("servo_joint",),
            supported_spaces=("joint",),
            capabilities=hand_caps,
        ),
    ]
    if include_right_hand:
        groups.append(
            MotionGroupSpec(
                name="right_hand",
                joints=_make_joint_specs("right", SHARPA_UNPREFIXED_JOINTS),
                allowed_modes=("servo_joint",),
                supported_spaces=("joint",),
                capabilities=hand_caps,
            )
        )
    return EmbodimentSpec(
        station=StationIdentity(
            robot_type="tianji_sharpa",
            robot_id="tianji-01",
            site="lab",
            station_id="st-01",
        ),
        provenance=SoftwareProvenance(
            spec_version="3.0",
            release_id="rel-3",
            use_sim_time=False,
        ),
        model=RobotModel(groups=tuple(groups), sensors=()),
        protocol_revision=PROTOCOL_REVISION,
    )


class FakeToolClient:
    def __init__(
        self,
        tools: Sequence[ToolSpec] = (),
        *,
        list_error: Exception | None = None,
        call_responses: dict[str, ToolCallResult] | None = None,
    ) -> None:
        self._tools = tuple(tools)
        self._list_error = list_error
        self._call_responses = dict(call_responses or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def list(self) -> tuple[ToolSpec, ...]:
        if self._list_error is not None:
            raise self._list_error
        return self._tools

    def call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ToolCallResult:
        merged = dict(arguments or {})
        merged.update(kwargs)
        self.calls.append((name, merged))
        if name in self._call_responses:
            return self._call_responses[name]
        return ToolCallResult(
            operation_id="op-tool",
            status="succeeded",
            result={"tool": name, **merged},
        )


class FakeAcquisitionClient:
    def __init__(
        self,
        *,
        service_info: AcquisitionServiceInfo | None = None,
        service_info_error: Exception | None = None,
        start_error: Exception | None = None,
        mark_error: Exception | None = None,
        stop_error: Exception | None = None,
        cancel_error: Exception | None = None,
    ) -> None:
        self._service_info = service_info or AcquisitionServiceInfo(
            collection_modes=("teleop", "autonomous"),
            min_free_bytes=1024,
            free_bytes=10_000_000,
            embodiment_ready=True,
            embodiment_sha256="sha256:emb",
            recorded_topics=("/stator/robot_state",),
        )
        self._service_info_error = service_info_error
        self._start_error = start_error
        self._mark_error = mark_error
        self._stop_error = stop_error
        self._cancel_error = cancel_error
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._active_run_id: str | None = None

    def get_service_info(self) -> AcquisitionServiceInfo:
        self.calls.append(("get_service_info", {}))
        if self._service_info_error is not None:
            raise self._service_info_error
        return self._service_info

    def start(self, **kwargs: Any) -> AcquisitionStatus:
        self.calls.append(("start", dict(kwargs)))
        if self._start_error is not None:
            raise self._start_error
        run_id = kwargs.get("run_id") or "ep-001"
        self._active_run_id = run_id
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id,
                episode_uuid="uuid-001",
                state="recording",
            ),
            run_dir=f"/var/lib/stator/runs/{run_id}",
            embodiment_sha256="sha256:emb",
        )

    def mark_event(
        self,
        kind: str,
        *,
        payload: Mapping[str, Any] | None = None,
        expected_run_id: str = "",
    ) -> MarkEventResult:
        self.calls.append(
            (
                "mark_event",
                {
                    "kind": kind,
                    "payload": dict(payload or {}),
                    "expected_run_id": expected_run_id,
                },
            )
        )
        if self._mark_error is not None:
            raise self._mark_error
        return MarkEventResult(
            run_id=expected_run_id or self._active_run_id or "ep-001",
            kind=kind,
            stamp=Stamp(
                source_ns=None,
                clock_domain="monotonic",
                server_monotonic_ns=999_000_000,
                wall_time_ns=1_700_000_000_000_000_000,
            ),
        )

    def stop(self, **kwargs: Any) -> AcquisitionStatus:
        self.calls.append(("stop", dict(kwargs)))
        if self._stop_error is not None:
            raise self._stop_error
        run_id = kwargs.get("expected_run_id") or self._active_run_id or "ep-001"
        self._active_run_id = None
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id,
                episode_uuid="uuid-001",
                state="complete",
            ),
            run_dir=f"/var/lib/stator/runs/{run_id}",
            outcome=kwargs.get("outcome", "success"),
        )

    def cancel(
        self, *, expected_run_id: str = "", reason: str = ""
    ) -> AcquisitionStatus:
        self.calls.append(
            ("cancel", {"expected_run_id": expected_run_id, "reason": reason})
        )
        if self._cancel_error is not None:
            raise self._cancel_error
        run_id = expected_run_id or self._active_run_id or "ep-001"
        self._active_run_id = None
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id,
                episode_uuid="uuid-001",
                state="canceled",
            ),
            outcome="aborted",
            op_status="canceled",
        )

    def get_status(self, *, run_id: str = "") -> AcquisitionStatus:
        self.calls.append(("get_status", {"run_id": run_id}))
        active = self._active_run_id
        state = "recording" if active else "idle"
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id or active or "",
                state=state,  # type: ignore[arg-type]
            ),
        )

    def upload_sidecar(
        self,
        *,
        run_id: str,
        producer_id: str,
        stream_name: str,
        payload: bytes,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
    ) -> SidecarResult:
        self.calls.append(
            (
                "upload_sidecar",
                {
                    "run_id": run_id,
                    "producer_id": producer_id,
                    "stream_name": stream_name,
                    "payload": payload,
                    "media_type": media_type,
                    "chunk_size": chunk_size,
                },
            )
        )
        return SidecarResult(
            run_id=run_id,
            relative_path=f"sidecars/{producer_id}/{stream_name}",
            bytes_written=len(payload),
            sha256_hex=hashlib.sha256(payload).hexdigest(),
        )

    def stream_sidecar(
        self,
        chunks: Iterable[SidecarChunk],
        *,
        trace_id: str = "",
        timeout_s: float | None = None,
        live: bool = False,
        on_cancel_handle: Any = None,
        rpc_metadata: Any = None,
        traceparent: str = "",
    ) -> SidecarResult:
        chunk_list = list(chunks)
        data = b"".join(c.data for c in chunk_list)
        first = chunk_list[0]
        self.calls.append(
            (
                "stream_sidecar",
                {
                    "chunks": chunk_list,
                    "trace_id": trace_id,
                    "timeout_s": timeout_s,
                    "live": live,
                    "on_cancel_handle": on_cancel_handle,
                    "rpc_metadata": rpc_metadata,
                    "traceparent": traceparent,
                },
            )
        )
        return SidecarResult(
            run_id=first.run_id,
            relative_path=f"sidecars/{first.producer_id}/{first.stream_name}",
            bytes_written=len(data),
            sha256_hex=hashlib.sha256(data).hexdigest(),
        )


class FakeServoSession:
    def __init__(
        self,
        groups: list[str],
        *,
        ttl_s: float,
        stop_on_exit: bool,
        events: list[str],
        close_error: Exception | None = None,
        reply_timeout_s: float | None = None,
    ) -> None:
        self.groups = list(groups)
        self.ttl_s = ttl_s
        self.stop_on_exit = stop_on_exit
        self.reply_timeout_s = reply_timeout_s
        self._events = events
        self._close_error = close_error
        self.sent: list[ServoCommand] = []
        self.cancel_calls: int = 0
        self.close_cancel_calls: list[bool] = []
        self.closed = False

    def __enter__(self) -> FakeServoSession:
        return self

    def send(self, command: ServoCommand) -> None:
        assert not self.closed
        self.sent.append(command)

    def cancel(self) -> None:
        self.cancel_calls += 1
        self._events.append("servo.cancel")

    def close(self, *, cancel: bool = False) -> None:
        self.close_cancel_calls.append(cancel)
        if self.closed:
            return
        self.closed = True
        self._events.append(f"servo.close(stop_on_exit={self.stop_on_exit})")
        if self._close_error is not None:
            raise self._close_error


class FakeRobotClient:
    def __init__(
        self,
        *,
        spec: EmbodimentSpec | None = None,
        tools: Sequence[ToolSpec] = (),
        tool_list_error: Exception | None = None,
        tool_responses: dict[str, ToolCallResult] | None = None,
        acquisition: FakeAcquisitionClient | None = None,
        snapshot: StateSnapshot | None = None,
        servo_close_error: Exception | None = None,
        release_lease_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self._spec = spec or _make_spec()
        self.tools = FakeToolClient(
            tools,
            list_error=tool_list_error,
            call_responses=tool_responses,
        )
        self.acquisition = acquisition or FakeAcquisitionClient()
        self._snapshot = snapshot
        self._servo_close_error = servo_close_error
        self._release_lease_error = release_lease_error
        self._close_error = close_error

        self.init_kwargs: dict[str, Any] = {}
        self.described = False
        self.leases: dict[str, LeaseInfo] = {}
        self._epoch = 0
        self.acquire_calls: list[dict[str, Any]] = []
        self.release_calls: list[str] = []
        self.observe_calls: list[dict[str, Any]] = []
        self.stop_result: StopResult | None = StopResult(
            operation_id="op_stop",
            stop_confirmed="true",
            status="succeeded",
        )
        self.stop_calls: list[dict[str, Any]] = []
        self.servo_sessions: list[FakeServoSession] = []
        self.events: list[str] = []
        self.closed = False

    def __call__(self, **kwargs: Any) -> FakeRobotClient:
        self.init_kwargs = dict(kwargs)
        return self

    @property
    def spec(self) -> EmbodimentSpec:
        return self._spec

    @property
    def lease(self) -> LeaseInfo | None:
        return self.leases.get("body") or next(iter(self.leases.values()), None)

    def lease_for(self, resource: str = "body") -> LeaseInfo | None:
        return self.leases.get(resource)

    def describe(self) -> EmbodimentSpec:
        self.described = True
        self.events.append("client.describe")
        return self._spec

    def inspect(self) -> InspectResult:
        return InspectResult(
            session_id="sess-1",
            phase="active" if self.leases else "idle",
            active_leases=dict(self.leases),
            last_operation_id="op-9",
            last_stop_confirmed=None,
            operations=(),
            operational_mode="automatic",
        )

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: str = "exclusive",
        stop_on_takeover: bool = False,
        auto_renew: bool = True,
    ) -> LeaseInfo:
        self._epoch += 1
        self.acquire_calls.append(
            {
                "resource": resource,
                "mode": mode,
                "stop_on_takeover": stop_on_takeover,
                "auto_renew": auto_renew,
            }
        )
        info = LeaseInfo(
            lease_id=f"lease-{self._epoch}",
            client_id=self.init_kwargs.get("client_id", "stator_teleop"),
            lease_epoch=self._epoch,
            session_id="sess-1",
            acquired_monotonic_s=10.0,
            expires_monotonic_s=25.0,
            duration_s=15.0,
            resource=resource,
        )
        self.leases[resource] = info
        self.events.append(
            f"client.acquire_lease(resource={resource},epoch={self._epoch})"
        )
        return info

    def release_lease(self, *, resource: str = "body") -> None:
        self.release_calls.append(resource)
        self.events.append(f"client.release_lease(resource={resource})")
        self.leases.pop(resource, None)
        if self._release_lease_error is not None:
            raise self._release_lease_error

    def observe(
        self,
        groups: Sequence[str] | None = None,
        *,
        include_image_manifest: bool = True,
    ) -> StateSnapshot:
        self.observe_calls.append(
            {
                "groups": list(groups) if groups is not None else None,
                "include_image_manifest": include_image_manifest,
            }
        )
        assert self._snapshot is not None
        return self._snapshot

    def servo_session(
        self,
        groups: Sequence[str],
        *,
        ttl_s: float = 0.1,
        stop_on_exit: bool = True,
        reply_timeout_s: float | None = None,
    ) -> FakeServoSession:
        sess = FakeServoSession(
            list(groups),
            ttl_s=ttl_s,
            stop_on_exit=stop_on_exit,
            events=self.events,
            close_error=self._servo_close_error,
            reply_timeout_s=reply_timeout_s,
        )
        self.servo_sessions.append(sess)
        self.events.append("client.servo_session")
        return sess

    def stop(
        self,
        level: str = "controlled_stop",
        *,
        groups: Sequence[str] | None = None,
    ) -> StopResult | None:
        self.stop_calls.append({"level": level, "groups": groups})
        self.events.append(f"client.stop({level})")
        return self.stop_result

    def close(self) -> None:
        self.closed = True
        self.events.append("client.close")
        if self._close_error is not None:
            raise self._close_error


def test_check_capabilities_ready_station() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(
        target="10.0.0.5:50051",
        client_id="op-station",
        lease_s=20.0,
        rpc_timeout_s=5.0,
        client_factory=fake,
    )
    sink.connect()

    assert fake.described is True
    assert fake.init_kwargs == {
        "target": "10.0.0.5:50051",
        "client_id": "op-station",
        "lease_s": 20.0,
        "acquire_lease": False,
        "rpc_timeout_s": 5.0,
    }

    caps = sink.check_capabilities(
        arm_groups=("left_arm", "right_arm"),
        hand_groups=("left_hand", "right_hand"),
    )
    assert caps["ok"] is True
    assert caps["protocol_revision"] == PROTOCOL_REVISION
    assert caps["robot_type"] == "tianji_sharpa"
    assert caps["robot_id"] == "tianji-01"
    assert caps["station"]["site"] == "lab"
    assert caps["provenance"]["spec_version"] == "3.0"
    assert "body" in caps["lease_resources"]
    assert "recording" in caps["lease_resources"]
    assert caps["recorder_available"] is True
    assert caps["acquisition_info"]["collection_modes"] == ["teleop", "autonomous"]
    assert caps["issues"] == []
    assert caps["arms"]["left_arm"]["supports_servo_pose"] is True
    assert caps["arms"]["left_arm"]["base_frame"] == "torso"
    assert caps["arms"]["left_arm"]["tip_frame"] == "TCP_Link_L"
    assert caps["arms"]["right_arm"]["supports_servo_pose"] is True
    assert caps["hands"]["left_hand"]["supports_servo_joint"] is True
    assert caps["hands"]["left_hand"]["dof"] == 22
    assert caps["hands"]["right_hand"]["supports_servo_joint"] is True


def test_check_capabilities_missing_servo_pose_and_missing_group() -> None:
    fake = FakeRobotClient(
        spec=_make_spec(
            arm_caps=("move_ptp",),
            arm_modes=("joint_trajectory",),
            include_right_hand=False,
        ),
    )
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    caps = sink.check_capabilities(
        arm_groups=("left_arm", "right_arm"),
        hand_groups=("left_hand", "right_hand"),
    )
    assert caps["ok"] is False
    assert caps["recorder_available"] is True
    assert caps["arms"]["left_arm"]["supports_servo_pose"] is False
    assert caps["arms"]["left_arm"]["allowed_modes"] == ["joint_trajectory"]
    assert caps["hands"]["right_hand"]["exists"] is False
    assert any(
        "left_arm" in issue and "servo_pose" in issue for issue in caps["issues"]
    )
    assert any(
        "right_arm" in issue and "servo_pose" in issue for issue in caps["issues"]
    )
    assert any(
        "right_hand" in issue and "not found" in issue for issue in caps["issues"]
    )


def test_check_capabilities_unavailable_acquisition_service() -> None:
    fake = FakeRobotClient(
        spec=_make_spec(),
        acquisition=FakeAcquisitionClient(
            service_info_error=RuntimeError("DataAcquisitionService unimplemented")
        ),
    )
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    caps = sink.check_capabilities(
        arm_groups=("left_arm", "right_arm"),
        hand_groups=("left_hand", "right_hand"),
    )
    assert caps["ok"] is True
    assert caps["recorder_available"] is False
    assert "acquisition_info" not in caps
    assert caps["issues"] == []


def test_tls_config_passthrough_to_robot_client(tmp_path: Path) -> None:
    ca = tmp_path / "ca.pem"
    cert = tmp_path / "client.pem"
    key = tmp_path / "client.key"
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(
        target="cell.litchi.internal:50051",
        client_factory=fake,
        tls=TlsSettings(
            ca_cert_path=ca,
            cert_path=cert,
            key_path=key,
            server_name_override="cell.litchi.internal",
        ),
    )
    sink.connect()
    assert fake.init_kwargs["tls"] == TlsConfig(
        ca_cert_path=str(ca),
        cert_path=str(cert),
        key_path=str(key),
        server_name_override="cell.litchi.internal",
    )


def test_send_servo_heterogeneous_single_rpc() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    left_pose = Pose("torso", 0.35, 0.25, 0.45, 0.0, 0.0, 0.0, 1.0)
    right_pose = Pose("torso", 0.35, -0.25, 0.42, 0.0, 0.70710678, 0.0, 0.70710678)
    left_q = tuple(0.01 * i for i in range(22))
    right_q = tuple(0.02 * i for i in range(22))

    with pytest.raises(RuntimeError, match="start_servo"):
        sink.send_servo(TeleopCommand(arm_poses={"left_arm": left_pose}))

    sink.start_servo(
        ("left_arm", "right_arm", "left_hand", "right_hand"),
        ttl_s=0.15,
    )
    assert len(fake.servo_sessions) == 1
    servo = fake.servo_sessions[0]
    assert servo.groups == ["left_arm", "right_arm", "left_hand", "right_hand"]
    assert servo.ttl_s == pytest.approx(0.15)
    assert servo.stop_on_exit is True

    sink.send_servo(TeleopCommand())
    assert servo.sent == []

    cmd = TeleopCommand(
        arm_poses={"left_arm": left_pose, "right_arm": right_pose},
        hand_joints={"left_hand": left_q, "right_hand": right_q},
        ttl_s=0.12,
        max_linear_step_m=0.05,
        max_angular_step_rad=0.25,
        max_joint_step_rad=0.30,
    )
    sink.send_servo(cmd)

    assert len(servo.sent) == 1
    sent_cmd = servo.sent[0]
    assert isinstance(sent_cmd, ServoCommand)
    assert sent_cmd.ttl_s == pytest.approx(0.12)
    assert sent_cmd.setpoint is not None
    assert len(sent_cmd.setpoint.targets) == 4

    by_group = {t.group: t for t in sent_cmd.setpoint.targets}
    assert set(by_group) == {"left_arm", "right_arm", "left_hand", "right_hand"}

    lt = by_group["left_arm"]
    assert lt.pose is not None
    assert lt.pose.frame_id == "torso"
    assert (lt.pose.x, lt.pose.y, lt.pose.z) == pytest.approx((0.35, 0.25, 0.45))
    assert lt.max_linear_step_m == pytest.approx(0.05)
    assert lt.max_angular_step_rad == pytest.approx(0.25)

    rt = by_group["right_arm"]
    assert rt.pose is not None
    assert rt.pose.frame_id == "torso"
    assert (rt.pose.x, rt.pose.y, rt.pose.z) == pytest.approx((0.35, -0.25, 0.42))

    lh = by_group["left_hand"]
    assert isinstance(lh.joints, JointVector)
    assert len(lh.joints.positions) == 22
    assert lh.joints.positions == pytest.approx(left_q)
    assert lh.max_joint_step_rad == pytest.approx(0.30)

    rh = by_group["right_hand"]
    assert isinstance(rh.joints, JointVector)
    assert len(rh.joints.positions) == 22
    assert rh.joints.positions == pytest.approx(right_q)
    assert rh.max_joint_step_rad == pytest.approx(0.30)


def test_start_servo_closes_prior_session() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    sink.start_servo(("left_arm",), ttl_s=0.1)
    first = fake.servo_sessions[0]
    assert first.closed is False

    sink.start_servo(("left_arm", "right_arm"), ttl_s=0.2)
    second = fake.servo_sessions[1]
    assert first.closed is True
    assert second.closed is False


def test_acquire_release_lease_inspect_and_stop() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    epoch1 = sink.acquire_lease(mode="exclusive", stop_on_takeover=True)
    assert epoch1 == 1
    assert fake.acquire_calls[-1] == {
        "resource": "body",
        "mode": "exclusive",
        "stop_on_takeover": True,
        "auto_renew": True,
    }

    inspected = sink.inspect()
    assert inspected["phase"] == "active"
    assert "body" in inspected["active_leases"]
    assert inspected["active_leases"]["body"]["lease_epoch"] == 1

    epoch2 = sink.acquire_lease(mode="takeover", stop_on_takeover=False)
    assert epoch2 == 2
    assert fake.acquire_calls[-1] == {
        "resource": "body",
        "mode": "takeover",
        "stop_on_takeover": False,
        "auto_renew": True,
    }

    sink.start_servo(("left_arm",), ttl_s=0.1)
    sink.stop()
    sink.stop(level="immediate_cut", groups=("left_arm", "left_hand"))
    assert fake.stop_calls == [
        {"level": "controlled_stop", "groups": None},
        {"level": "immediate_cut", "groups": ["left_arm", "left_hand"]},
    ]

    fake.events.clear()
    sink.release_lease()
    assert fake.events == [
        "servo.close(stop_on_exit=True)",
        "client.release_lease(resource=body)",
    ]
    assert fake.servo_sessions[0].closed is True
    assert fake.lease is None


@pytest.mark.parametrize(
    ("stop_result", "groups", "match"),
    [
        (None, None, "no stop confirmation"),
        (
            StopResult(
                operation_id="op_1",
                stop_confirmed="unknown",
                status="succeeded",
            ),
            None,
            "stop_confirmed='unknown'",
        ),
        (
            StopResult(
                operation_id="op_2",
                stop_confirmed="unknown",
                status="accepted",
            ),
            None,
            "stop_confirmed='unknown'",
        ),
        (
            StopResult(
                operation_id="op_3",
                stop_confirmed="false",
                status="succeeded",
            ),
            None,
            "stop_confirmed='false'",
        ),
        (
            StopResult(
                operation_id="op_4",
                stop_confirmed="false",
                status="accepted",
            ),
            None,
            "stop_confirmed='false'",
        ),
        (
            StopResult(
                operation_id="op_5",
                stop_confirmed="true",
                status="succeeded",
                per_group_confirmed={"left_arm": "true", "right_arm": "unknown"},
            ),
            ("left_arm", "right_arm"),
            "unconfirmed per-group",
        ),
        (
            StopResult(
                operation_id="op_6",
                stop_confirmed="true",
                status="succeeded",
                per_group_confirmed={"left_arm": "true", "right_arm": "false"},
            ),
            ("left_arm", "right_arm"),
            "unconfirmed per-group",
        ),
        (
            StopResult(
                operation_id="op_7",
                stop_confirmed="true",
                status="succeeded",
                per_group_confirmed={"left_arm": "true"},
            ),
            ("left_arm", "right_arm"),
            "omitted requested groups",
        ),
    ],
)
def test_sink_stop_rejects_unconfirmed_or_contradictory_stop_result(
    stop_result: StopResult | None,
    groups: Sequence[str] | None,
    match: str,
) -> None:
    fake = FakeRobotClient(spec=_make_spec())
    fake.stop_result = stop_result
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()
    with pytest.raises(RuntimeError, match=match):
        sink.stop("controlled_stop", groups=groups)


def test_observe_handles_valid_and_missing_tcp_pose_faults_and_monotonic_ns() -> None:
    stamp = Stamp(
        source_ns=1_000_000,
        clock_domain="monotonic",
        server_monotonic_ns=123_456_000_000,
    )
    left_hand_names = tuple(f"left_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    right_hand_names = tuple(f"right_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    left_q = {name: 0.05 * i for i, name in enumerate(left_hand_names)}
    right_q = {name: 0.03 * i for i, name in enumerate(right_hand_names)}

    snapshot = StateSnapshot(
        session_id="sess-1",
        server_monotonic_ns=123_456_000_000,
        active_faults=(
            Fault(
                fault_id=FaultId(source="arm_left", code="TORQUE_LIMIT"),
                origin="system",
                severity="warn",
                title="Left arm torque near limit",
            ),
        ),
        active_acquisition=ActiveAcquisitionSummary(
            run_id="sup_run_01",
            state="recording",
        ),
        groups={
            "left_arm": JointGroupSample(
                group="left_arm",
                stamp=stamp,
                positions={"left_j1": 0.1},
                velocities={},
                efforts={},
                units={"left_j1": "rad"},
                control_mode="servo_pose",
                holding=False,
                tcp_pose=Pose3D("torso", 0.4, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0),
                joint_order=("left_j1",),
            ),
            "right_arm": JointGroupSample(
                group="right_arm",
                stamp=stamp,
                positions={"right_j1": -0.1},
                velocities={},
                efforts={},
                units={"right_j1": "rad"},
                control_mode="servo_pose",
                holding=False,
                tcp_pose=None,
                joint_order=("right_j1",),
            ),
            "left_hand": JointGroupSample(
                group="left_hand",
                stamp=stamp,
                positions=left_q,
                velocities={},
                efforts={},
                units={n: "rad" for n in left_hand_names},
                control_mode="servo_joint",
                holding=False,
                joint_order=left_hand_names,
            ),
            "right_hand": JointGroupSample(
                group="right_hand",
                stamp=stamp,
                positions=right_q,
                velocities={},
                efforts={},
                units={n: "rad" for n in right_hand_names},
                control_mode="servo_joint",
                holding=False,
                joint_order=right_hand_names,
            ),
        },
    )

    fake = FakeRobotClient(spec=_make_spec(), snapshot=snapshot)
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    obs = sink.observe(
        arm_groups=("left_arm", "right_arm"),
        hand_groups=("left_hand", "right_hand"),
    )
    assert fake.observe_calls == [
        {
            "groups": ["left_arm", "right_arm", "left_hand", "right_hand"],
            "include_image_manifest": False,
        }
    ]
    assert obs.server_monotonic_ns == 123_456_000_000
    assert obs.stamp_s == pytest.approx(123.456)
    assert obs.active_faults == ("warn:arm_left:TORQUE_LIMIT",)
    assert obs.active_run_id == "sup_run_01"
    assert set(obs.arm_poses) == {"left_arm"}
    assert obs.arm_poses["left_arm"] == Pose("torso", 0.4, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0)
    assert len(obs.hand_positions["left_hand"]) == 22
    assert obs.hand_positions["left_hand"] == pytest.approx(
        tuple(left_q[n] for n in left_hand_names)
    )
    assert obs.hand_positions["right_hand"] == pytest.approx(
        tuple(right_q[n] for n in right_hand_names)
    )


def test_drop_proof_close_idempotent_and_resilient() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()
    sink.acquire_lease()
    sink.start_servo(("left_arm",), ttl_s=0.1)
    fake.events.clear()

    sink.close()
    assert fake.events == [
        "servo.close(stop_on_exit=True)",
        "client.release_lease(resource=body)",
        "client.close",
    ]

    sink.close()
    assert fake.events == [
        "servo.close(stop_on_exit=True)",
        "client.release_lease(resource=body)",
        "client.close",
    ]

    failing_fake = FakeRobotClient(
        spec=_make_spec(),
        servo_close_error=RuntimeError("servo boom"),
        release_lease_error=RuntimeError("lease boom"),
        close_error=RuntimeError("channel boom"),
    )
    sink2 = StatorControlSink(target="localhost:50051", client_factory=failing_fake)
    sink2.connect()
    sink2.acquire_lease()
    sink2.start_servo(("left_arm",), ttl_s=0.1)
    failing_fake.events.clear()

    sink2.close()
    assert failing_fake.events == [
        "servo.close(stop_on_exit=True)",
        "client.release_lease(resource=body)",
        "client.close",
    ]
    assert failing_fake.closed is True


def test_data_acquisition_lifecycle_recording_lease_sidecar_and_errors() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(
        target="localhost:50051",
        client_id="teleop-op-1",
        client_factory=fake,
    )
    sink.connect()
    sink.acquire_lease(resource="body")
    assert "body" in fake.leases
    assert "recording" not in fake.leases

    start_res = sink.start_recording(
        run_id="run-42",
        collection_mode="teleop",
        task="fold the blue towel",
        task_id="fold_cloth_v1",
        operator_id="op_alice",
        tags={"task": "fold_cloth"},
        metadata={"operator": "alice", "station": "tianji-01"},
    )
    assert start_res["run_id"] == "run-42"
    assert start_res["recording"] is True
    assert start_res["state"] == "recording"
    # Recording lease acquired separately from body lease.
    assert "body" in fake.leases
    assert "recording" in fake.leases
    assert fake.acquisition.calls[-1][0] == "start"
    start_args = fake.acquisition.calls[-1][1]
    assert start_args["run_id"] == "run-42"
    assert start_args["task"] == "fold the blue towel"
    assert start_args["task_id"] == "fold_cloth_v1"
    assert start_args["operator_id"] == "op_alice"
    assert start_args["tags"] == {"task": "fold_cloth"}

    mark_res = sink.mark_recording(
        "clutch_engage", {"side": "left"}, expected_run_id="run-42"
    )
    assert mark_res["ok"] is True
    assert mark_res["run_id"] == "run-42"
    assert mark_res["server_monotonic_ns"] == 999_000_000
    assert fake.acquisition.calls[-1] == (
        "mark_event",
        {
            "kind": "clutch_engage",
            "payload": {"side": "left"},
            "expected_run_id": "run-42",
        },
    )

    payload = b'{"kind":"header","run_id":"run-42"}\n'
    upload_res = sink.upload_sidecar(run_id="run-42", payload=payload)
    assert upload_res["run_id"] == "run-42"
    assert upload_res["relative_path"] == "sidecars/teleop-op-1/teleop_input.jsonl"
    assert upload_res["bytes_written"] == len(payload)
    assert upload_res["sha256_hex"] == hashlib.sha256(payload).hexdigest()

    stop_res = sink.stop_recording(
        expected_run_id="run-42",
        outcome="discard",
        outcome_reason="object slipped",
        tags_update={"quality": "discard"},
        metadata_update={"retry": True},
    )
    assert stop_res["run_id"] == "run-42"
    assert stop_res["outcome"] == "discard"
    assert stop_res["recording"] is False
    # Auto-acquired recording lease is released while body lease remains intact.
    assert "recording" not in fake.leases
    assert "body" in fake.leases

    # Cancel lifecycle also acquires/releases recording lease cleanly.
    sink.start_recording(run_id="run-43")
    assert "recording" in fake.leases
    cancel_res = sink.cancel_recording(expected_run_id="run-43", reason="aborted")
    assert cancel_res["state"] == "canceled"
    assert "recording" not in fake.leases
    assert "body" in fake.leases

    # Errors on start release the auto-acquired recording lease cleanly.
    err_fake = FakeRobotClient(
        spec=_make_spec(),
        acquisition=FakeAcquisitionClient(
            start_error=StatorClientError(
                "already recording", error_code="already_active"
            ),
            mark_error=StatorClientError(
                "no active episode", error_code="precondition_failed"
            ),
            stop_error=StatorClientError(
                "no active episode", error_code="precondition_failed"
            ),
        ),
    )
    err_sink = StatorControlSink(target="localhost:50051", client_factory=err_fake)
    err_sink.connect()

    with pytest.raises(StatorClientError, match="already recording"):
        err_sink.start_recording()
    assert "recording" not in err_fake.leases
    with pytest.raises(StatorClientError, match="no active episode"):
        err_sink.mark_recording("test")
    with pytest.raises(StatorClientError, match="no active episode"):
        err_sink.stop_recording(outcome="discard")
    assert "recording" not in err_fake.leases


def test_jsonl_input_sidecar_roundtrip(tmp_path: Path) -> None:
    sidecar_path = tmp_path / "nested" / "run-99.jsonl"
    arm_sample = ArmInputSample(
        side="left",
        pose=Pose("torso", 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0),
        gripped=True,
        stamp_s=100.25,
        raw_grip=0.92,
    )
    hand_names = tuple(f"left_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    hand_positions = tuple(0.05 * i for i in range(22))
    hand_sample = HandInputSample(
        side="left",
        joint_names=hand_names,
        positions=hand_positions,
        stamp_s=100.26,
    )
    trigger = TriggerEvent(
        kind="episode_discard",
        stamp_s=101.0,
        side="right",
        source="foot_pedal",
        payload={"reason": "drop"},
    )

    with JsonlInputSidecar(
        sidecar_path,
        run_id="run-99",
        metadata={"profile": "tianji-sharpa", "rate_hz": 60.0},
    ) as sidecar:
        assert sidecar.path == sidecar_path
        assert sidecar.run_id == "run-99"
        assert sidecar.closed is False
        sidecar.write_arm(arm_sample)
        sidecar.write_hand(hand_sample)
        sidecar.write_trigger(trigger)

    assert sidecar.closed is True
    sidecar.close()
    with pytest.raises(RuntimeError, match="closed"):
        sidecar.write_trigger(trigger)

    lines = sidecar_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    records = [json.loads(line) for line in lines]

    header = records[0]
    assert header["kind"] == "header"
    assert header["run_id"] == "run-99"
    assert isinstance(header["unix_wall_s"], float)
    assert isinstance(header["monotonic_s"], float)
    assert header["metadata"] == {"profile": "tianji-sharpa", "rate_hz": 60.0}

    arm_rec = records[1]
    assert arm_rec == {
        "kind": "arm",
        "side": "left",
        "stamp_s": 100.25,
        "gripped": True,
        "raw_grip": 0.92,
        "pose": {
            "frame_id": "torso",
            "x": 0.1,
            "y": 0.2,
            "z": 0.3,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
        },
    }

    hand_rec = records[2]
    assert hand_rec["kind"] == "hand"
    assert hand_rec["side"] == "left"
    assert hand_rec["stamp_s"] == pytest.approx(100.26)
    assert hand_rec["joint_names"] == list(hand_names)
    assert hand_rec["positions"] == pytest.approx(list(hand_positions))

    trig_rec = records[3]
    assert trig_rec == {
        "kind": "trigger",
        "trigger_kind": "episode_discard",
        "stamp_s": 101.0,
        "side": "right",
        "source": "foot_pedal",
        "payload": {"reason": "drop"},
    }


def test_jsonl_input_sidecar_record_command_and_buffered_writes(
    tmp_path: Path,
) -> None:
    sidecar_path = tmp_path / "targets.jsonl"
    cmd = TeleopCommand(
        arm_poses={
            "left_arm": Pose("torso", 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0),
        },
        arm_joints={"right_arm": (0.1, -0.2, 0.3)},
        hand_joints={"left_hand": (0.4, 0.5, 0.6)},
    )

    flush_count = 0

    with JsonlInputSidecar(sidecar_path, run_id="cmd-run") as sidecar:
        fh = sidecar._fh
        assert fh is not None
        orig_flush = fh.flush

        class _FlushCounterProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(fh, name)

            def write(self, data: str) -> int:
                return fh.write(data)

            def flush(self) -> None:
                nonlocal flush_count
                flush_count += 1
                orig_flush()

            def close(self) -> None:
                fh.close()

        sidecar._fh = _FlushCounterProxy()  # type: ignore[assignment]
        for i in range(10):
            sidecar.record_command(10.0 + 0.01 * i, cmd)
        # No per-line flush on the hot path
        assert flush_count == 0

    # Close flushes once
    assert flush_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        sidecar.record_command(11.0, cmd)

    records = [
        json.loads(line)
        for line in sidecar_path.read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["kind"] == "header"
    arm_targets = [r for r in records if r["kind"] == "arm_target"]
    hand_targets = [r for r in records if r["kind"] == "hand_target"]
    assert len(arm_targets) == 20  # 10 pose + 10 joint
    assert len(hand_targets) == 10
    assert arm_targets[0]["group"] == "left_arm"
    assert arm_targets[0]["pose"]["x"] == pytest.approx(0.1)
    assert arm_targets[1]["group"] == "right_arm"
    assert arm_targets[1]["positions"] == pytest.approx([0.1, -0.2, 0.3])
    assert hand_targets[0]["group"] == "left_hand"
    assert hand_targets[0]["positions"] == pytest.approx([0.4, 0.5, 0.6])


def test_f9_f11_f5_sink_delegates_directly_to_sdk_without_stub() -> None:
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    acq = FakeAcquisitionClient()
    fake = FakeRobotClient(spec=_make_spec(), acquisition=acq)
    sink = StatorControlSink(
        target="localhost:50051",
        rpc_timeout_s=4.5,
        servo_reply_timeout_s=0.35,
        client_factory=fake,
    )
    sink.connect()
    try:
        assert not hasattr(acq, "_stub")
        assert sink.supports_live_sidecar is True

        sink.start_recording(
            run_id="ep_f9_f11",
            traceparent=tp,
            require_action_source=True,
        )
        method, kwargs = acq.calls[-1]
        assert method == "start"
        assert kwargs["trace_id"] == tp
        assert kwargs["traceparent"] == tp
        assert kwargs["require_action_source"] is True

        cancel_cb = lambda _fn: None  # noqa: E731
        chunks = [
            SidecarChunk(
                run_id="ep_f9_f11",
                producer_id="stator_teleop",
                stream_name="teleop_input.jsonl",
                seq=0,
                data=b'{"kind":"header"}\n',
                eof=True,
                sha256_hex=hashlib.sha256(b'{"kind":"header"}\n').hexdigest(),
            )
        ]
        res = sink.stream_sidecar(
            chunks, live=True, on_cancel_handle=cancel_cb, traceparent=tp
        )
        assert res["run_id"] == "ep_f9_f11"
        s_method, s_kwargs = acq.calls[-1]
        assert s_method == "stream_sidecar"
        assert s_kwargs["live"] is True
        assert s_kwargs["on_cancel_handle"] is cancel_cb
        assert s_kwargs["traceparent"] == tp

        sink.start_servo(("left_arm",), ttl_s=0.1)
        assert fake.servo_sessions[-1].reply_timeout_s == pytest.approx(0.35)
        sink.cancel_servo()
        assert fake.servo_sessions[-1].cancel_calls == 1
    finally:
        sink.close()
    assert fake.servo_sessions[-1].close_cancel_calls == [True]


def test_f7_live_sidecar_drop_stats_and_local_fallback_in_session(
    tmp_path: Path,
) -> None:
    import threading

    from stator_teleop.core import (
        TIANJI_SHARPA_PROFILE,
        RecordingConfig,
        RobotStateSnapshot,
        SessionConfig,
    )
    from stator_teleop.session import TeleopSession
    from stator_teleop.sink import LiveSidecarStream

    # 1. LiveSidecarStream unit test: tracks lines_attempted/accepted/dropped/first_drop_seq
    gate = threading.Event()
    received_bytes = bytearray()

    def _blocked_stream(chunks: Iterable[SidecarChunk]) -> dict[str, Any]:
        gate.wait(timeout=2.0)
        for ch in chunks:
            received_bytes.extend(ch.data)
        return {
            "run_id": "ep_drop_unit",
            "relative_path": "sidecars/op/teleop_input.jsonl",
            "bytes_written": len(received_bytes),
            "sha256_hex": hashlib.sha256(received_bytes).hexdigest(),
        }

    stream = LiveSidecarStream(
        stream_fn=_blocked_stream,
        run_id="ep_drop_unit",
        producer_id="op",
        max_queue_items=2,
    )
    assert stream.enqueue(b"line0\n") is True
    assert stream.enqueue(b"line1\n") is True
    assert stream.enqueue(b"line2\n") is False
    assert stream.enqueue(b"line3\n") is False
    snap = stream.stats()
    assert snap["lines_attempted"] == 4
    assert snap["lines_accepted"] == 2
    assert snap["lines_dropped"] == 2
    assert snap["dropped_chunks"] == 2
    assert snap["first_drop_seq"] == 2
    assert snap["complete"] is False
    assert stream.dropped_chunks == 2
    gate.set()
    stream.start()
    stream.finish(timeout_s=2.0)

    # 2. TeleopSession: when dropped_chunks > 0 without local file -> reports incomplete in metadata_update & summary
    class _LiveDropSink:
        supports_live_sidecar = True
        sidecar_producer_id = "teleop_f7"

        def __init__(self) -> None:
            self.stop_metadata_updates: list[dict[str, Any]] = []
            self.uploaded_payloads: list[tuple[str, bytes]] = []
            self.stream_aborted_or_finished = 0

        def connect(self) -> None:
            return None

        def check_capabilities(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True, "issues": []}

        def acquire_lease(self, **_kw: Any) -> int:
            return 1

        def release_lease(self, **_kw: Any) -> None:
            return None

        def observe(self, arm_groups: Sequence[str], _h: Any) -> RobotStateSnapshot:
            return RobotStateSnapshot(
                arm_poses={g: Pose("torso", 0.3, 0.0, 0.4) for g in arm_groups},
                stamp_s=0.0,
            )

        def start_servo(self, *_a: Any, **_kw: Any) -> None:
            return None

        def send_servo(self, _cmd: Any) -> None:
            return None

        def stop(self, *_a: Any, **_kw: Any) -> None:
            return None

        def start_recording(
            self, *, run_id: str | None = None, **_kw: Any
        ) -> dict[str, Any]:
            return {"run_id": run_id or "ep_f7", "status": "recording"}

        def mark_recording(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def stop_recording(
            self, *, metadata_update: Mapping[str, Any] | None = None, **_kw: Any
        ) -> dict[str, Any]:
            self.stop_metadata_updates.append(dict(metadata_update or {}))
            return {"ok": True, "status": "complete"}

        def stream_sidecar(
            self,
            chunks: Iterable[SidecarChunk],
            *,
            live: bool = False,
            on_cancel_handle: Any = None,
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del live, on_cancel_handle, traceparent
            buf = bytearray()
            rid = "ep_f7"
            for ch in chunks:
                rid = ch.run_id
                buf.extend(ch.data)
            self.stream_aborted_or_finished += 1
            return {
                "run_id": rid,
                "relative_path": "sidecars/teleop_f7/teleop_input.jsonl",
                "bytes_written": len(buf),
                "sha256_hex": hashlib.sha256(buf).hexdigest(),
            }

        def upload_sidecar(
            self,
            *,
            run_id: str,
            payload: bytes,
            stream_name: str = "teleop_input.jsonl",
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del traceparent
            self.uploaded_payloads.append((run_id, payload))
            return {
                "run_id": run_id,
                "relative_path": f"sidecars/teleop_f7/{stream_name}",
                "bytes_written": len(payload),
                "sha256_hex": hashlib.sha256(payload).hexdigest(),
            }

        def close(self) -> None:
            return None

    # Case A: live-only (no local fallback file) with simulated producer drops
    sink_a = _LiveDropSink()
    sess_a = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False, sidecar_in_run_dir=True, stream_sidecar=True
            )
        ),
        sink_a,
    )
    sess_a.start()
    try:
        sess_a.start_episode(run_id="ep_f7_live_only")
        assert sess_a._live_sidecar is not None
        with sess_a._live_sidecar._cond:
            sess_a._live_sidecar._lines_attempted += 5
            sess_a._live_sidecar._lines_dropped += 5
            sess_a._live_sidecar._first_drop_seq = 1
        sess_a.stop_episode(outcome="success")
        meta_a = sink_a.stop_metadata_updates[-1]
        assert meta_a["teleop_sidecar_dropped_chunks"] == 5
        assert meta_a["teleop_sidecar_complete"] is False
        assert meta_a["teleop_sidecar_stats"]["lines_dropped"] == 5
        assert meta_a["teleop_sidecar_stats"]["first_drop_seq"] == 1
        summary_a = sess_a.stats.recording_runs[-1]
        assert summary_a["sidecar_dropped_chunks"] == 5
        assert summary_a["sidecar_complete"] is False
        assert sink_a.uploaded_payloads == []
    finally:
        sess_a.close()

    # Case B: live + local sidecar_dir fallback when dropped_chunks > 0 -> prefers complete local file
    sink_b = _LiveDropSink()
    sidecar_dir = tmp_path / "local_sidecars"
    sess_b = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink_b,
    )
    sess_b.start()
    try:
        sess_b.start_episode(run_id="ep_f7_fallback")
        assert sess_b.sidecar is not None and sess_b.sidecar.path is not None
        assert sess_b._live_sidecar is not None
        sess_b.sidecar.write_trigger(TriggerEvent(kind="mark", stamp_s=1.23))
        with sess_b._live_sidecar._cond:
            sess_b._live_sidecar._lines_attempted += 3
            sess_b._live_sidecar._lines_dropped += 3
            sess_b._live_sidecar._first_drop_seq = 1
        sess_b.stop_episode(outcome="success")

        assert len(sink_b.uploaded_payloads) == 1
        up_run_id, up_payload = sink_b.uploaded_payloads[0]
        assert up_run_id == "ep_f7_fallback"
        assert up_payload == (sidecar_dir / "ep_f7_fallback.jsonl").read_bytes()
        meta_b = sink_b.stop_metadata_updates[-1]
        assert meta_b["teleop_sidecar_dropped_chunks"] == 3
        assert meta_b["teleop_sidecar_complete"] is True
        assert meta_b["teleop_sidecar_stats"]["fallback_uploaded"] is True
        assert meta_b["teleop_sidecar_sha256"] == hashlib.sha256(up_payload).hexdigest()
        summary_b = sess_b.stats.recording_runs[-1]
        assert summary_b["sidecar_dropped_chunks"] == 3
        assert summary_b["sidecar_complete"] is True
        assert summary_b["sidecar_stats"]["fallback_uploaded"] is True
    finally:
        sess_b.close()


def test_r07_cancel_recording_retains_auto_lease_on_failure_until_retry_succeeds() -> (
    None
):
    """R07: StatorControlSink.cancel_recording keeps auto_recording_lease held on failure."""
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()
    try:
        sink.start_recording(run_id="run-r07")
        assert sink._transport.auto_recording_lease is True
        assert fake.lease_for("recording") is not None

        # Inject rejection on first cancel -> auto_recording_lease MUST remain held
        orig_cancel = fake.acquisition.cancel

        def _reject_once(**_kwargs: Any) -> Any:
            raise RuntimeError("backend cancel rejected")

        fake.acquisition.cancel = _reject_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="backend cancel rejected"):
            sink.cancel_recording(expected_run_id="run-r07", reason="abort")
        assert sink._transport.auto_recording_lease is True
        assert fake.lease_for("recording") is not None
        assert "client.release_lease(resource=recording)" not in fake.events

        # Retry succeeds -> now auto_recording_lease is released
        fake.acquisition.cancel = orig_cancel  # type: ignore[method-assign]
        res = sink.cancel_recording(expected_run_id="run-r07", reason="abort_retry")
        assert res["state"] == "canceled"
        assert res["recording"] is False
        assert sink._transport.auto_recording_lease is False
        assert fake.lease_for("recording") is None
        assert "client.release_lease(resource=recording)" in fake.events
    finally:
        sink.close()


def test_r13_r14_eof_failure_with_zero_drops_retries_local_fallback_with_traceparent(
    tmp_path: Path,
) -> None:
    """R13 + R14 + R19: 0-drop EOF commit failure retries complete local copy and forwards traceparent."""
    from stator_teleop.core import (
        TIANJI_SHARPA_PROFILE,
        RecordingConfig,
        SessionConfig,
        TriggerEvent,
    )
    from stator_teleop.session import TeleopSession

    class _EofFailSink:
        supports_live_sidecar = True
        sidecar_producer_id = "teleop_r14"

        def __init__(self, *, fail_fallback: bool = False) -> None:
            self.fail_fallback = fail_fallback
            self.stream_traceparents: list[str | None] = []
            self.upload_calls: list[tuple[str, bytes, str | None]] = []
            self.stop_metadata_updates: list[dict[str, Any]] = []

        def connect(self) -> None:
            return None

        def check_capabilities(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def acquire_lease(self, **_kw: Any) -> int:
            return 1

        def release_lease(self, **_kw: Any) -> None:
            return None

        def observe(self, *_a: Any, **_kw: Any) -> Any:
            return {}

        def start_servo(self, *_a: Any, **_kw: Any) -> None:
            return None

        def send_servo(self, *_a: Any, **_kw: Any) -> None:
            return None

        def stop(self, *_a: Any, **_kw: Any) -> None:
            return None

        def start_recording(self, **kw: Any) -> dict[str, Any]:
            return {"run_id": kw.get("run_id") or "ep_r14"}

        def mark_recording(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def stop_recording(self, **kw: Any) -> dict[str, Any]:
            self.stop_metadata_updates.append(dict(kw.get("metadata_update") or {}))
            return {"ok": True, "status": "complete"}

        def stream_sidecar(
            self,
            chunks: Iterable[SidecarChunk],
            *,
            live: bool = False,
            on_cancel_handle: Any = None,
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del live, on_cancel_handle
            self.stream_traceparents.append(traceparent)
            for ch in chunks:
                if ch.eof:
                    raise RuntimeError("EOF commit rejected by server")
            raise RuntimeError("stream closed before EOF")

        def upload_sidecar(
            self,
            *,
            run_id: str,
            payload: bytes,
            stream_name: str = "teleop_input.jsonl",
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            self.upload_calls.append((run_id, payload, traceparent))
            if self.fail_fallback:
                raise RuntimeError("fallback upload rejected")
            return {
                "run_id": run_id,
                "relative_path": f"sidecars/teleop_r14/{stream_name}",
                "bytes_written": len(payload),
                "sha256_hex": hashlib.sha256(payload).hexdigest(),
            }

        def close(self) -> None:
            return None

    tp = "00-11111111111111111111111111111111-2222222222222222-01"
    sidecar_dir = tmp_path / "r14_sidecars"

    # Case 1: Owned episode — 0-drop EOF failure falls back to complete local file & forwards traceparent
    sink1 = _EofFailSink(fail_fallback=False)
    sess1 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink1,
    )
    sess1.start()
    try:
        sess1.start_episode(run_id="ep_r14_owned", traceparent=tp)
        assert sess1.sidecar is not None
        sess1.sidecar.write_trigger(TriggerEvent(kind="mark", stamp_s=2.5))
        sess1.stop_episode(outcome="success")

        assert sink1.stream_traceparents == [tp]
        assert len(sink1.upload_calls) == 1
        up_id, up_bytes, up_tp = sink1.upload_calls[0]
        assert up_id == "ep_r14_owned"
        assert up_tp == tp
        assert up_bytes == (sidecar_dir / "ep_r14_owned.jsonl").read_bytes()
        meta = sink1.stop_metadata_updates[-1]
        assert meta["teleop_sidecar_dropped_chunks"] == 0
        assert meta["teleop_sidecar_complete"] is True
        assert meta["teleop_sidecar_stats"]["fallback_uploaded"] is True
        assert (
            "EOF commit rejected" in meta["teleop_sidecar_stats"]["live_finish_error"]
        )
    finally:
        sess1.close()

    # Case 2: Both live EOF and fallback fail -> failure stats preserved & marked incomplete
    sink2 = _EofFailSink(fail_fallback=True)
    sess2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink2,
    )
    sess2.start()
    try:
        sess2.start_episode(run_id="ep_r14_both_fail", traceparent=tp)
        sess2.stop_episode(outcome="success")
        meta2 = sink2.stop_metadata_updates[-1]
        assert meta2["teleop_sidecar_complete"] is False
        assert meta2["teleop_sidecar_stats"]["fallback_uploaded"] is False
        assert (
            "EOF commit rejected" in meta2["teleop_sidecar_stats"]["live_finish_error"]
        )
        assert (
            "fallback upload rejected"
            in meta2["teleop_sidecar_stats"]["fallback_error"]
        )
    finally:
        sess2.close()

    # Case 3: Explicitly attached sidecar (push_sidecar) uses same shared finalizer & recovers on 0-drop EOF
    sink3 = _EofFailSink(fail_fallback=False)
    sess3 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink3,
    )
    sess3.start()
    try:
        sc = sess3.attach_sidecar("ep_r14_attached", traceparent=tp)
        sc.write_trigger(TriggerEvent(kind="mark", stamp_s=3.5))
        pushed = sess3.push_sidecar()
        assert pushed is not None
        assert pushed["complete"] is True
        assert pushed["sidecar_stats"]["fallback_uploaded"] is True
        assert sink3.stream_traceparents == [tp]
        assert len(sink3.upload_calls) == 1
        assert sink3.upload_calls[0][2] == tp
    finally:
        sess3.close()


def test_d02_local_sidecar_close_error_marks_fallback_incomplete_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D02: Local sidecar close/flush errors are never suppressed and never mark fallback complete."""
    from stator_teleop.core import (
        TIANJI_SHARPA_PROFILE,
        RecordingConfig,
        SessionConfig,
        TriggerEvent,
    )
    from stator_teleop.session import TeleopSession

    class _FallbackSink:
        supports_live_sidecar = True
        sidecar_producer_id = "teleop_d02"

        def __init__(self, *, fail_live_eof: bool = True) -> None:
            self.fail_live_eof = fail_live_eof
            self.upload_calls: list[tuple[str, bytes]] = []
            self.stop_metadata_updates: list[dict[str, Any]] = []

        def connect(self) -> None:
            return None

        def check_capabilities(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def acquire_lease(self, **_kw: Any) -> int:
            return 1

        def release_lease(self, **_kw: Any) -> None:
            return None

        def observe(self, *_a: Any, **_kw: Any) -> Any:
            return {}

        def start_servo(self, *_a: Any, **_kw: Any) -> None:
            return None

        def send_servo(self, _cmd: Any) -> None:
            return None

        def stop(self, *_a: Any, **_kw: Any) -> None:
            return None

        def start_recording(self, **kw: Any) -> dict[str, Any]:
            return {"run_id": kw.get("run_id") or "ep_d02"}

        def mark_recording(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def stop_recording(self, **kw: Any) -> dict[str, Any]:
            self.stop_metadata_updates.append(dict(kw.get("metadata_update") or {}))
            return {"ok": True, "status": "complete"}

        def stream_sidecar(
            self,
            chunks: Iterable[SidecarChunk],
            *,
            live: bool = False,
            on_cancel_handle: Any = None,
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del live, on_cancel_handle, traceparent
            buf = bytearray()
            rid = "ep_d02"
            for ch in chunks:
                rid = ch.run_id
                buf.extend(ch.data)
                if ch.eof and self.fail_live_eof:
                    raise RuntimeError("EOF commit failed")
            if self.fail_live_eof:
                raise RuntimeError("stream aborted before EOF")
            return {
                "run_id": rid,
                "relative_path": "sidecars/teleop_d02/teleop_input.jsonl",
                "bytes_written": len(buf),
                "sha256_hex": hashlib.sha256(buf).hexdigest(),
            }

        def upload_sidecar(
            self,
            *,
            run_id: str,
            payload: bytes,
            stream_name: str = "teleop_input.jsonl",
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del stream_name, traceparent
            self.upload_calls.append((run_id, payload))
            return {
                "run_id": run_id,
                "relative_path": "sidecars/teleop_d02/teleop_input.jsonl",
                "bytes_written": len(payload),
                "sha256_hex": hashlib.sha256(payload).hexdigest(),
            }

        def close(self) -> None:
            return None

    sidecar_dir = tmp_path / "d02_sidecars"

    # Case 1: Live EOF fails AND local sidecar.close() fails -> fallback NOT uploaded & marked incomplete
    sink1 = _FallbackSink(fail_live_eof=True)
    sess1 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink1,
    )
    sess1.start()
    try:
        sess1.start_episode(run_id="ep_d02_eof")
        sc1 = sess1.sidecar
        assert sc1 is not None and sc1.path is not None and sc1.path.is_file()
        sc1.write_trigger(TriggerEvent(kind="mark", stamp_s=1.5))

        orig_close_1 = sc1.close

        def _failing_close_1() -> None:
            orig_close_1()
            raise OSError("ENOSPC: disk full during flush")

        monkeypatch.setattr(sc1, "close", _failing_close_1)
        sess1.stop_episode(outcome="success")

        assert sink1.upload_calls == []
        meta1 = sink1.stop_metadata_updates[-1]
        assert meta1["teleop_sidecar_complete"] is False
        assert meta1["teleop_sidecar_stats"]["fallback_uploaded"] is False
        assert "ENOSPC" in meta1["teleop_sidecar_stats"]["local_close_error"]
        assert "ENOSPC" in meta1["teleop_sidecar_stats"]["fallback_error"]
        assert "EOF commit failed" in meta1["teleop_sidecar_stats"]["live_finish_error"]
        assert sess1.stats.recording_runs[-1]["sidecar_complete"] is False
    finally:
        sess1.close()

    # Case 2: Live stream had drops AND local sidecar.close() fails -> fallback NOT uploaded & marked incomplete
    sink2 = _FallbackSink(fail_live_eof=False)
    sess2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink2,
    )
    sess2.start()
    try:
        sess2.start_episode(run_id="ep_d02_drops")
        sc2 = sess2.sidecar
        assert sc2 is not None and sc2.path is not None and sc2.path.is_file()
        assert sess2._live_sidecar is not None
        with sess2._live_sidecar._cond:
            sess2._live_sidecar._lines_attempted += 2
            sess2._live_sidecar._lines_dropped += 2
            sess2._live_sidecar._first_drop_seq = 1

        orig_close_2 = sc2.close

        def _failing_close_2() -> None:
            orig_close_2()
            raise OSError("EIO: fsync failed")

        monkeypatch.setattr(sc2, "close", _failing_close_2)
        sess2.stop_episode(outcome="success")

        assert sink2.upload_calls == []
        meta2 = sink2.stop_metadata_updates[-1]
        assert meta2["teleop_sidecar_complete"] is False
        assert meta2["teleop_sidecar_stats"]["fallback_uploaded"] is False
        assert "EIO" in meta2["teleop_sidecar_stats"]["local_close_error"]
        assert "EIO" in meta2["teleop_sidecar_stats"]["fallback_error"]
        assert sess2.stats.recording_runs[-1]["sidecar_complete"] is False
    finally:
        sess2.close()

    # Case 3: Attached push_sidecar raises close OSError rather than claiming complete fallback
    sink3 = _FallbackSink(fail_live_eof=True)
    sess3 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=sidecar_dir,
                sidecar_in_run_dir=True,
                stream_sidecar=True,
            )
        ),
        sink3,
    )
    sess3.start()
    try:
        sc3 = sess3.attach_sidecar("ep_d02_attached")
        orig_close_3 = sc3.close

        def _failing_close_3() -> None:
            orig_close_3()
            raise OSError("ENOSPC: attached close failed")

        monkeypatch.setattr(sc3, "close", _failing_close_3)
        with pytest.raises(OSError, match="ENOSPC: attached close failed"):
            sess3.push_sidecar()
        assert sink3.upload_calls == []
    finally:
        sess3.close()
