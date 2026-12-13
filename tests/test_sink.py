from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import pytest

from stator.core.control import (
    JointVector,
    LeaseInfo,
    ServoCommand,
    ToolCallResult,
    ToolSpec,
)
from stator.core.embodiment import (
    CommandCapability,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
)
from stator.core.geometry import Pose3D, Stamp
from stator.core.state import JointGroupSample, StateSnapshot
from stator_teleop.core import (
    SHARPA_UNPREFIXED_JOINTS,
    ArmInputSample,
    HandInputSample,
    Pose,
    TeleopCommand,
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
        robot_type="tianji_sharpa",
        robot_id="tianji-01",
        spec_version="1.0",
        use_sim_time=False,
        groups=tuple(groups),
        sensors=(),
    )


def _recorder_tools() -> tuple[ToolSpec, ...]:
    return tuple(
        ToolSpec(
            name=name,
            description=f"{name} tool",
            input_schema={},
            output_schema={},
        )
        for name in ("recorder.start", "recorder.mark", "recorder.stop")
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
        return ToolCallResult(ok=True, result={"tool": name, **merged})


class FakeServoSession:
    def __init__(
        self,
        groups: list[str],
        *,
        ttl_s: float,
        stop_on_exit: bool,
        events: list[str],
        close_error: Exception | None = None,
    ) -> None:
        self.groups = list(groups)
        self.ttl_s = ttl_s
        self.stop_on_exit = stop_on_exit
        self._events = events
        self._close_error = close_error
        self.sent: list[ServoCommand] = []
        self.closed = False

    def __enter__(self) -> FakeServoSession:
        return self

    def send(self, command: ServoCommand) -> None:
        assert not self.closed
        self.sent.append(command)

    def close(self) -> None:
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
        self._snapshot = snapshot
        self._servo_close_error = servo_close_error
        self._release_lease_error = release_lease_error
        self._close_error = close_error

        self.init_kwargs: dict[str, Any] = {}
        self.described = False
        self.lease: LeaseInfo | None = None
        self._epoch = 0
        self.acquire_calls: list[dict[str, Any]] = []
        self.observe_calls: list[dict[str, Any]] = []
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

    def describe(self) -> EmbodimentSpec:
        self.described = True
        self.events.append("client.describe")
        return self._spec

    def acquire_lease(
        self,
        *,
        mode: str = "exclusive",
        stop_on_takeover: bool = False,
        auto_renew: bool = True,
    ) -> LeaseInfo:
        self._epoch += 1
        self.acquire_calls.append(
            {
                "mode": mode,
                "stop_on_takeover": stop_on_takeover,
                "auto_renew": auto_renew,
            }
        )
        self.lease = LeaseInfo(
            lease_id=f"lease-{self._epoch}",
            client_id=self.init_kwargs.get("client_id", "stator_teleop"),
            lease_epoch=self._epoch,
            session_id="sess-1",
            acquired_monotonic_s=10.0,
            expires_monotonic_s=25.0,
            duration_s=15.0,
        )
        self.events.append(f"client.acquire_lease(epoch={self._epoch})")
        return self.lease

    def release_lease(self) -> None:
        self.events.append("client.release_lease")
        self.lease = None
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
    ) -> FakeServoSession:
        sess = FakeServoSession(
            list(groups),
            ttl_s=ttl_s,
            stop_on_exit=stop_on_exit,
            events=self.events,
            close_error=self._servo_close_error,
        )
        self.servo_sessions.append(sess)
        self.events.append("client.servo_session")
        return sess

    def stop(
        self,
        level: str = "controlled_stop",
        *,
        groups: Sequence[str] | None = None,
    ) -> None:
        self.stop_calls.append({"level": level, "groups": groups})
        self.events.append(f"client.stop({level})")

    def close(self) -> None:
        self.closed = True
        self.events.append("client.close")
        if self._close_error is not None:
            raise self._close_error


def test_check_capabilities_ready_station() -> None:
    fake = FakeRobotClient(spec=_make_spec(), tools=_recorder_tools())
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
    assert caps["robot_type"] == "tianji_sharpa"
    assert caps["robot_id"] == "tianji-01"
    assert caps["recorder_available"] is True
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
        tools=_recorder_tools(),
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


def test_check_capabilities_missing_recorder_tools() -> None:
    partial_tools = _recorder_tools()[:2]
    fake = FakeRobotClient(spec=_make_spec(), tools=partial_tools)
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    caps = sink.check_capabilities(
        arm_groups=("left_arm", "right_arm"),
        hand_groups=("left_hand", "right_hand"),
    )
    assert caps["ok"] is True
    assert caps["recorder_available"] is False
    assert caps["issues"] == []

    failing_tools_fake = FakeRobotClient(
        spec=_make_spec(),
        tool_list_error=RuntimeError("ToolService unimplemented"),
    )
    sink2 = StatorControlSink(
        target="localhost:50051", client_factory=failing_tools_fake
    )
    sink2.connect()
    caps2 = sink2.check_capabilities(
        arm_groups=("left_arm",),
        hand_groups=("left_hand",),
    )
    assert caps2["ok"] is True
    assert caps2["recorder_available"] is False


def test_send_servo_heterogeneous_single_rpc() -> None:
    fake = FakeRobotClient(spec=_make_spec(), tools=_recorder_tools())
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


def test_acquire_release_lease_and_stop() -> None:
    fake = FakeRobotClient(spec=_make_spec())
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    epoch1 = sink.acquire_lease(mode="exclusive", stop_on_takeover=True)
    assert epoch1 == 1
    assert fake.acquire_calls[-1] == {
        "mode": "exclusive",
        "stop_on_takeover": True,
        "auto_renew": True,
    }

    epoch2 = sink.acquire_lease(mode="takeover", stop_on_takeover=False)
    assert epoch2 == 2
    assert fake.acquire_calls[-1] == {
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
        "client.release_lease",
    ]
    assert fake.servo_sessions[0].closed is True
    assert fake.lease is None


def test_observe_handles_valid_and_missing_tcp_pose() -> None:
    stamp = Stamp(source_ns=1_000_000, clock_domain="monotonic")
    left_hand_names = tuple(f"left_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    right_hand_names = tuple(f"right_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    left_q = {name: 0.05 * i for i, name in enumerate(left_hand_names)}
    right_q = {name: 0.03 * i for i, name in enumerate(right_hand_names)}

    snapshot = StateSnapshot(
        session_id="sess-1",
        server_monotonic_s=123.456,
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
    assert obs.stamp_s == pytest.approx(123.456)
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
        "client.release_lease",
        "client.close",
    ]

    sink.close()
    assert fake.events == [
        "servo.close(stop_on_exit=True)",
        "client.release_lease",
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
        "client.release_lease",
        "client.close",
    ]
    assert failing_fake.closed is True


def test_recording_tools_lifecycle_and_errors() -> None:
    fake = FakeRobotClient(
        spec=_make_spec(),
        tools=_recorder_tools(),
        tool_responses={
            "recorder.start": ToolCallResult(
                ok=True, result={"episode_id": "ep-001", "status": "recording"}
            ),
            "recorder.mark": ToolCallResult(ok=True, result={"marked": True}),
            "recorder.stop": ToolCallResult(
                ok=True, result={"episode_id": "ep-001", "outcome": "discard"}
            ),
        },
    )
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    start_res = sink.start_recording(
        run_id="run-42",
        collection_mode="teleop",
        task="fold the blue towel",
        task_id="fold_cloth_v1",
        operator_id="op_alice",
        tags={"task": "fold_cloth"},
        metadata={"operator": "alice", "station": "tianji-01"},
    )
    assert start_res == {"episode_id": "ep-001", "status": "recording"}
    assert fake.tools.calls[-1] == (
        "recorder.start",
        {
            "run_id": "run-42",
            "collection_mode": "teleop",
            "task": "fold the blue towel",
            "task_id": "fold_cloth_v1",
            "operator_id": "op_alice",
            "tags": {"task": "fold_cloth"},
            "metadata": {"operator": "alice", "station": "tianji-01"},
        },
    )

    sink.start_recording()
    assert fake.tools.calls[-1] == ("recorder.start", {"collection_mode": "teleop"})

    mark_res = sink.mark_recording("clutch_engage", {"side": "left"})
    assert mark_res == {"marked": True}
    assert fake.tools.calls[-1] == (
        "recorder.mark",
        {"kind": "clutch_engage", "payload": {"side": "left"}},
    )

    sink.mark_recording("operator_pause")
    assert fake.tools.calls[-1] == (
        "recorder.mark",
        {"kind": "operator_pause", "payload": {}},
    )

    stop_res = sink.stop_recording(
        outcome="discard",
        outcome_reason="object slipped",
        tags_update={"quality": "discard"},
        metadata_update={"retry": True},
    )
    assert stop_res == {"episode_id": "ep-001", "outcome": "discard"}
    assert fake.tools.calls[-1] == (
        "recorder.stop",
        {
            "diagnose": False,
            "outcome": "discard",
            "outcome_reason": "object slipped",
            "tags_update": {"quality": "discard"},
            "metadata_update": {"retry": True},
        },
    )

    sink.stop_recording()
    assert fake.tools.calls[-1] == ("recorder.stop", {"diagnose": False})

    err_fake = FakeRobotClient(
        spec=_make_spec(),
        tools=_recorder_tools(),
        tool_responses={
            "recorder.start": ToolCallResult(
                ok=False,
                result=None,
                error_code="failed_precondition",
                error_message="already recording",
            ),
            "recorder.mark": ToolCallResult(
                ok=False,
                result=None,
                error_code="failed_precondition",
                error_message="no active episode",
            ),
            "recorder.stop": ToolCallResult(
                ok=False,
                result=None,
                error_code="failed_precondition",
                error_message="no active episode",
            ),
        },
    )
    err_sink = StatorControlSink(target="localhost:50051", client_factory=err_fake)
    err_sink.connect()

    with pytest.raises(RuntimeError, match="recorder.start.*already recording"):
        err_sink.start_recording()
    with pytest.raises(RuntimeError, match="recorder.mark.*no active episode"):
        err_sink.mark_recording("test")
    with pytest.raises(RuntimeError, match="recorder.stop.*no active episode"):
        err_sink.stop_recording(outcome="discard")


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
