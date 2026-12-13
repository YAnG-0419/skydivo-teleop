"""Single connect/rollback owner regression tests (F15 / session/connection.py)."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import pytest

from stator_teleop.core import (
    TIANJI_SHARPA_PROFILE,
    ArmInputSample,
    ArmSide,
    EmbodimentProfile,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
)
from stator_teleop.session import ConnectionSupervisor, TeleopSession


def _wait_until(
    predicate: Any, *, timeout_s: float = 2.0, poll_s: float = 0.005
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return bool(predicate())


class _TrackingArmInput:
    name = "tracking_arm"

    def __init__(self) -> None:
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        del now_s
        return {}

    def close(self) -> None:
        self.closed = True


class _TrackingTrigger:
    name = "tracking_trigger"

    def __init__(self) -> None:
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def poll(self, now_s: float) -> list[Any]:
        del now_s
        return []

    def close(self) -> None:
        self.closed = True


class _LifecycleTrackingSink:
    """ControlSink double recording exact connect/lease/servo/disconnect ordering."""

    def __init__(
        self,
        *,
        profile: EmbodimentProfile = TIANJI_SHARPA_PROFILE,
        fail_on: str | None = None,
        start_servo_gate: threading.Event | None = None,
        start_servo_entered: threading.Event | None = None,
    ) -> None:
        self.profile = profile
        self.fail_on = fail_on
        self.start_servo_gate = start_servo_gate
        self.start_servo_entered = start_servo_entered
        self.events: list[str] = []
        self.connected = False
        self.body_lease_held = False
        self._epoch = 0

    def connect(self) -> None:
        self.events.append("connect")
        if self.fail_on == "connect":
            raise RuntimeError("connect failed")
        self.connected = True

    def describe_profile(self) -> EmbodimentProfile:
        self.events.append("describe_profile")
        if self.fail_on == "describe_profile":
            raise RuntimeError("describe failed")
        return self.profile

    def check_capabilities(
        self, arm_groups: Any, hand_groups: Any, *, arm_spaces: Any = None
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return {"ok": True}

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: Any = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del mode, stop_on_takeover
        self.events.append(f"acquire_lease:{resource}")
        if self.fail_on == "acquire_lease":
            raise RuntimeError("lease rejected")
        self._epoch += 1
        if resource == "body":
            self.body_lease_held = True
        return self._epoch

    def release_lease(self, *, resource: str = "body") -> None:
        self.events.append(f"release_lease:{resource}")
        if resource == "body":
            self.body_lease_held = False

    def list_tools(self) -> tuple[str, ...]:
        self.events.append("list_tools")
        return ("arm.left.recover",)

    def start_servo(self, groups: Any, *, ttl_s: float) -> None:
        del groups, ttl_s
        self.events.append("start_servo")
        if self.start_servo_entered is not None:
            self.start_servo_entered.set()
        if self.start_servo_gate is not None:
            self.start_servo_gate.wait(timeout=2.0)
        if self.fail_on == "start_servo":
            raise RuntimeError("start_servo rejected")

    def observe(self, arm_groups: Any, hand_groups: Any) -> RobotStateSnapshot:
        del arm_groups, hand_groups
        return RobotStateSnapshot()

    def send_servo(self, command: TeleopCommand) -> None:
        del command

    def stop(self, level: str = "controlled_stop", groups: Any = None) -> None:
        del level, groups

    def start_recording(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {"run_id": "r1"}

    def mark_recording(
        self,
        kind: str,
        payload: Any = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del kind, payload, expected_run_id
        return {"ok": True}

    def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {"ok": True}

    def call_tool(self, name: str, payload: Any = None) -> dict[str, Any]:
        del name, payload
        return {"ok": True}

    def disconnect(self) -> None:
        self.events.append("disconnect")
        self.connected = False

    def close(self) -> None:
        self.events.append("close")
        self.connected = False
        self.body_lease_held = False


class _CloseOnlySink(_LifecycleTrackingSink):
    """Sink double without disconnect(), exercising close() rollback fallback."""

    disconnect = None  # type: ignore[assignment]


def test_blocking_start_rolls_back_lease_sink_factory_input_and_bridge_on_start_servo_failure(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "rollback.sock"
    sink = _LifecycleTrackingSink(fail_on="start_servo")
    created_inputs: list[_TrackingArmInput] = []
    trigger = _TrackingTrigger()

    def _factory(profile: EmbodimentProfile) -> _TrackingArmInput:
        assert profile.name == TIANJI_SHARPA_PROFILE.name
        adapter = _TrackingArmInput()
        created_inputs.append(adapter)
        return adapter

    session = TeleopSession(
        None,
        SessionConfig(control_socket=sock_path),
        sink,
        arm_input_factory=_factory,
        triggers=(trigger,),
    )

    with pytest.raises(RuntimeError, match="start_servo rejected"):
        session.start()

    assert len(created_inputs) == 1
    assert created_inputs[0].started is True
    assert created_inputs[0].closed is True
    assert trigger.started is True
    assert trigger.closed is True
    assert sink.body_lease_held is False
    assert sink.connected is False
    assert "release_lease:body" in sink.events
    assert "disconnect" in sink.events
    assert sink.events.index("release_lease:body") < sink.events.index("disconnect")
    assert session.control_bridge is None
    assert not sock_path.exists()
    assert session.phase == "idle"
    assert session.profile.name == "auto"


def test_blocking_start_rolls_back_sink_and_factory_input_on_acquire_lease_failure() -> (
    None
):
    sink = _LifecycleTrackingSink(fail_on="acquire_lease")
    created_inputs: list[_TrackingArmInput] = []

    def _factory(_profile: EmbodimentProfile) -> _TrackingArmInput:
        adapter = _TrackingArmInput()
        created_inputs.append(adapter)
        return adapter

    session = TeleopSession(
        None,
        SessionConfig(),
        sink,
        arm_input_factory=_factory,
    )

    with pytest.raises(RuntimeError, match="lease rejected"):
        session.start()

    assert len(created_inputs) == 1
    assert created_inputs[0].closed is True
    assert sink.connected is False
    assert sink.body_lease_held is False
    assert "release_lease:body" not in sink.events
    assert "disconnect" in sink.events


def test_blocking_start_falls_back_to_sink_close_when_disconnect_absent() -> None:
    sink = _CloseOnlySink(fail_on="start_servo")
    arm_input = _TrackingArmInput()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(),
        sink,
        arm_input=arm_input,
    )

    with pytest.raises(RuntimeError, match="start_servo rejected"):
        session.start()

    assert arm_input.closed is True
    assert sink.body_lease_held is False
    assert sink.connected is False
    assert "release_lease:body" in sink.events
    assert "close" in sink.events


def test_async_connect_worker_rolls_back_lease_and_factory_input_then_recovers() -> (
    None
):
    sink = _LifecycleTrackingSink(fail_on="start_servo")
    created_inputs: list[_TrackingArmInput] = []

    def _factory(_profile: EmbodimentProfile) -> _TrackingArmInput:
        adapter = _TrackingArmInput()
        created_inputs.append(adapter)
        return adapter

    session = TeleopSession(
        None,
        SessionConfig(wait_for_server=True, reconnect_interval_s=0.05),
        sink,
        arm_input_factory=_factory,
    )
    session.start()
    try:
        assert _wait_until(
            lambda: (
                session.step(1.0),
                session.connection_state == "reconnecting",
            )[1]
        )
        assert len(created_inputs) == 1
        assert created_inputs[0].closed is True
        assert sink.body_lease_held is False
        assert sink.connected is False
        assert "release_lease:body" in sink.events
        assert "disconnect" in sink.events

        # Clear fault -> next retry succeeds cleanly with a fresh factory adapter
        sink.fail_on = None
        assert _wait_until(
            lambda: (
                session.step(2.0),
                session.connection_state == "connected",
            )[1]
        )
        assert len(created_inputs) == 2
        assert created_inputs[1].started is True
        assert created_inputs[1].closed is False
        assert sink.body_lease_held is True
        assert sink.connected is True
        assert session.profile.name == TIANJI_SHARPA_PROFILE.name
    finally:
        session.close()


def test_connection_supervisor_rolls_back_stale_generation_mid_connect() -> None:
    entered = threading.Event()
    gate = threading.Event()
    sink = _LifecycleTrackingSink(
        start_servo_entered=entered,
        start_servo_gate=gate,
    )
    created_inputs: list[_TrackingArmInput] = []

    def _factory(_profile: EmbodimentProfile) -> _TrackingArmInput:
        adapter = _TrackingArmInput()
        created_inputs.append(adapter)
        return adapter

    supervisor = ConnectionSupervisor(sink)
    launched = supervisor.launch_connect(
        trace_id="trace-stale",
        config=SessionConfig(),
        profile=TIANJI_SHARPA_PROFILE,
        profile_auto=True,
        has_arm_input=False,
        has_hand_input=False,
        arm_input_factory=_factory,
    )
    assert launched is True
    assert entered.wait(timeout=2.0)

    # Advance generation while connect worker is blocked inside start_servo()
    supervisor.invalidate_and_disconnect_async()
    gate.set()

    assert _wait_until(lambda: not supervisor.in_flight)
    assert supervisor.drain_result() is None
    assert len(created_inputs) == 1
    assert created_inputs[0].closed is True
    assert sink.body_lease_held is False
    assert sink.connected is False
    assert "release_lease:body" in sink.events
    assert "disconnect" in sink.events
    supervisor.close()


def test_late_disconnect_never_closes_replacement_client_r15() -> None:
    """R15: Instance-bound detach ensures slow teardown of client c0 never touches replacement c1."""
    from stator.core.control import LeaseInfo
    from stator.core.embodiment import (
        PROTOCOL_REVISION,
        EmbodimentSpec,
        JointSpec,
        MotionGroupSpec,
        RobotModel,
        SoftwareProvenance,
        StationIdentity,
    )
    from stator_teleop.sink import StatorControlSink

    spec = EmbodimentSpec(
        station=StationIdentity(
            robot_type="tianji_sharpa",
            robot_id="tianji-r15",
            site="lab",
            station_id="st-r15",
        ),
        provenance=SoftwareProvenance(
            spec_version="3.0",
            release_id="rel-3",
            use_sim_time=False,
        ),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=tuple(JointSpec(name=f"j{i}", unit="rad") for i in range(7)),
                    capabilities=("servo_pose",),
                    allowed_modes=("servo_pose",),
                    supported_spaces=("joint", "cartesian"),
                    base_frame="torso",
                    tip_frame="left_tcp",
                ),
            ),
            sensors=(),
        ),
        protocol_revision=PROTOCOL_REVISION,
    )

    c0_close_entered = threading.Event()
    c0_close_gate = threading.Event()
    created_clients: list[Any] = []

    class _FakeTools:
        def list(self) -> list[Any]:
            return []

    class _FakeServo:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.closed = False

        def close(self, *, cancel: bool = False) -> None:
            del cancel
            self.closed = True

    class _FakeClient:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.closed = False
            self.tools = _FakeTools()
            self.servos: list[_FakeServo] = []

        def describe(self) -> EmbodimentSpec:
            return spec

        def acquire_lease(self, **_kwargs: Any) -> LeaseInfo:
            return LeaseInfo(
                lease_id=f"lease-{self.idx}",
                session_id=f"sess-{self.idx}",
                client_id="op",
                lease_epoch=self.idx + 1,
                resource="body",
                duration_s=15.0,
                acquired_monotonic_s=1.0,
                expires_monotonic_s=16.0,
            )

        def release_lease(self, **_kwargs: Any) -> None:
            pass

        def servo_session(self, **_kwargs: Any) -> _FakeServo:
            s = _FakeServo(self.idx)
            self.servos.append(s)
            return s

        def close(self) -> None:
            if self.idx == 0:
                c0_close_entered.set()
                c0_close_gate.wait(timeout=2.0)
            self.closed = True

    def _factory(**_kwargs: Any) -> _FakeClient:
        client = _FakeClient(len(created_clients))
        created_clients.append(client)
        return client

    sink = StatorControlSink(
        target="localhost:50051",
        client_factory=_factory,
        time_sync_enabled=False,
    )
    supervisor = ConnectionSupervisor(sink)
    try:
        res0 = supervisor.connect_blocking(
            trace_id="t0",
            config=SessionConfig(),
            profile=TIANJI_SHARPA_PROFILE,
            profile_auto=False,
            has_arm_input=True,
            has_hand_input=False,
            arm_input_factory=None,
        )
        assert res0.ok is True
        assert len(created_clients) == 1
        c0 = created_clients[0]

        # Drop transport -> c0 teardown starts off-tick and blocks on c0_close_gate
        supervisor.invalidate_and_disconnect_async()
        assert c0_close_entered.wait(timeout=2.0)

        # Immediately reconnect -> creates replacement c1 while c0.close() is still blocked
        launched = supervisor.launch_connect(
            trace_id="t1",
            config=SessionConfig(),
            profile=TIANJI_SHARPA_PROFILE,
            profile_auto=False,
            has_arm_input=True,
            has_hand_input=False,
            arm_input_factory=None,
        )
        assert launched is True
        assert _wait_until(lambda: not supervisor.in_flight)
        res1 = supervisor.drain_result()
        assert res1 is not None and res1.ok is True
        assert len(created_clients) == 2
        c1 = created_clients[1]
        assert sink._transport.client is c1

        # Now let c0's slow close complete -> MUST close c0 only, NEVER c1!
        c0_close_gate.set()
        assert _wait_until(lambda: c0.closed)
        assert c0.closed is True
        assert c0.servos[0].closed is True
        assert c1.closed is False
        assert c1.servos[0].closed is False
        assert sink._transport.client is c1
    finally:
        c0_close_gate.set()
        supervisor.close()


def test_blocking_start_rolls_back_connection_and_lease_on_startup_recording_failure_r23(
    tmp_path: Path,
) -> None:
    """R23: Direct blocking start() rolls back lease, sink, bridge, and adapters when start_episode fails."""

    class _FailingRecordingSink(_LifecycleTrackingSink):
        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            raise RuntimeError("recording backend rejected start")

    sock_path = tmp_path / "r23-rec-fail.sock"
    sink = _FailingRecordingSink()
    arm_input = _TrackingArmInput()
    trigger = _TrackingTrigger()

    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            control_socket=sock_path,
            recording=RecordingConfig(enabled=True, run_id="ep_fail_start"),
        ),
        sink,
        arm_input=arm_input,
        triggers=(trigger,),
    )

    with pytest.raises(RuntimeError, match="recording backend rejected start"):
        session.start()

    assert sink.body_lease_held is False
    assert sink.connected is False
    assert "release_lease:body" in sink.events
    assert "disconnect" in sink.events
    assert sink.events.index("release_lease:body") < sink.events.index("disconnect")
    assert arm_input.closed is True
    assert trigger.closed is True
    assert session.control_bridge is None
    assert not sock_path.exists()
    assert session.phase == "idle"
    assert session.connection_state == "disconnected"
    assert session.recording_active is False


def test_blocking_start_rolls_back_connection_and_lease_on_startup_attach_failure_r23(
    tmp_path: Path,
) -> None:
    """R23: Direct blocking start() rolls back lease and sink when attach_sidecar fails."""
    sock_path = tmp_path / "r23-attach-fail.sock"
    sink = _LifecycleTrackingSink()
    arm_input = _TrackingArmInput()
    # Point sidecar_dir to a regular file so JsonlInputSidecar creation fails
    bad_sidecar_dir = tmp_path / "not_a_dir"
    bad_sidecar_dir.write_text("file", encoding="utf-8")

    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            control_socket=sock_path,
            recording=RecordingConfig(
                enabled=False,
                attach_run_id="ext_run_r23",
                sidecar_dir=bad_sidecar_dir,
            ),
        ),
        sink,
        arm_input=arm_input,
    )

    with pytest.raises(OSError):
        session.start()

    assert sink.body_lease_held is False
    assert sink.connected is False
    assert "release_lease:body" in sink.events
    assert "disconnect" in sink.events
    assert arm_input.closed is True
    assert session.control_bridge is None
    assert session.phase == "idle"
    assert session.connection_state == "disconnected"
    assert session.attached_run_id is None
