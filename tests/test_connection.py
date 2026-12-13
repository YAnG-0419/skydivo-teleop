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
