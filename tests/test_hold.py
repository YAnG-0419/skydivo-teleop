"""PackML hold confirmation state machine tests (F2 / session/hold.py)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any

from stator.core.errors import StatorTimeoutUnknownError, StatorTransportError
from stator_teleop.core import (
    TIANJI_SHARPA_PROFILE,
    ArmInputSample,
    ArmSide,
    HandInputSample,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.session import (
    SESSION_CONTROL_SCHEMA_VERSION,
    HoldController,
    SessionControlBridge,
    TeleopSession,
)


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _unix_request(
    socket_path: Path,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = _UnixHTTPConnection(socket_path, timeout=5.0)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def _wait_until(
    predicate: Any, *, timeout_s: float = 2.0, poll_s: float = 0.005
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return bool(predicate())


class _FaultyHoldSink:
    """Minimal ControlSink test double supporting stop/servo/connect fault injection."""

    def __init__(self) -> None:
        self.stop_calls: list[dict[str, Any]] = []
        self.servo_commands: list[TeleopCommand] = []
        self.recording_marks: list[dict[str, Any]] = []
        self.stop_error: Exception | None = None
        self.send_servo_error: Exception | None = None
        self.connect_error: Exception | None = None
        self._lease_error: Exception | None = None
        self.connected: bool = False
        self.disconnected_count: int = 0
        self._epoch: int = 0

    @property
    def lease_error(self) -> Exception | None:
        return self._lease_error

    def connect(self) -> None:
        if self.connect_error is not None:
            raise self.connect_error
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False
        self.disconnected_count += 1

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
        del resource, mode, stop_on_takeover
        self._epoch += 1
        return self._epoch

    def release_lease(self, *, resource: str = "body") -> None:
        del resource

    def observe(self, arm_groups: Any, hand_groups: Any) -> RobotStateSnapshot:
        del hand_groups
        return RobotStateSnapshot(
            arm_poses={
                g: Pose("torso", 0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0) for g in arm_groups
            }
        )

    def start_servo(self, groups: Any, *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: TeleopCommand) -> None:
        if self.send_servo_error is not None:
            raise self.send_servo_error
        self.servo_commands.append(command)

    def stop(self, level: str = "controlled_stop", groups: Any = None) -> None:
        self.stop_calls.append({"level": level, "groups": tuple(groups or ())})
        if self.stop_error is not None:
            raise self.stop_error

    def start_recording(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "run_id": kwargs.get("run_id") or "run_hold_001",
            "episode_uuid": "01945000-0000-7000-8000-000000000099",
        }

    def mark_recording(
        self,
        kind: str,
        payload: Any = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        self.recording_marks.append(
            {
                "kind": kind,
                "payload": dict(payload or {}),
                "expected_run_id": expected_run_id,
            }
        )
        return {"ok": True}

    def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {"ok": True}

    def list_tools(self) -> tuple[str, ...]:
        return ()

    def call_tool(self, name: str, payload: Any = None) -> dict[str, Any]:
        del name, payload
        return {"ok": True}

    def close(self) -> None:
        self.connected = False


class _GrippedArmInput:
    name = "test_arm"

    def __init__(self, *, gripped: bool = True) -> None:
        self.gripped = gripped
        self._step = 0

    def start(self) -> None:
        pass

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        self._step += 1
        return {
            "left": ArmInputSample(
                side="left",
                pose=Pose("torso", 0.3 + 0.002 * self._step, 0.2, 0.4),
                gripped=self.gripped,
                stamp_s=now_s,
            )
        }

    def close(self) -> None:
        pass


class _QueueTrigger:
    name = "test_trigger"

    def __init__(self) -> None:
        self._events: list[TriggerEvent] = []

    def start(self) -> None:
        pass

    def emit(self, event: TriggerEvent) -> None:
        self._events.append(event)

    def poll(self, now_s: float) -> list[TriggerEvent]:
        del now_s
        out = list(self._events)
        self._events.clear()
        return out

    def close(self) -> None:
        pass


def test_failed_stop_returns_503_never_confirms_motion_stopped_and_recovers(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "hold-fail.sock"
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    trigger = _QueueTrigger()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=100.0,
            require_grip=True,
            start_clutched=False,
            control_socket=sock_path,
            recording=RecordingConfig(enabled=True, run_id="run_fail_stop"),
        ),
        sink,
        arm_input=arm_input,
        triggers=(trigger,),
    )

    stop_loop = threading.Event()

    def _run_loop() -> None:
        while not stop_loop.is_set() and session.phase in ("running", "connecting"):
            session.step()
            time.sleep(0.005)

    session.start()
    loop_thread = threading.Thread(target=_run_loop, daemon=True)
    loop_thread.start()
    try:
        assert _wait_until(lambda: session.stats.commands_sent >= 3)
        assert session.motion_stopped is False

        # Inject non-transport stop failure (e.g., TIMEOUT_UNKNOWN / controller rejection)
        sink.stop_error = StatorTimeoutUnknownError("stop timed out on server")
        t0 = time.monotonic()
        code, resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold", "request_id": "req-fail-1", "timeout_s": 5.0},
        )
        elapsed_s = time.monotonic() - t0

        # Fails immediately with 503 (never waits for 5s timeout, never reports motion_stopped=True)
        assert elapsed_s < 1.5
        assert code == 503
        assert resp["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert resp["ok"] is False
        assert resp["held"] is False
        assert resp["motion_stopped"] is False
        assert "stop timed out" in resp["error"]

        # Status reflects unconfirmed hold and unconfirmed motion stop
        code, status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert status["held"] is False
        assert status["motion_stopped"] is False

        # Local clutches remain inhibited and no session_held marker was emitted
        commands_after_fail = session.stats.commands_sent
        ticks_after_fail = session.stats.ticks
        trigger.emit(
            TriggerEvent(kind="clutch_hold", stamp_s=time.monotonic(), source="kb")
        )
        assert _wait_until(lambda: session.stats.ticks >= ticks_after_fail + 5)
        assert session.stats.commands_sent == commands_after_fail
        assert session.clutch_engaged is False
        assert not any(m["kind"] == "session_held" for m in sink.recording_marks)
        # Does not hammer sink.stop() on every 60 Hz tick while awaiting retry
        assert len(sink.stop_calls) == 1

        # Clear stop fault and retry POST /v1/session/hold -> now confirms 200
        sink.stop_error = None
        code, ok_resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold_retry", "request_id": "req-ok-2"},
        )
        assert code == 200
        assert ok_resp["ok"] is True
        assert ok_resp["held"] is True
        assert ok_resp["motion_stopped"] is True
        assert session.held is True
        assert session.motion_stopped is True
        assert len(sink.stop_calls) == 2
        assert _wait_until(
            lambda: any(m["kind"] == "session_held" for m in sink.recording_marks)
        )
    finally:
        stop_loop.set()
        loop_thread.join(timeout=2.0)
        session.close()


def test_transport_drop_during_stop_returns_503_and_never_marks_motion_stopped(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "drop-in-stop.sock"
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=100.0,
            require_grip=True,
            start_clutched=False,
            reconnect_interval_s=60.0,
            control_socket=sock_path,
        ),
        sink,
        arm_input=arm_input,
    )

    stop_loop = threading.Event()

    def _run_loop() -> None:
        while not stop_loop.is_set() and session.phase in ("running", "connecting"):
            session.step()
            time.sleep(0.005)

    session.start()
    loop_thread = threading.Thread(target=_run_loop, daemon=True)
    loop_thread.start()
    try:
        assert _wait_until(lambda: session.stats.commands_sent >= 3)

        sink.stop_error = StatorTransportError("gRPC channel closed during Stop")
        code, resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold", "timeout_s": 5.0},
        )
        assert code == 503
        assert resp["ok"] is False
        assert resp["held"] is False
        assert resp["motion_stopped"] is False

        assert _wait_until(lambda: session.connection_state == "reconnecting")
        ticks_reconnecting = session.stats.ticks
        assert _wait_until(lambda: session.stats.ticks >= ticks_reconnecting + 5)

        # Disconnected stepping MUST NEVER flip motion_stopped back to True
        assert session.motion_stopped is False
        assert session.held is False
        code, status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert status["held"] is False
        assert status["motion_stopped"] is False
    finally:
        stop_loop.set()
        loop_thread.join(timeout=2.0)
        session.close()


def test_disconnected_hold_after_mid_motion_drop_returns_503_until_reconnected(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "disconnected-hold.sock"
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=100.0,
            require_grip=True,
            start_clutched=False,
            reconnect_interval_s=0.05,
            control_socket=sock_path,
        ),
        sink,
        arm_input=arm_input,
    )
    session.start()
    try:
        # Drive active motion
        session.step(1.00)
        session.step(1.02)
        assert session.stats.commands_sent >= 1
        assert session.motion_stopped is False

        # Trigger transport drop mid-motion (and block reconnect initially)
        sink.connect_error = StatorTransportError("server down")
        sink.send_servo_error = StatorTransportError("broken pipe")
        session.step(1.04)
        assert session.connection_state == "reconnecting"
        assert session.motion_stopped is False

        # Multiple ticks while disconnected/reconnecting must keep motion_stopped=False
        session.step(1.06)
        session.step(1.08)
        assert session.motion_stopped is False

        code, status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert status["held"] is False
        assert status["motion_stopped"] is False

        # Hold while disconnected MUST return 503 with motion_stopped=False
        code, hold_resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold", "timeout_s": 1.0},
        )
        assert code == 503
        assert hold_resp["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert hold_resp["ok"] is False
        assert hold_resp["held"] is False
        assert hold_resp["motion_stopped"] is False
        assert "disconnected" in hold_resp["error"].lower()

        # Restore server and reconnect; session stays clutched/inhibited and retry hold confirms 200
        sink.connect_error = None
        sink.send_servo_error = None
        now = 1.20
        assert _wait_until(
            lambda: (
                session.step(now + time.monotonic() * 0.001),
                session.connection_state == "connected",
            )[1]
        )
        # Even after reconnect, remote stop has not yet been confirmed
        assert session.motion_stopped is False
        commands_before_retry = session.stats.commands_sent

        result_holder: list[tuple[int, dict[str, Any]]] = []

        def _call_hold() -> None:
            result_holder.append(
                _unix_request(
                    sock_path,
                    "POST",
                    "/v1/session/hold",
                    {"reason": "packml_hold_after_reconnect", "timeout_s": 2.0},
                )
            )

        t = threading.Thread(target=_call_hold, daemon=True)
        t.start()
        assert _wait_until(lambda: session._hold.needs_apply)
        session.step(2.00)
        t.join(timeout=2.0)

        assert len(result_holder) == 1
        code, confirmed = result_holder[0]
        assert code == 200
        assert confirmed["ok"] is True
        assert confirmed["held"] is True
        assert confirmed["motion_stopped"] is True
        assert session.stats.commands_sent == commands_before_retry
        assert session.held is True
        assert session.motion_stopped is True
    finally:
        session.close()


def test_transport_drop_while_hold_pending_wakes_waiter_with_503(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "drop-pending.sock"
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=100.0,
            require_grip=True,
            start_clutched=False,
            reconnect_interval_s=60.0,
            control_socket=sock_path,
        ),
        sink,
        arm_input=arm_input,
    )
    session.start()
    try:
        session.step(1.00)
        session.step(1.02)
        assert session.stats.commands_sent >= 1

        holder: list[tuple[int, dict[str, Any]]] = []

        def _call_hold() -> None:
            holder.append(
                _unix_request(
                    sock_path,
                    "POST",
                    "/v1/session/hold",
                    {"reason": "packml_hold", "timeout_s": 5.0},
                )
            )

        t0 = time.monotonic()
        t = threading.Thread(target=_call_hold, daemon=True)
        t.start()
        assert _wait_until(lambda: session._hold.needs_apply)

        # Simulate lease/transport loss detected at the start of step() before _apply_hold_in_step
        sink._lease_error = StatorTransportError("lease lost")
        session.step(1.04)
        t.join(timeout=2.0)
        elapsed_s = time.monotonic() - t0

        assert elapsed_s < 1.5
        assert len(holder) == 1
        code, resp = holder[0]
        assert code == 503
        assert resp["ok"] is False
        assert resp["held"] is False
        assert resp["motion_stopped"] is False
        assert "disconnected" in resp["error"].lower()
    finally:
        session.close()


def test_connecting_before_first_connect_rejects_hold_with_503() -> None:
    sink = _FaultyHoldSink()
    sink.connect_error = StatorTransportError("offline")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(wait_for_server=True, reconnect_interval_s=60.0),
        sink,
    )
    session.start()
    try:
        with SessionControlBridge(session, tcp_address=("127.0.0.1", 0)) as bridge:
            addr = bridge.tcp_address
            assert addr is not None
            conn = http.client.HTTPConnection(addr[0], addr[1], timeout=5.0)
            try:
                conn.request("POST", "/v1/session/hold", body=b"{}")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            assert resp.status == 503
            assert body["ok"] is False
            assert body["held"] is False
            assert body["motion_stopped"] is False
    finally:
        session.close()


def test_session_close_while_hold_pending_on_active_motion_fails_hold_not_confirms() -> (
    None
):
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True, start_clutched=False),
        sink,
        arm_input=arm_input,
    )
    session.start()
    session.step(1.00)
    session.step(1.02)
    assert session.motion_stopped is False

    res_holder: list[dict[str, Any]] = []

    def _request() -> None:
        res_holder.append(session.request_hold(reason="shutdown_race", timeout_s=5.0))

    t = threading.Thread(target=_request, daemon=True)
    t.start()
    assert _wait_until(lambda: session._hold.needs_apply)
    session.close()
    t.join(timeout=2.0)

    assert len(res_holder) == 1
    assert res_holder[0]["ok"] is False
    assert res_holder[0]["held"] is False
    assert res_holder[0]["motion_stopped"] is False
    assert res_holder[0]["status_code"] == 503
    assert session.motion_stopped is False


def test_hold_controller_state_transitions_unit() -> None:
    ctrl = HoldController()
    assert ctrl.state == "running"
    assert ctrl.motion_state == "confirmed_stopped"
    assert ctrl.held is False
    assert ctrl.motion_stopped is True
    assert ctrl.is_inhibited is False
    assert ctrl.needs_apply is False

    ctrl.mark_motion_active()
    assert ctrl.motion_state == "active"
    assert ctrl.motion_stopped is False

    ctrl.on_transport_drop(error="channel closed", was_active=True)
    assert ctrl.motion_state == "unknown"
    assert ctrl.motion_stopped is False

    # Stale generation confirmation or failure must leave full snapshot untouched (R22)
    status_before = ctrl.control_status((False, None, None))
    assert ctrl.confirm_hold(999) is False
    assert ctrl.motion_state == "unknown"
    assert ctrl.motion_stopped is False
    assert ctrl.state == "running"
    assert ctrl.control_status((False, None, None)) == status_before

    assert ctrl.fail_hold(999, error="stale") is False
    assert ctrl.motion_state == "unknown"
    assert ctrl.motion_stopped is False
    assert ctrl.state == "running"
    assert ctrl.control_status((False, None, None)) == status_before


def test_arm_only_stop_never_clears_coupled_hand_motion_certainty_r04(
    tmp_path: Path,
) -> None:
    """R04: Releasing grip or pausing arm stops only arm_group; hand_group stays unstopped until confirmed."""

    class _ConstantHandInput:
        name = "test_hand"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
            return {
                "left": HandInputSample(
                    side="left",
                    joint_names=TIANJI_SHARPA_PROFILE.hands["left"].canonical_joints,
                    positions=(0.2,) * 22,
                    stamp_s=now_s,
                )
            }

        def close(self) -> None:
            pass

    sock_path = tmp_path / "r04-coupled-hand.sock"
    sink = _FaultyHoldSink()
    arm_input = _GrippedArmInput(gripped=True)
    hand_input = _ConstantHandInput()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=100.0,
            require_grip=True,
            start_clutched=False,
            control_socket=sock_path,
        ),
        sink,
        arm_input=arm_input,
        hand_input=hand_input,
    )
    session.start()
    try:
        # Engage arm and send coupled arm + hand command together
        session.step(1.00)
        cmd = session.step(1.02)
        assert cmd is not None
        assert "left_arm" in cmd.arm_poses
        assert "left_hand" in cmd.hand_joints
        assert session.motion_stopped is False
        assert {"left_arm", "left_hand"}.issubset(session._hold.unstopped_groups)

        # Release grip -> tick stops ONLY left_arm; left_hand remains unstopped!
        arm_input.gripped = False
        session.step(1.04)
        assert len(sink.stop_calls) == 1
        assert sink.stop_calls[0]["groups"] == ("left_arm",)
        assert session.motion_stopped is False
        assert session._hold.unstopped_groups == frozenset({"left_hand"})

        # Subsequent HOLD MUST NOT skip sink.stop()
        holder: list[tuple[int, dict[str, Any]]] = []

        def _call_hold() -> None:
            holder.append(
                _unix_request(
                    sock_path,
                    "POST",
                    "/v1/session/hold",
                    {"reason": "packml_hold_after_grip_release", "timeout_s": 2.0},
                )
            )

        t = threading.Thread(target=_call_hold, daemon=True)
        t.start()
        assert _wait_until(lambda: session._hold.needs_apply)
        session.step(1.06)
        t.join(timeout=2.0)

        assert len(holder) == 1
        code, resp = holder[0]
        assert code == 200
        assert resp["ok"] is True
        assert resp["held"] is True
        assert resp["motion_stopped"] is True
        assert len(sink.stop_calls) == 2
        assert "left_hand" in sink.stop_calls[1]["groups"]
        assert session._hold.unstopped_groups == frozenset()
    finally:
        session.close()


def test_paused_arm_stop_never_clears_coupled_hand_motion_certainty_r04() -> None:
    """R04: Input-timeout paused arm stops only arm_group, leaving hand_group unstopped."""

    class _DroppingArmInput:
        name = "dropping_arm"

        def __init__(self) -> None:
            self.emit = True
            self._step = 0

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
            if not self.emit:
                return {}
            self._step += 1
            return {
                "left": ArmInputSample(
                    side="left",
                    pose=Pose("torso", 0.3 + 0.002 * self._step, 0.2, 0.4),
                    gripped=True,
                    stamp_s=now_s,
                )
            }

        def close(self) -> None:
            pass

    class _ConstantHandInput:
        name = "test_hand"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
            return {
                "left": HandInputSample(
                    side="left",
                    joint_names=TIANJI_SHARPA_PROFILE.hands["left"].canonical_joints,
                    positions=(0.15,) * 22,
                    stamp_s=now_s,
                )
            }

        def close(self) -> None:
            pass

    sink = _FaultyHoldSink()
    arm_input = _DroppingArmInput()
    hand_input = _ConstantHandInput()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True, start_clutched=False),
        sink,
        arm_input=arm_input,
        hand_input=hand_input,
    )
    session.start()
    try:
        session.step(1.00)
        cmd = session.step(1.02)
        assert cmd is not None
        assert "left_arm" in cmd.arm_poses and "left_hand" in cmd.hand_joints

        # Stop providing arm samples past stale timeout -> arm pauses and stops left_arm only
        arm_input.emit = False
        session.step(2.00)
        assert len(sink.stop_calls) == 1
        assert sink.stop_calls[0]["groups"] == ("left_arm",)
        assert session.motion_stopped is False
        assert session._hold.unstopped_groups == frozenset({"left_hand"})
    finally:
        session.close()


def test_real_grpc_unconfirmed_stop_rejects_hold_with_503_r03(
    tmp_path: Path,
) -> None:
    """R03: Over real Python gRPC, StopOutcome(unknown/false) with succeeded/accepted NEVER confirms HOLD."""
    from stator.core.embodiment import (
        PROTOCOL_REVISION,
        EmbodimentSpec,
        JointSpec,
        MotionGroupSpec,
        RobotModel,
        SoftwareProvenance,
        StationIdentity,
    )
    from stator.core.geometry import Pose3D
    from stator.server import StatorServer
    from stator.server.runtime.backend import (
        BackendGroupState,
        BackendObservation,
        ExecutionOutcome,
        StopOutcome,
    )
    from stator_teleop.sink import StatorControlSink

    spec = EmbodimentSpec(
        station=StationIdentity(
            robot_type="tianji_sharpa",
            robot_id="tianji-r03",
            site="lab",
            station_id="st-r03",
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
                    capabilities=("servo_pose", "move_ptp"),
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

    class _ConfigurableStopBackend:
        def __init__(self) -> None:
            self.next_outcome = StopOutcome(
                stop_confirmed="unknown", status="succeeded"
            )
            self.stop_count = 0

        def describe(self) -> EmbodimentSpec:
            return spec

        def observe(self) -> BackendObservation:
            return BackendObservation(
                groups={
                    "left_arm": BackendGroupState(
                        positions={f"j{i}": 0.0 for i in range(7)},
                        control_mode="servo_pose",
                        tcp_pose=Pose3D(
                            frame_id="torso",
                            x=0.3,
                            y=0.0,
                            z=0.2,
                            qx=0.0,
                            qy=0.0,
                            qz=0.0,
                            qw=1.0,
                        ),
                    )
                }
            )

        def get_image(self, sensor: str) -> Any:
            del sensor
            return None

        def execute_move(self, *args: Any, **kwargs: Any) -> ExecutionOutcome:
            del args, kwargs
            return ExecutionOutcome("succeeded")

        def execute_servo(self, *args: Any, **kwargs: Any) -> ExecutionOutcome:
            del args, kwargs
            return ExecutionOutcome("succeeded")

        def execute_trajectory(self, *args: Any, **kwargs: Any) -> ExecutionOutcome:
            del args, kwargs
            return ExecutionOutcome("succeeded")

        def set_control_mode(self, *args: Any, **kwargs: Any) -> ExecutionOutcome:
            del args, kwargs
            return ExecutionOutcome("succeeded")

        def stop(
            self, level: str, groups: tuple[str, ...] | None = None
        ) -> StopOutcome:
            del level, groups
            self.stop_count += 1
            return self.next_outcome

    backend = _ConfigurableStopBackend()
    server = StatorServer(backend)
    sock_path = tmp_path / "r03-grpc.sock"
    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(
            target=host,
            client_id="r03-op",
            time_sync_enabled=False,
        )
        arm_input = _GrippedArmInput(gripped=True)
        session = TeleopSession(
            None,
            SessionConfig(
                rate_hz=100.0,
                require_grip=True,
                start_clutched=False,
                control_socket=sock_path,
            ),
            sink,
            arm_input=arm_input,
        )
        stop_loop = threading.Event()

        def _run_loop() -> None:
            while not stop_loop.is_set() and session.phase in ("running", "connecting"):
                session.step()
                time.sleep(0.005)

        session.start()
        loop_thread = threading.Thread(target=_run_loop, daemon=True)
        loop_thread.start()
        try:
            assert _wait_until(lambda: session.stats.commands_sent >= 2)
            assert session.motion_stopped is False

            for bad_outcome in (
                StopOutcome(stop_confirmed="unknown", status="succeeded"),
                StopOutcome(stop_confirmed="unknown", status="accepted"),
                StopOutcome(stop_confirmed="false", status="succeeded"),
                StopOutcome(stop_confirmed="false", status="accepted"),
                StopOutcome(
                    stop_confirmed="true",
                    status="succeeded",
                    per_group_confirmed={"left_arm": "unknown"},
                ),
            ):
                backend.next_outcome = bad_outcome
                code, resp = _unix_request(
                    sock_path,
                    "POST",
                    "/v1/session/hold",
                    {"reason": "r03_check", "timeout_s": 3.0},
                )
                assert code == 503, (
                    f"Expected 503 for {bad_outcome}, got {code}: {resp}"
                )
                assert resp["ok"] is False
                assert resp["held"] is False
                assert resp["motion_stopped"] is False
                assert session.motion_stopped is False

            # Now confirm stop -> HTTP 200 with held=True and motion_stopped=True
            backend.next_outcome = StopOutcome(
                stop_confirmed="true",
                status="succeeded",
                per_group_confirmed={"left_arm": "true"},
            )
            code, ok_resp = _unix_request(
                sock_path,
                "POST",
                "/v1/session/hold",
                {"reason": "r03_confirmed", "timeout_s": 3.0},
            )
            assert code == 200
            assert ok_resp["ok"] is True
            assert ok_resp["held"] is True
            assert ok_resp["motion_stopped"] is True
            assert session.held is True
            assert session.motion_stopped is True
        finally:
            stop_loop.set()
            loop_thread.join(timeout=2.0)
            session.close()
