from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import http.client
import importlib
import json
import os
from pathlib import Path
import socket
import stat
import threading
import time
from typing import Any

import pytest

from stator_teleop.cli.main import build_parser
from stator_teleop.cli.main import main as cli_main
from stator_teleop.core import (
    TIANJI_SHARPA_PROFILE,
    ArmInputSample,
    ArmSide,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.session import (
    SESSION_CONTROL_SCHEMA_VERSION,
    SessionControlBridge,
    TeleopSession,
)


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal stdlib HTTP/1.1 client over an AF_UNIX socket."""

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
    body: Any = None,
    *,
    raw_body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    conn = _UnixHTTPConnection(socket_path, timeout=timeout)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = raw_body
        if payload is None and body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def _tcp_request(
    address: tuple[str, int],
    method: str,
    path: str,
    body: Any = None,
    *,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(address[0], address[1], timeout=timeout)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def _assert_rfc3339(value: Any) -> None:
    assert isinstance(value, str) and value.endswith("Z")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None


def _assert_last_event_shape(event: Any) -> dict[str, Any]:
    assert isinstance(event, dict)
    assert set(event.keys()) == {"seq", "code", "message", "params", "at"}
    assert isinstance(event["seq"], int) and not isinstance(event["seq"], bool)
    assert event["seq"] >= 1
    assert isinstance(event["code"], str) and event["code"]
    assert isinstance(event["message"], str)
    assert isinstance(event["params"], dict)
    _assert_rfc3339(event["at"])
    return event


def _wait_until(
    predicate: Any, *, timeout_s: float = 2.0, step_s: float = 0.005
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


class _ControllableArmInput:
    def __init__(self, *, gripped: bool = True) -> None:
        self._lock = threading.Lock()
        self._gripped = gripped
        self._offset = 0.0

    @property
    def name(self) -> str:
        return "test_arm"

    def set_gripped(self, gripped: bool) -> None:
        with self._lock:
            self._gripped = gripped

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        with self._lock:
            gripped = self._gripped
            self._offset += 0.001
            dx = self._offset
        return {
            "left": ArmInputSample(
                side="left",
                pose=Pose("torso", 0.3 + dx, 0.2, 0.4),
                gripped=gripped,
                stamp_s=now_s,
            ),
            "right": ArmInputSample(
                side="right",
                pose=Pose("torso", 0.3 + dx, -0.2, 0.4),
                gripped=gripped,
                stamp_s=now_s,
            ),
        }

    def close(self) -> None:
        return None


class _QueueTriggerSource:
    def __init__(self, *, name: str = "keyboard") -> None:
        self._name = name
        self._lock = threading.Lock()
        self._events: list[TriggerEvent] = []

    @property
    def name(self) -> str:
        return self._name

    def emit(self, event: TriggerEvent) -> None:
        with self._lock:
            self._events.append(event)

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> list[TriggerEvent]:
        del now_s
        with self._lock:
            out = list(self._events)
            self._events.clear()
            return out

    def close(self) -> None:
        return None


class _BridgeTestSink:
    def __init__(
        self,
        *,
        run_dir: Path | None = None,
        episode_uuid: str | None = "01945000-0000-7000-8000-000000000001",
        status_response: dict[str, Any] | None = None,
        capabilities_report: dict[str, Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.run_dir = run_dir
        self.episode_uuid = episode_uuid
        self.status_response = (
            dict(status_response)
            if status_response is not None
            else {"ok": True, "recording": False, "active_run_id": None}
        )
        self.capabilities_report = (
            dict(capabilities_report)
            if capabilities_report is not None
            else {"ok": True, "recorder_available": True, "issues": []}
        )
        self.status_calls = 0
        self.sent_commands: list[TeleopCommand] = []
        self.stop_calls: list[dict[str, Any]] = []
        self.recording_marks: list[dict[str, Any]] = []
        self.closed = False

    def __enter__(self) -> _BridgeTestSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return dict(self.capabilities_report)

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: str = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource, mode, stop_on_takeover
        return 1

    def release_lease(self, *, resource: str = "body") -> None:
        del resource
        return None

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        del hand_groups
        return RobotStateSnapshot(
            arm_poses={g: Pose("torso", 0.3, 0.0, 0.4) for g in arm_groups},
            stamp_s=0.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: TeleopCommand) -> None:
        with self._lock:
            self.sent_commands.append(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        with self._lock:
            self.stop_calls.append({"level": level, "groups": list(groups or ())})

    def list_tools(self) -> tuple[str, ...]:
        return ()

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        del name, payload
        return {"ok": True}

    @property
    def lease_error(self) -> Exception | None:
        return None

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
        episode_kind: Any = None,
        contains_recovery: Any = None,
        failure_mode: Any = None,
        retention_policy: Any = None,
        assignment_id: Any = None,
        scene_id: Any = None,
        traceparent: str | None = None,
        require_action_source: bool = False,
    ) -> dict[str, Any]:
        del (
            collection_mode,
            task,
            task_id,
            operator_id,
            tags,
            episode_kind,
            contains_recovery,
            failure_mode,
            retention_policy,
            assignment_id,
            scene_id,
            traceparent,
        )
        self.last_start_recording = {
            "run_id": run_id,
            "metadata": dict(metadata or {}),
            "require_action_source": require_action_source,
        }
        res: dict[str, Any] = {
            "run_id": run_id or "run_control_001",
            "status": "recording",
        }
        if self.run_dir is not None:
            res["run_dir"] = str(self.run_dir)
        if self.episode_uuid is not None:
            res["episode_uuid"] = self.episode_uuid
        return res

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.recording_marks.append(
                {
                    "kind": kind,
                    "payload": dict(payload or {}),
                    "expected_run_id": expected_run_id,
                }
            )
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: Any = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        diagnose: bool = False,
        expected_run_id: str | None = None,
        episode_kind: Any = None,
        contains_recovery: Any = None,
        failure_mode: Any = None,
        retention_policy: Any = None,
        assignment_id: Any = None,
    ) -> dict[str, Any]:
        del (
            outcome,
            outcome_reason,
            tags_update,
            metadata_update,
            diagnose,
            expected_run_id,
            episode_kind,
            contains_recovery,
            failure_mode,
            retention_policy,
            assignment_id,
        )
        return {"ok": True}

    def status_recording(self) -> dict[str, Any]:
        return dict(self.status_response)

    def close(self) -> None:
        self.closed = True


def test_unix_socket_hold_resume_roundtrip_with_live_stepping_loop(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "run" / "teleop-control.sock"
    run_dir = tmp_path / "bronze_run"
    run_dir.mkdir()
    episode_uuid = "01945000-0000-7000-8000-000000000042"

    sink = _BridgeTestSink(run_dir=run_dir, episode_uuid=episode_uuid)
    arm_input = _ControllableArmInput(gripped=True)
    trigger = _QueueTriggerSource()
    config = SessionConfig(
        rate_hz=100.0,
        require_grip=True,
        start_clutched=False,
        control_socket=sock_path,
        recording=RecordingConfig(enabled=True, run_id="run_live_001"),
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        config,
        sink,
        arm_input=arm_input,
        triggers=(trigger,),
    )

    stop_loop = threading.Event()
    loop_error: list[BaseException] = []

    def _run_step_loop() -> None:
        try:
            while not stop_loop.is_set() and session.phase == "running":
                session.step()
                time.sleep(0.005)
        except BaseException as exc:  # pragma: no cover
            loop_error.append(exc)

    session.start()
    loop_thread = threading.Thread(target=_run_step_loop, daemon=True)
    loop_thread.start()
    try:
        # Socket created with 0o660 permissions (matching /run/litchi root:litchi)
        assert sock_path.exists()
        st = os.lstat(sock_path)
        assert stat.S_ISSOCK(st.st_mode)
        assert stat.S_IMODE(st.st_mode) == 0o660

        # Wait until commands are actively flowing
        assert _wait_until(lambda: session.stats.commands_sent >= 3)

        # GET /v1/session/status before hold
        code, status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert set(status.keys()) == {
            "schema_version",
            "ok",
            "held",
            "motion_stopped",
            "recording_active",
            "active_run_id",
            "active_episode_uuid",
            "updated_at",
            "homing_state",
            "clutch_engaged",
            "last_event",
        }
        assert status["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert status["ok"] is True
        assert status["held"] is False
        assert status["motion_stopped"] is False
        assert status["recording_active"] is True
        assert status["active_run_id"] == "run_live_001"
        assert status["active_episode_uuid"] == episode_uuid
        assert status["homing_state"] == "idle"
        assert isinstance(status["clutch_engaged"], dict)
        assert all(
            isinstance(side, str) and isinstance(engaged, bool)
            for side, engaged in status["clutch_engaged"].items()
        )
        initial_event = _assert_last_event_shape(status["last_event"])
        _assert_rfc3339(status["updated_at"])

        # POST /v1/session/hold
        code, hold_resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold", "request_id": "req-hold-1"},
        )
        assert code == 200
        assert set(hold_resp.keys()) == {
            "schema_version",
            "ok",
            "held",
            "motion_stopped",
            "confirmed_at",
            "recording_active",
            "active_run_id",
        }
        assert hold_resp["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert hold_resp["ok"] is True
        assert hold_resp["held"] is True
        assert hold_resp["motion_stopped"] is True
        assert hold_resp["recording_active"] is True
        assert hold_resp["active_run_id"] == "run_live_001"
        _assert_rfc3339(hold_resp["confirmed_at"])

        # Verify clutch disengaged, safe stop sent once, and no commands emitted while held
        assert session.held is True
        assert session.motion_stopped is True
        assert session.clutch_engaged is False
        assert all(state == "clutched" for state in session.arm_states.values())
        assert len(sink.stop_calls) == 1
        assert sink.stop_calls[0]["level"] == "controlled_stop"

        code, just_held_status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        just_held_event = _assert_last_event_shape(just_held_status["last_event"])
        assert just_held_event["seq"] > initial_event["seq"]
        assert just_held_event["code"] == "SESSION_HELD"

        commands_at_hold = session.stats.commands_sent
        ticks_at_hold = session.stats.ticks
        # Even if operator tries to engage clutch while held, no motion is emitted
        trigger.emit(
            TriggerEvent(kind="clutch_hold", stamp_s=time.monotonic(), source="kb")
        )
        assert _wait_until(lambda: session.stats.ticks >= ticks_at_hold + 5)
        assert session.stats.commands_sent == commands_at_hold
        assert session.clutch_engaged is False

        # Verify session_held marker queued and delivered
        assert _wait_until(
            lambda: any(m["kind"] == "session_held" for m in sink.recording_marks)
        )
        held_marks = [m for m in sink.recording_marks if m["kind"] == "session_held"]
        assert len(held_marks) == 1
        assert held_marks[0]["payload"]["reason"] == "packml_hold"
        assert held_marks[0]["payload"]["request_id"] == "req-hold-1"
        assert held_marks[0]["expected_run_id"] == "run_live_001"

        # GET /v1/session/status reflects held + motion_stopped
        code, held_status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert held_status["held"] is True
        assert held_status["motion_stopped"] is True
        assert held_status["active_episode_uuid"] == episode_uuid
        held_event = _assert_last_event_shape(held_status["last_event"])
        assert held_event["seq"] > just_held_event["seq"]

        # Idempotent POST /v1/session/hold: no duplicate stop or marker
        code, hold_resp_2 = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "packml_hold_retry", "request_id": "req-hold-2"},
        )
        assert code == 200
        assert hold_resp_2["ok"] is True
        assert hold_resp_2["held"] is True
        assert hold_resp_2["motion_stopped"] is True
        time.sleep(0.03)
        assert len(sink.stop_calls) == 1
        assert (
            len([m for m in sink.recording_marks if m["kind"] == "session_held"]) == 1
        )

        # POST /v1/session/resume
        code, resume_resp = _unix_request(
            sock_path,
            "POST",
            "/v1/session/resume",
            {"reason": "packml_unhold", "request_id": "req-resume-1"},
        )
        assert code == 200
        assert set(resume_resp.keys()) == {
            "schema_version",
            "ok",
            "held",
            "confirmed_at",
            "recording_active",
            "active_run_id",
        }
        assert resume_resp["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert resume_resp["ok"] is True
        assert resume_resp["held"] is False
        assert resume_resp["recording_active"] is True
        assert resume_resp["active_run_id"] == "run_live_001"
        _assert_rfc3339(resume_resp["confirmed_at"])

        assert _wait_until(
            lambda: any(m["kind"] == "session_resumed" for m in sink.recording_marks)
        )
        resumed_marks = [
            m for m in sink.recording_marks if m["kind"] == "session_resumed"
        ]
        assert len(resumed_marks) == 1
        assert resumed_marks[0]["payload"]["reason"] == "packml_unhold"
        assert resumed_marks[0]["payload"]["request_id"] == "req-resume-1"

        # Idempotent POST /v1/session/resume: no duplicate marker
        code, resume_resp_2 = _unix_request(sock_path, "POST", "/v1/session/resume")
        assert code == 200
        assert resume_resp_2["ok"] is True
        assert resume_resp_2["held"] is False
        time.sleep(0.03)
        assert (
            len([m for m in sink.recording_marks if m["kind"] == "session_resumed"])
            == 1
        )

        # After resume, clutch MUST remain disengaged while grip is still held!
        ticks_after_resume = session.stats.ticks
        assert _wait_until(lambda: session.stats.ticks >= ticks_after_resume + 5)
        assert session.clutch_engaged is False
        assert session.stats.commands_sent == commands_at_hold

        # Explicit operator release & re-grip re-engages motion cleanly
        arm_input.set_gripped(False)
        ticks_released = session.stats.ticks
        assert _wait_until(lambda: session.stats.ticks >= ticks_released + 3)
        arm_input.set_gripped(True)
        assert _wait_until(lambda: session.stats.commands_sent > commands_at_hold + 2)
        assert session.clutch_engaged is True
    finally:
        stop_loop.set()
        loop_thread.join(timeout=2.0)
        session.close()

    assert not loop_error
    # Socket is cleanly unlinked on session.close()
    assert not sock_path.exists()


def test_stalled_loop_hold_returns_504_then_recovers_when_step_runs(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "stalled.sock"
    sink = _BridgeTestSink()
    arm_input = _ControllableArmInput(gripped=True)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(control_socket=sock_path),
        sink,
        arm_input=arm_input,
    )
    session.start()
    try:
        # Step once so arms are actively engaged, then stall (stop calling step)
        session.step(1.0)
        session.step(1.02)
        assert session.stats.commands_sent >= 1

        code, body = _unix_request(
            sock_path,
            "POST",
            "/v1/session/hold",
            {"reason": "supervisor_hold", "timeout_s": 0.12},
        )
        assert code == 504
        assert body["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert body["ok"] is False
        assert body["held"] is False
        assert body["motion_stopped"] is False
        assert "timed out" in body["error"].lower()

        # Status still accurately reports unconfirmed hold while stalled
        code, status = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert status["held"] is False
        assert status["motion_stopped"] is False

        # Once stalled loop unblocks and ticks, pending hold is applied fail-safe
        cmd = session.step(1.04)
        assert cmd is not None and cmd.is_empty()
        code, status_after = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code == 200
        assert status_after["held"] is True
        assert status_after["motion_stopped"] is True
    finally:
        session.close()


def test_idle_session_confirms_hold_immediately_and_tcp_mode_works() -> None:
    sink = _BridgeTestSink()
    session = TeleopSession(TIANJI_SHARPA_PROFILE, SessionConfig(), sink)
    assert session.phase == "idle"

    with SessionControlBridge(session, tcp_address=("127.0.0.1", 0)) as bridge:
        addr = bridge.tcp_address
        assert addr is not None and addr[1] > 0

        code, status = _tcp_request(addr, "GET", "/v1/session/status")
        assert code == 200
        assert status["held"] is False
        assert status["motion_stopped"] is True
        assert status["active_episode_uuid"] is None
        assert status["last_event"] is None

        code, hold = _tcp_request(addr, "POST", "/v1/session/hold")
        assert code == 200
        assert hold["ok"] is True
        assert hold["held"] is True
        assert hold["motion_stopped"] is True

        code, status_held = _tcp_request(addr, "GET", "/v1/session/status")
        assert code == 200
        held_event = _assert_last_event_shape(status_held["last_event"])
        assert held_event["code"] == "SESSION_HELD"
        assert held_event["params"] == {}

        code, resume = _tcp_request(addr, "POST", "/v1/session/resume")
        assert code == 200
        assert resume["ok"] is True
        assert resume["held"] is False

        code, status_resumed = _tcp_request(addr, "GET", "/v1/session/status")
        assert code == 200
        resumed_event = _assert_last_event_shape(status_resumed["last_event"])
        assert resumed_event["seq"] > held_event["seq"]
        assert resumed_event["code"] == "SESSION_RESUMED"
        assert resumed_event["params"] == {}


def test_socket_lifecycle_stale_cleanup_non_socket_guard_and_http_errors(
    tmp_path: Path,
) -> None:
    sink = _BridgeTestSink()
    session = TeleopSession(TIANJI_SHARPA_PROFILE, SessionConfig(), sink)

    # 1. Refuses to overwrite an existing regular file
    regular_file = tmp_path / "not_a_socket"
    regular_file.write_text("keep me", encoding="utf-8")
    bad_bridge = SessionControlBridge(session, socket_path=regular_file)
    with pytest.raises(RuntimeError, match="non-socket"):
        bad_bridge.start()
    assert regular_file.read_text(encoding="utf-8") == "keep me"

    # 2. Replaces a stale Unix socket cleanly
    stale_sock_path = tmp_path / "stale.sock"
    stale_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale_sock.bind(str(stale_sock_path))
    stale_sock.close()
    assert stale_sock_path.exists()

    bridge = SessionControlBridge(session, socket_path=stale_sock_path)
    bridge.start()
    try:
        assert bridge.running is True
        # 404 unknown path
        code, body = _unix_request(stale_sock_path, "GET", "/v1/unknown")
        assert code == 404
        assert body["ok"] is False
        assert body["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION

        # 405 wrong methods
        code, body = _unix_request(stale_sock_path, "GET", "/v1/session/hold")
        assert code == 405
        assert body["ok"] is False
        code, body = _unix_request(stale_sock_path, "POST", "/v1/session/status")
        assert code == 405
        assert body["ok"] is False

        # 400 malformed JSON & invalid field types
        code, body = _unix_request(
            stale_sock_path, "POST", "/v1/session/hold", raw_body=b"{bad json"
        )
        assert code == 400
        assert body["ok"] is False
        code, body = _unix_request(
            stale_sock_path, "POST", "/v1/session/hold", {"reason": 123}
        )
        assert code == 400
        assert body["ok"] is False
        code, body = _unix_request(
            stale_sock_path, "POST", "/v1/session/hold", {"timeout_s": -1}
        )
        assert code == 400
        assert body["ok"] is False
    finally:
        bridge.close()
        bridge.close()  # idempotent

    assert bridge.running is False
    assert not stale_sock_path.exists()


def test_cli_run_control_socket_flag_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = build_parser()
    args_default = parser.parse_args(["run"])
    assert args_default.control_socket is None
    assert args_default.control_socket_mode == 0o660

    sock_path = tmp_path / "cli.sock"
    args_with_sock = parser.parse_args(
        ["run", "--control-socket", str(sock_path), "--control-socket-mode", "0600"]
    )
    assert args_with_sock.control_socket == sock_path
    assert args_with_sock.control_socket_mode == 0o600

    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--control-socket-mode", "0999"])

    cli_main_module = importlib.import_module("stator_teleop.cli.main")
    sink = _BridgeTestSink()
    monkeypatch.setattr(cli_main_module, "StatorControlSink", lambda **_kw: sink)

    captured_configs: list[SessionConfig] = []
    orig_session_cls = cli_main_module.TeleopSession

    def _capture_session(profile: Any, config: SessionConfig, *a: Any, **kw: Any):
        captured_configs.append(config)
        return orig_session_cls(profile, config, *a, **kw)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _capture_session)

    rc = cli_main(
        [
            "run",
            "--arm-input",
            "none",
            "--hand-input",
            "none",
            "--no-tui",
            "--max-ticks",
            "2",
            "--control-socket",
            str(sock_path),
            "--control-socket-mode",
            "0600",
        ]
    )
    assert rc == 0
    assert len(captured_configs) == 1
    assert captured_configs[0].control_socket == sock_path
    assert captured_configs[0].control_socket_mode == 0o600
    assert not sock_path.exists()


def test_control_socket_custom_mode_and_external_attached_run_id_status(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "custom" / "teleop-control.sock"
    sink = _BridgeTestSink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            control_socket=sock_path,
            control_socket_mode=0o600,
            recording=RecordingConfig(enabled=False, stream_sidecar=False),
        ),
        sink,
    )
    session.start()
    try:
        st = os.lstat(sock_path)
        assert stat.S_ISSOCK(st.st_mode)
        assert stat.S_IMODE(st.st_mode) == 0o600

        code0, st0 = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code0 == 200
        assert st0["recording_active"] is False
        assert st0["active_run_id"] is None

        session.attach_sidecar("ext_run_42", episode_uuid="ep-uuid-42")
        code1, st1 = _unix_request(sock_path, "GET", "/v1/session/status")
        assert code1 == 200
        assert st1["recording_active"] is True
        assert st1["active_run_id"] == "ext_run_42"
        assert st1["active_episode_uuid"] == "ep-uuid-42"
    finally:
        session.close()
    assert not sock_path.exists()


def test_f11_action_source_forwarding_in_session_and_cli_check_station(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # 1. TeleopSession forwards require_action_source + teleop_sidecar_expected=False when sidecar disabled
    sink_no_sc = _BridgeTestSink()
    session_no_sc = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=True,
                sidecar_in_run_dir=False,
                sidecar_dir=None,
                require_action_source=True,
            )
        ),
        sink_no_sc,
    )
    session_no_sc.start()
    try:
        assert sink_no_sc.last_start_recording["require_action_source"] is True
        assert (
            sink_no_sc.last_start_recording["metadata"]["teleop_sidecar_expected"]
            is False
        )
    finally:
        session_no_sc.close()

    # 2. TeleopSession forwards teleop_sidecar_expected=True when sidecar enabled (default)
    sink_with_sc = _BridgeTestSink()
    session_with_sc = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=True,
                sidecar_in_run_dir=True,
                require_action_source=True,
            )
        ),
        sink_with_sc,
    )
    session_with_sc.start()
    try:
        assert sink_with_sc.last_start_recording["require_action_source"] is True
        assert (
            sink_with_sc.last_start_recording["metadata"]["teleop_sidecar_expected"]
            is True
        )
    finally:
        session_with_sc.close()

    # 3. CLI check-station reports sidecar_enabled without calling status_recording()
    cli_main_module = importlib.import_module("stator_teleop.cli.main")

    sink_no_sidecar = _BridgeTestSink()

    def _fail_status() -> dict[str, Any]:
        raise AssertionError("check-station must not call status_recording()")

    monkeypatch.setattr(sink_no_sidecar, "status_recording", _fail_status)
    monkeypatch.setattr(
        cli_main_module, "StatorControlSink", lambda **_kw: sink_no_sidecar
    )
    rc = cli_main(
        [
            "check-station",
            "--profile",
            "tianji-sharpa",
            "--no-sidecar-in-run-dir",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sidecar_enabled"] is False
    assert "action_sources" not in report

    sink_default = _BridgeTestSink()
    monkeypatch.setattr(sink_default, "status_recording", _fail_status)
    monkeypatch.setattr(
        cli_main_module, "StatorControlSink", lambda **_kw: sink_default
    )
    rc2 = cli_main(["check-station", "--profile", "tianji-sharpa"])
    assert rc2 == 0
    report2 = json.loads(capsys.readouterr().out)
    assert report2["sidecar_enabled"] is True
    assert "action_sources" not in report2


class _StubControlTarget:
    def control_status(self) -> dict[str, Any]:
        return {"state": "execute"}

    def request_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        del reason, request_id, timeout_s
        return {"state": "held"}

    def request_resume(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        del reason, request_id
        return {"state": "execute"}


def test_session_control_bridge_rejects_non_loopback_tcp() -> None:
    target = _StubControlTarget()
    for bad_host in ("0.0.0.0", "192.0.2.1", "::", "example.com"):
        with pytest.raises(ValueError, match="loopback"):
            SessionControlBridge(target, tcp_address=(bad_host, 0))

    # Loopback addresses are accepted
    for ok_host in ("localhost", "127.0.0.1", "::1"):
        bridge = SessionControlBridge(target, tcp_address=(ok_host, 0))
        assert bridge.tcp_address == (ok_host, 0)


def test_session_control_bridge_unix_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bridge_mod = importlib.import_module("stator_teleop.session.control_bridge")
    monkeypatch.setattr(bridge_mod, "_ThreadingUnixHTTPServer", None)
    bridge = SessionControlBridge(
        _StubControlTarget(), socket_path=tmp_path / "control.sock"
    )
    with pytest.raises(RuntimeError, match="Unix domain sockets are not supported"):
        bridge.start()
