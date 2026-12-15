"""Stage S3 unit and integration tests for ADR-2026-12-15-01 stator-teleop spoke upgrades.

Covers:
1. PicoArmInput.diagnostics() across all 5 states (DISCONNECTED, RECONNECTING,
   TRACKING_LOST, UNCALIBRATED, READY) and structured SessionTelemetry events.
2. FaultService WARN + TTL trigger/renew/clear via InputFaultReporter & StatorControlSink
   (and structural enforcement that zero ERROR/CRITICAL faults are ever emitted).
3. Bug #5 fix: HoldToHomeController & StatorServo.observe() severity filtering
   (INFO/WARN never block or abort homing; ERROR/CRITICAL still block/abort).
4. Bug #1 fix & C1: RecordingCoordinator.emit_marker() using 'body' lease on
   externally-owned attached runs (AuthorizesMarker), multi-spoke 'recording'
   lease HANDOFF/release lifecycle, and task_description forwarding.
5. C2: Headless GET /v1/tasks/active fetch over UDS and HTTP with CLI fallback.
6. Extended teleop_session_control_v1 GET /v1/session/status fields:
   homing_state, clutch_engaged, and last_event.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import http.client
import http.server
import inspect
import json
from pathlib import Path
import socket
import socketserver
import threading
import time
from typing import Any

import pytest

from stator.client import RobotClient
from stator.core.embodiment import (
    PROTOCOL_REVISION,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.faults import Fault, FaultId
from stator.core.geometry import Pose3D
from stator.server import (
    BackendGroupState,
    BackendObservation,
    ExecutionOutcome,
    PlannedMove,
    PlannedServo,
    StatorServer,
    StopOutcome,
)
from stator_teleop.cli.main import build_parser
from stator_teleop.core import (
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    ActiveFault,
    ArmSide,
    EventEntry,
    InputHealth,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.inputs import ManusHandInput, PicoArmInput
from stator_teleop.inputs import pico as pico_mod
from stator_teleop.session import (
    SESSION_CONTROL_SCHEMA_VERSION,
    ActiveTask,
    HoldToHomeController,
    InputFaultReporter,
    SessionControlBridge,
    SessionStats,
    SessionTelemetry,
    TeleopSession,
    derive_input_faults,
    fetch_active_task,
)
from stator_teleop.sink import StatorControlSink


class _TianjiSharpaTestBackend:
    """Self-contained in-memory RobotBackend matching TIANJI_SHARPA_PROFILE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.servo_commands: list[PlannedServo] = []
        self.stops: list[tuple[str, tuple[str, ...] | None]] = []
        self._left_pose = Pose3D("torso", 0.35, 0.25, 0.45, 0.0, 0.0, 0.0, 1.0)
        self._right_pose = Pose3D("torso", 0.35, -0.25, 0.45, 0.0, 0.0, 0.0, 1.0)
        self._left_arm_q = {f"left_j{i}": 0.0 for i in range(1, 8)}
        self._right_arm_q = {f"right_j{i}": 0.0 for i in range(1, 8)}
        self._left_hand_q = {f"left_{j}": 0.0 for j in SHARPA_UNPREFIXED_JOINTS}
        self._right_hand_q = {f"right_{j}": 0.0 for j in SHARPA_UNPREFIXED_JOINTS}

    def describe(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            protocol_revision=PROTOCOL_REVISION,
            station=StationIdentity(
                robot_type="tianji_sharpa",
                robot_id="tianji-s3-test",
                site="hq",
                area="teleop_lab",
                cell="cell_01",
                station_id="st_01",
                node_id="node_01",
            ),
            provenance=SoftwareProvenance(
                spec_version="v3.0.0",
                release_id="rel-s3",
                calibration_status="valid",
                use_sim_time=True,
            ),
            model=RobotModel(
                groups=(
                    MotionGroupSpec(
                        name="left_arm",
                        joints=tuple(
                            JointSpec(f"left_j{i}", "rad") for i in range(1, 8)
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="torso",
                        tip_frame="TCP_Link_L",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="right_arm",
                        joints=tuple(
                            JointSpec(f"right_j{i}", "rad") for i in range(1, 8)
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="torso",
                        tip_frame="TCP_Link_R",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="left_hand",
                        joints=tuple(
                            JointSpec(f"left_{j}", "rad")
                            for j in SHARPA_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                    MotionGroupSpec(
                        name="right_hand",
                        joints=tuple(
                            JointSpec(f"right_{j}", "rad")
                            for j in SHARPA_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                ),
                sensors=(),
            ),
        )

    def observe(self) -> BackendObservation:
        with self._lock:
            return BackendObservation(
                groups={
                    "left_arm": BackendGroupState(
                        positions=dict(self._left_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._left_pose,
                    ),
                    "right_arm": BackendGroupState(
                        positions=dict(self._right_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._right_pose,
                    ),
                    "left_hand": BackendGroupState(
                        positions=dict(self._left_hand_q),
                        control_mode="servo_joint",
                    ),
                    "right_hand": BackendGroupState(
                        positions=dict(self._right_hand_q),
                        control_mode="servo_joint",
                    ),
                }
            )

    def get_image(self, sensor: str) -> Any:
        del sensor
        return None

    def execute_move(
        self,
        planned: PlannedMove,
        *,
        wait: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del planned, wait, timeout_s
        return ExecutionOutcome("succeeded")

    def execute_servo(self, planned: PlannedServo) -> ExecutionOutcome:
        with self._lock:
            self.servo_commands.append(planned)
        return ExecutionOutcome("succeeded")

    def set_control_mode(
        self,
        group: str,
        mode: str,
        *,
        verify_feedback: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del group, mode, verify_feedback, timeout_s
        return ExecutionOutcome("succeeded")

    def stop(self, level: str, groups: tuple[str, ...] | None = None) -> StopOutcome:
        with self._lock:
            self.stops.append((level, groups))
        return StopOutcome("true", "succeeded")


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


class _MockPicoSDK:
    """Controllable mock xrobotoolkit_sdk for deterministic PicoArmInput tests."""

    def __init__(self) -> None:
        self.stamp_ns: int = 0
        self.left_pose: list[float] | None = [-0.2, 1.0, -0.3, 0.0, 0.0, 0.0, 1.0]
        self.right_pose: list[float] | None = [0.2, 1.0, -0.3, 0.0, 0.0, 0.0, 1.0]
        self.head_pose: list[float] | None = [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.left_grip: float = 0.0
        self.right_grip: float = 0.0
        self.a_button: bool = False
        self.b_button: bool = False
        self.init_calls: int = 0
        self.close_calls: int = 0
        self.on_close_hook: Any = None

    def init(self) -> None:
        self.init_calls += 1

    def close(self) -> None:
        self.close_calls += 1
        if callable(self.on_close_hook):
            self.on_close_hook()

    def get_time_stamp_ns(self) -> int:
        return self.stamp_ns

    def get_left_controller_pose(self) -> list[float] | None:
        return self.left_pose

    def get_right_controller_pose(self) -> list[float] | None:
        return self.right_pose

    def get_headset_pose(self) -> list[float] | None:
        return self.head_pose

    def get_left_grip(self) -> float:
        return self.left_grip

    def get_right_grip(self) -> float:
        return self.right_grip

    def get_A_button(self) -> bool:
        return self.a_button

    def get_B_button(self) -> bool:
        return self.b_button


class _FakeGlove:
    """Minimal non-blocking Manus glove handle for diagnostics/fault tests."""

    def __init__(self, *, connected: bool = True) -> None:
        self.connected = connected
        self._seq = 0

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def read_frame(self, side: str, *, timeout_s: float = 0.0) -> Any | None:
        del timeout_s
        if not self.connected:
            return None
        self._seq += 1

        class _Kp:
            def __init__(self, idx: int) -> None:
                self.position = (0.01 * idx, 0.0, 0.0)

        class _Frame:
            pass

        f = _Frame()
        f.side = side  # type: ignore[attr-defined]
        f.keypoints = [_Kp(i) for i in range(25)]  # type: ignore[attr-defined]
        f.sequence = self._seq  # type: ignore[attr-defined]
        f.timestamp_s = 100.0 + 0.01 * self._seq  # type: ignore[attr-defined]
        return f


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = str(socket_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _unix_get_json(socket_path: Path, path: str) -> tuple[int, dict[str, Any]]:
    conn = _UnixHTTPConnection(socket_path)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _wait_until(predicate: Any, *, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class _FakeSinkForS3:
    """Lightweight in-memory ControlSink recording service faults, start/stop, and markers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_faults: tuple[str, ...] = ()
        self.active_fault_records: tuple[ActiveFault, ...] = ()
        self.arm_joints: dict[str, tuple[float, ...]] = {
            "left_arm": (0.2,) * 7,
            "right_arm": (-0.2,) * 7,
        }
        self.hand_positions: dict[str, tuple[float, ...]] = {
            "left_hand": (0.0,) * 22,
            "right_hand": (0.0,) * 22,
        }
        self.triggered_faults: list[dict[str, Any]] = []
        self.cleared_faults: list[dict[str, Any]] = []
        self.start_recording_calls: list[dict[str, Any]] = []
        self.marks: list[dict[str, Any]] = []
        self.stops: list[tuple[str, tuple[str, ...] | None]] = []
        self.servos: list[TeleopCommand] = []

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def close(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return {"ok": True, "recorder_available": True, "issues": []}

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

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={g: Pose("torso", 0.3, 0.0, 0.4) for g in arm_groups},
            arm_joints={
                g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
            },
            hand_positions={
                g: self.hand_positions[g]
                for g in hand_groups
                if g in self.hand_positions
            },
            stamp_s=1.0,
            active_faults=self.active_faults,
            active_fault_records=self.active_fault_records,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: TeleopCommand) -> None:
        self.servos.append(command)
        for group, q in command.arm_joints.items():
            self.arm_joints[group] = q
        for group, q in command.hand_joints.items():
            self.hand_positions[group] = q

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        self.stops.append((level, tuple(groups) if groups is not None else None))

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = None,
        task_id: str | None = None,
        task_description: str | None = None,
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
        entry = {
            "run_id": run_id or "fake_run_1",
            "collection_mode": collection_mode,
            "task": task,
            "task_id": task_id,
            "task_description": task_description,
            "operator_id": operator_id,
            "tags": dict(tags or {}),
            "metadata": dict(metadata or {}),
            "assignment_id": assignment_id,
            "scene_id": scene_id,
            "traceparent": traceparent,
            "require_action_source": require_action_source,
        }
        del episode_kind, contains_recovery, failure_mode, retention_policy
        with self._lock:
            self.start_recording_calls.append(entry)
        return {
            "ok": True,
            "recording": True,
            "state": "recording",
            "run_id": entry["run_id"],
            "episode_uuid": "019b21a8-4b10-7e80-9f12-4c7d82a901e3",
        }

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.marks.append(
                {
                    "kind": kind,
                    "payload": dict(payload or {}),
                    "expected_run_id": expected_run_id,
                }
            )
        return {"ok": True, "kind": kind, "run_id": expected_run_id or ""}

    def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "recording": False, "state": "complete", **kwargs}

    def list_tools(self) -> tuple[str, ...]:
        return ()

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        del name, payload
        return {}

    def trigger_service_fault(self, **kwargs: Any) -> None:
        with self._lock:
            self.triggered_faults.append(dict(kwargs))

    def clear_service_fault(self, **kwargs: Any) -> None:
        with self._lock:
            self.cleared_faults.append(dict(kwargs))

    @property
    def lease_error(self) -> Exception | None:
        return None


# ---------------------------------------------------------------------------
# 1. PicoArmInput.diagnostics() across all 5 states + SessionTelemetry events
# ---------------------------------------------------------------------------


def test_pico_diagnostics_distinguishes_all_five_states_and_emits_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = _MockPicoSDK()
    reconnecting_seen: list[dict[ArmSide, InputHealth]] = []

    adapter = PicoArmInput(
        sdk=sdk,
        sides=("left", "right"),
        stale_timeout_s=0.35,
        calibrate_heading=True,
        reconnect_interval_s=1.0,
    )

    # Before start: DISCONNECTED
    pre = adapter.diagnostics()
    assert pre["left"].status == "DISCONNECTED"
    assert pre["right"].status == "DISCONNECTED"
    assert pre["left"].stale is True
    assert pre["left"].alive is False

    adapter.start()

    # 1. DISCONNECTED (SDK timestamp stall > stale_timeout_s)
    sdk.stamp_ns = 0
    assert adapter.poll(1.0) == {}
    d_disc = adapter.diagnostics()
    assert d_disc["left"].status == "DISCONNECTED"
    assert d_disc["right"].status == "DISCONNECTED"
    assert d_disc["left"].stale is True
    assert d_disc["left"].alive is True
    events = adapter.drain_events()
    codes = [e.code for e in events]
    assert "PICO_HEADING_PROMPT" in codes
    assert "PICO_DISCONNECTED" in codes

    # 2. RECONNECTING (injected SDK reconnect hook observes RECONNECTING live)
    sdk.on_close_hook = lambda: reconnecting_seen.append(adapter.diagnostics())
    assert adapter.poll(2.5) == {}
    assert len(reconnecting_seen) == 1
    assert reconnecting_seen[0]["left"].status == "RECONNECTING"
    assert reconnecting_seen[0]["right"].status == "RECONNECTING"
    assert reconnecting_seen[0]["left"].stale is True
    sdk.on_close_hook = None
    assert any(e.code == "PICO_RECONNECTING" for e in adapter.drain_events())

    # Also verify shared-SDK _SHARED_SDK_RECONNECTING flag maps to RECONNECTING
    shared_adapter = PicoArmInput(sdk=None, sides=("left",))
    monkeypatch.setattr(pico_mod, "_SHARED_SDK_RECONNECTING", True)
    assert shared_adapter.diagnostics()["left"].status == "RECONNECTING"
    monkeypatch.setattr(pico_mod, "_SHARED_SDK_RECONNECTING", False)

    # 3. UNCALIBRATED (fresh timestamp arrives, heading calibration not ready)
    sdk.stamp_ns = 1000
    assert adapter.poll(3.0) == {}
    d_uncal = adapter.diagnostics()
    assert d_uncal["left"].status == "UNCALIBRATED"
    assert d_uncal["right"].status == "UNCALIBRATED"
    assert d_uncal["left"].stale is False
    assert any(e.code == "PICO_RECONNECTED" for e in adapter.drain_events())

    # Complete heading calibration (press A then release A)
    sdk.stamp_ns = 2000
    sdk.a_button = True
    assert adapter.poll(3.02) == {}
    sdk.stamp_ns = 3000
    sdk.a_button = False
    sdk.left_pose = None  # Left controller missing while right is valid
    samples = adapter.poll(3.04)
    assert "right" in samples and "left" not in samples
    cal_events = adapter.drain_events()
    assert any(e.code == "PICO_HEADING_CALIBRATED" for e in cal_events)

    # 4. TRACKING_LOST on left, READY on right
    d_partial = adapter.diagnostics()
    assert d_partial["left"].status == "TRACKING_LOST"
    assert d_partial["left"].stale is True
    assert d_partial["left"].dropped_count >= 1
    assert d_partial["right"].status == "READY"
    assert d_partial["right"].stale is False
    assert d_partial["right"].read_count >= 1

    # 5. READY on both sides once left pose recovers
    sdk.left_pose = [-0.2, 1.0, -0.3, 0.0, 0.0, 0.0, 1.0]
    sdk.stamp_ns = 4000
    samples_both = adapter.poll(3.06)
    assert set(samples_both) == {"left", "right"}
    d_ready = adapter.diagnostics()
    assert d_ready["left"].status == "READY"
    assert d_ready["right"].status == "READY"
    assert d_ready["left"].stale is False
    assert d_ready["right"].stale is False

    # Stall again > stale_timeout_s -> back to DISCONNECTED
    assert adapter.poll(3.50) == {}
    assert adapter.diagnostics()["left"].status == "DISCONNECTED"
    assert any(e.code == "PICO_DISCONNECTED" for e in adapter.drain_events())

    adapter.close()


# ---------------------------------------------------------------------------
# 2. FaultService WARN + TTL trigger/renew/clear (Pico & Manus, zero ERROR/CRITICAL)
# ---------------------------------------------------------------------------


def test_fault_reporter_triggers_renews_and_clears_only_warn_faults() -> None:
    triggered: list[dict[str, Any]] = []
    cleared: list[dict[str, Any]] = []
    reporter = InputFaultReporter(
        trigger_fn=lambda **kw: triggered.append(kw),
        clear_fn=lambda **kw: cleared.append(kw),
        is_connected=lambda: True,
        is_closed=lambda: False,
        ttl_s=5.0,
        renew_interval_s=2.0,
    )
    try:
        # 1. Pico disconnected + Manus right disconnected -> trigger WARN + ttl=5.0
        arm_disc = {
            "left": InputHealth(
                "pico", "left", True, 0.0, None, True, 0, 0, status="DISCONNECTED"
            ),
            "right": InputHealth(
                "pico", "right", True, 0.0, None, True, 0, 0, status="DISCONNECTED"
            ),
        }
        hand_disc = {
            "left": InputHealth("manus", "left", True, 90.0, 0.01, False, 10, 0),
            "right": InputHealth("manus", "right", True, 0.0, None, True, 0, 0),
        }
        reporter.observe(arm_disc, hand_disc, now_s=10.0)
        assert reporter.flush(timeout_s=2.0)

        assert {(t["code"], t["instance"]) for t in triggered} == {
            ("PICO_DISCONNECTED", ""),
            ("MANUS_DISCONNECTED", "right"),
        }
        assert all(t["source"] == "teleop" for t in triggered)
        assert all(t["severity"] == "warn" for t in triggered)
        assert all(t["ttl_s"] == pytest.approx(5.0) for t in triggered)

        # 2. Within renew interval (1.0s later) -> no redundant triggers
        triggered.clear()
        reporter.observe(arm_disc, hand_disc, now_s=11.0)
        assert reporter.flush(timeout_s=2.0)
        assert triggered == []

        # 3. Past renew interval (>= 2.0s) -> renews TTL
        reporter.observe(arm_disc, hand_disc, now_s=12.1)
        assert reporter.flush(timeout_s=2.0)
        assert {(t["code"], t["instance"]) for t in triggered} == {
            ("PICO_DISCONNECTED", ""),
            ("MANUS_DISCONNECTED", "right"),
        }

        # 4. Pico recovers to UNCALIBRATED, Manus recovers -> clears old, triggers HEADING_UNCALIBRATED
        triggered.clear()
        cleared.clear()
        arm_uncal = {
            "left": InputHealth(
                "pico", "left", True, 0.0, 0.0, False, 0, 0, status="UNCALIBRATED"
            ),
            "right": InputHealth(
                "pico", "right", True, 0.0, 0.0, False, 0, 0, status="UNCALIBRATED"
            ),
        }
        hand_ok = {
            "left": InputHealth("manus", "left", True, 90.0, 0.01, False, 11, 0),
            "right": InputHealth("manus", "right", True, 90.0, 0.01, False, 1, 0),
        }
        reporter.observe(arm_uncal, hand_ok, now_s=12.5)
        assert reporter.flush(timeout_s=2.0)
        assert {(c["code"], c["instance"]) for c in cleared} == {
            ("PICO_DISCONNECTED", ""),
            ("MANUS_DISCONNECTED", "right"),
        }
        assert [(t["code"], t["instance"], t["severity"]) for t in triggered] == [
            ("HEADING_UNCALIBRATED", "", "warn")
        ]

        # 5. Calibrated with left TRACKING_LOST -> clears HEADING_UNCALIBRATED, triggers PICO_TRACKING_LOST
        triggered.clear()
        cleared.clear()
        arm_lost = {
            "left": InputHealth(
                "pico", "left", True, 0.0, 0.5, True, 0, 0, status="TRACKING_LOST"
            ),
            "right": InputHealth(
                "pico", "right", True, 60.0, 0.01, False, 5, 0, status="READY"
            ),
        }
        reporter.observe(arm_lost, hand_ok, now_s=13.0)
        assert reporter.flush(timeout_s=2.0)
        assert {(c["code"], c["instance"]) for c in cleared} == {
            ("HEADING_UNCALIBRATED", ""),
        }
        assert [(t["code"], t["instance"], t["severity"]) for t in triggered] == [
            ("PICO_TRACKING_LOST", "left", "warn")
        ]

        # 6. Full recovery -> clears PICO_TRACKING_LOST
        cleared.clear()
        arm_ready = {
            "left": InputHealth(
                "pico", "left", True, 60.0, 0.01, False, 1, 0, status="READY"
            ),
            "right": InputHealth(
                "pico", "right", True, 60.0, 0.01, False, 6, 0, status="READY"
            ),
        }
        reporter.observe(arm_ready, hand_ok, now_s=13.5)
        assert reporter.flush(timeout_s=2.0)
        assert {(c["code"], c["instance"]) for c in cleared} == {
            ("PICO_TRACKING_LOST", "left"),
        }
        assert reporter.active_keys == frozenset()
    finally:
        reporter.close(is_connected=True)


def test_fault_service_end_to_end_never_triggers_session_phase_faulted(
    tmp_path: Path,
) -> None:
    """Real StatorServer + TeleopSession: degraded Pico/Manus emit WARN+ttl only, never FAULTED."""
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")
    sdk = _MockPicoSDK()
    sdk.stamp_ns = 0  # Starts disconnected
    pico_in = PicoArmInput(
        sdk=sdk, sides=("left", "right"), stale_timeout_s=0.35, calibrate_heading=True
    )
    glove = _FakeGlove(connected=False)
    manus_in = ManusHandInput(
        sides=("left", "right"),
        glove_factory=lambda _side: glove,
        background=False,
        stale_timeout_s=0.25,
    )

    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(target=host, client_id="teleop_fault_e2e")
        # Structural safety: StatorControlSink forbids ERROR/CRITICAL service faults.
        with pytest.raises(ValueError, match="'info' or 'warn'"):
            sink.trigger_service_fault(
                source="teleop",
                code="FORBIDDEN",
                severity="error",  # type: ignore[arg-type]
                title="forbidden",
            )
        with pytest.raises(ValueError, match="'info' or 'warn'"):
            sink.trigger_service_fault(
                source="teleop",
                code="FORBIDDEN",
                severity="critical",  # type: ignore[arg-type]
                title="forbidden",
            )

        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(
                target=host,
                client_id="teleop_fault_e2e",
                recording=RecordingConfig(enabled=False, stream_sidecar=False),
            ),
            sink,
            arm_input=pico_in,
            hand_input=manus_in,
        )
        session.start()
        try:
            with RobotClient(
                host, client_id="observer", acquire_lease=False
            ) as observer:
                # Tick 1: Pico disconnected, Manus disconnected
                session.step(now_s=1.0)
                assert session.flush_input_faults(timeout_s=2.0)

                faults = observer.faults.list().active
                by_alarm = {f.fault_id.alarm_id: f for f in faults}
                assert "teleop:PICO_DISCONNECTED" in by_alarm
                assert "teleop:MANUS_DISCONNECTED:left" in by_alarm
                assert "teleop:MANUS_DISCONNECTED:right" in by_alarm
                for f in faults:
                    assert f.origin == "service"
                    assert f.severity in ("info", "warn")
                    assert f.ttl_s == pytest.approx(5.0)
                # Critical invariant from FaultService.tla: session phase NEVER faults!
                assert observer.inspect().phase != "faulted"

                # Recover Pico to UNCALIBRATED and Manus to healthy
                sdk.stamp_ns = 1000
                glove.connected = True
                session.step(now_s=1.05)
                assert session.flush_input_faults(timeout_s=2.0)

                faults2 = observer.faults.list().active
                alarms2 = {f.fault_id.alarm_id for f in faults2}
                assert "teleop:PICO_DISCONNECTED" not in alarms2
                assert "teleop:MANUS_DISCONNECTED:left" not in alarms2
                assert "teleop:MANUS_DISCONNECTED:right" not in alarms2
                assert "teleop:HEADING_UNCALIBRATED" in alarms2
                assert observer.inspect().phase != "faulted"

                # Calibrate heading -> all teleop faults cleared
                sdk.stamp_ns = 2000
                sdk.a_button = True
                session.step(now_s=1.10)
                sdk.stamp_ns = 3000
                sdk.a_button = False
                session.step(now_s=1.15)
                assert session.flush_input_faults(timeout_s=2.0)

                assert observer.faults.list().active == ()
                # Structured Pico events surfaced into SessionTelemetry
                ev_codes = {e.code for e in session.snapshot().events}
                assert "PICO_HEADING_PROMPT" in ev_codes
                assert "PICO_DISCONNECTED" in ev_codes
                assert "PICO_RECONNECTED" in ev_codes
                assert "PICO_HEADING_CALIBRATED" in ev_codes
        finally:
            session.close()


# ---------------------------------------------------------------------------
# 3. Bug #5: HoldToHomeController & StatorServo severity filtering
# ---------------------------------------------------------------------------


def test_hold_to_home_ignores_warn_and_info_faults_and_aborts_on_error_or_critical() -> (
    None
):
    home_joints = {
        "left_arm": (0.0,) * 7,
        "right_arm": (0.0,) * 7,
    }
    sink = _FakeSinkForS3()

    # Case A: WARN and INFO faults active (structured ActiveFault + string formats) -> homing SUCCEEDS
    sink.active_faults = (
        "warn:sharpa:0x0907",
        "warn:teleop:PICO_TRACKING_LOST:left",
        "info:teleop:HEADING_UNCALIBRATED",
    )
    sink.active_fault_records = (
        ActiveFault("sharpa:0x0907", "warn", origin="system"),
        ActiveFault("teleop:PICO_TRACKING_LOST:left", "warn", origin="service"),
        ActiveFault("teleop:HEADING_UNCALIBRATED", "info", origin="service"),
    )
    ctrl = HoldToHomeController(hold_s=0.1, max_speed_rad_s=1.0, min_duration_s=0.4)
    assert ctrl.on_hold_pressed(1.0)
    assert ctrl.status_label == "arming"

    res_start = ctrl.tick(
        1.15,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert res_start.outcome is not None and res_start.outcome.kind == "started"
    assert ctrl.status_label == "moving"

    # Mid-homing tracking check tick (> 0.25s) with WARN faults still active -> keeps moving
    assert res_start.command is not None
    sink.send_servo(res_start.command)
    res_mid = ctrl.tick(
        1.45,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert res_mid.outcome is None
    assert res_mid.command is not None
    sink.send_servo(res_mid.command)

    # Complete homing -> status_label == "homed"
    res_done = ctrl.tick(
        1.60,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert res_done.outcome is not None and res_done.outcome.kind == "completed"
    assert ctrl.status_label == "homed"

    # Case B: Legacy string-only WARN/INFO (no active_fault_records) -> also SUCCEEDS
    sink.arm_joints = {"left_arm": (0.2,) * 7, "right_arm": (-0.2,) * 7}
    sink.active_fault_records = ()
    sink.active_faults = ("warn:sharpa:0x0907", "info:teleop:HEADING_UNCALIBRATED")
    ctrl_legacy = HoldToHomeController(
        hold_s=0.1, max_speed_rad_s=1.0, min_duration_s=0.2
    )
    ctrl_legacy.on_hold_pressed(2.0)
    r_leg = ctrl_legacy.tick(
        2.15,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert r_leg.outcome is not None and r_leg.outcome.kind == "started"

    # Case C: ERROR fault blocks start -> failed & status_label == "aborted"
    sink.active_fault_records = (
        ActiveFault("sharpa:0x0907", "warn", origin="system"),
        ActiveFault("arm_left:OVERHEAT", "error", origin="system"),
    )
    sink.active_faults = ("warn:sharpa:0x0907", "error:arm_left:OVERHEAT")
    ctrl_err = HoldToHomeController(hold_s=0.1, max_speed_rad_s=1.0, min_duration_s=0.4)
    ctrl_err.on_hold_pressed(3.0)
    r_err = ctrl_err.tick(
        3.15,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert r_err.outcome is not None and r_err.outcome.kind == "failed"
    assert "arm_left:OVERHEAT" in r_err.outcome.reason
    assert "sharpa:0x0907" not in r_err.outcome.reason
    assert ctrl_err.status_label == "aborted"

    # Case D: CRITICAL fault injected mid-homing aborts moving trajectory
    sink.arm_joints = {"left_arm": (0.3,) * 7, "right_arm": (-0.3,) * 7}
    sink.active_fault_records = ()
    sink.active_faults = ()
    ctrl_crit = HoldToHomeController(
        hold_s=0.1, max_speed_rad_s=0.5, min_duration_s=1.0
    )
    ctrl_crit.on_hold_pressed(4.0)
    r0 = ctrl_crit.tick(
        4.15,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert r0.outcome is not None and r0.outcome.kind == "started"
    sink.active_fault_records = (
        ActiveFault("safety:ESTOP", "critical", origin="system"),
    )
    sink.active_faults = ("critical:safety:ESTOP",)
    r_crit = ctrl_crit.tick(
        4.45,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints=home_joints,
        observe_fn=sink.observe,
        ttl_s=0.15,
    )
    assert r_crit.outcome is not None and r_crit.outcome.kind == "cancelled"
    assert "safety:ESTOP" in r_crit.outcome.reason
    assert ctrl_crit.status_label == "aborted"


def test_stator_servo_observe_preserves_fault_severity_for_homing(
    tmp_path: Path,
) -> None:
    """Real StatorServer -> StatorServo.observe() preserves ActiveFault severity records."""
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")
    with server.serve_in_background("127.0.0.1:0") as host:
        with RobotClient(host, client_id="fault_injector", acquire_lease=False) as cli:
            cli.faults.trigger(
                Fault(
                    fault_id=FaultId("sharpa", "0x0907", "left"),
                    origin="service",
                    severity="warn",
                    title="Sharpa warn",
                    ttl_s=30.0,
                )
            )
            sink = StatorControlSink(target=host, client_id="teleop_obs")
            sink.connect()
            try:
                obs = sink.observe(("left_arm",), ("left_hand",))
                assert obs.active_faults == ("warn:sharpa:0x0907:left",)
                assert len(obs.active_fault_records) == 1
                assert obs.active_fault_records[0].severity == "warn"
                assert obs.blocking_faults() == ()

                cli.faults.trigger(
                    Fault(
                        fault_id=FaultId("arm_left", "OVERCURRENT"),
                        origin="service",
                        severity="error",
                        title="Arm overcurrent",
                        ttl_s=30.0,
                    )
                )
                obs2 = sink.observe(("left_arm",), ("left_hand",))
                assert obs2.blocking_faults() == ("error:arm_left:OVERCURRENT",)
            finally:
                sink.close()


# ---------------------------------------------------------------------------
# 4. Bug #1 (MarkEvent on attached runs) & C1 (Multi-Spoke HANDOFF + release)
# ---------------------------------------------------------------------------


def test_emit_marker_dispatches_on_externally_attached_run_without_recording_lease() -> (
    None
):
    """Bug #1 unit test: RecordingCoordinator.emit_marker() emits on _attached_run_id using body lease."""
    sink = _FakeSinkForS3()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                stream_sidecar=False,
                sidecar_in_run_dir=False,
            )
        ),
        sink,
    )
    session.start()
    try:
        session.attach_sidecar("ext_hmi_run_77")
        assert session.recording_active is False
        assert session.attached_run_id == "ext_hmi_run_77"

        session._emit_recording_marker(
            "clutch_paused", {"side": "right", "source": "grip"}
        )
        assert session._recording.flush_markers(timeout_s=2.0)

        assert len(sink.marks) == 1
        assert sink.marks[0]["kind"] == "clutch_paused"
        assert sink.marks[0]["expected_run_id"] == "ext_hmi_run_77"
        assert sink.marks[0]["payload"] == {"side": "right", "source": "grip"}
    finally:
        session.close()


def test_attached_run_emits_mark_event_with_body_lease_and_handoff_lifecycle(
    tmp_path: Path,
) -> None:
    """Real StatorServer: attached run MarkEvent via 'body' lease + multi-spoke HANDOFF & release."""
    acq_root = tmp_path / "runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    with server.serve_in_background("127.0.0.1:0") as host:
        with RobotClient(host, client_id="hmi_kiosk", acquire_lease=False) as hmi:
            has_s1 = (
                "task_description"
                in inspect.signature(hmi.acquisition.start).parameters
            )

            # --- Part A: HMI starts run holding 'recording', teleop emits MarkEvent via 'body' lease ---
            hmi_rec = hmi.acquire_lease(resource="recording", mode="exclusive")
            start_kw: dict[str, Any] = {
                "run_id": "hmi_run_001",
                "collection_mode": "teleop",
                "task_id": "pick_cube",
                "task": "Pick the red cube into the tray",
            }
            if has_s1:
                start_kw["task_description"] = "Pick the red cube into the tray"
            hmi.acquisition.start(**start_kw)

            sink = StatorControlSink(target=host, client_id="teleop_spoke")
            session = TeleopSession(
                TIANJI_SHARPA_PROFILE,
                SessionConfig(
                    target=host,
                    client_id="teleop_spoke",
                    recording=RecordingConfig(enabled=False, stream_sidecar=True),
                ),
                sink,
            )
            session.start()
            try:
                # Wait for auto-follow AcquisitionWatcher to attach to hmi_run_001
                assert _wait_until(lambda: session.attached_run_id == "hmi_run_001")
                assert session.recording_active is False

                # Emit markers while externally attached (Bug #1: must NOT be dropped!)
                session._emit_recording_marker(
                    "clutch_engaged", {"side": "left", "source": "pedal"}
                )
                session._emit_recording_marker(
                    "clutch_paused", {"side": "left", "source": "pedal"}
                )
                assert session._recording.flush_markers(timeout_s=2.0)

                if has_s1:
                    marker_failures = [
                        e
                        for e in session.snapshot().events
                        if e.source == "recorder"
                        and "Marker " in e.message
                        and "failed" in e.message
                    ]
                    assert marker_failures == []

                # Operator presses Pico Y (episode_discard) -> stops HMI-started run via HANDOFF and releases 'recording'
                session._recording.enqueue_stop_episode(
                    outcome="discard", outcome_reason="pico_y_discard"
                )
                assert session.flush_recording_ops(timeout_s=3.0)
                assert session.attached_run_id is None

                # Verify 'recording' lease was cleanly released after stopping!
                assert hmi.list_leases(resource="recording") == ()
                # Verify teleop's 'body' lease remained untouched
                assert sink.lease_error is None
                assert hmi.list_leases(resource="body")[0].client_id == "teleop_spoke"

                if has_s1:
                    events_file = acq_root / "hmi_run_001" / "events.jsonl"
                    if events_file.is_file():
                        kinds = [
                            json.loads(line)["kind"]
                            for line in events_file.read_text(
                                encoding="utf-8"
                            ).splitlines()
                            if line.strip()
                        ]
                        assert "clutch_engaged" in kinds
                        assert "clutch_paused" in kinds

                # --- Part B: HMI acquires 'recording' while IDLE -> teleop starts episode via HANDOFF + task_description ---
                hmi_idle_lease = hmi.acquire_lease(
                    resource="recording", mode="exclusive"
                )
                assert hmi_idle_lease.lease_epoch > hmi_rec.lease_epoch

                # Teleop starts episode -> hands off idle 'recording' lease cleanly
                res_start = session.start_episode(
                    run_id="teleop_run_002",
                    task_id="fold_towel",
                    task_description="Fold the blue towel neatly in half",
                )
                assert res_start["run_id"] == "teleop_run_002"
                assert res_start["recording"] is True
                rec_leases = hmi.list_leases(resource="recording")
                assert len(rec_leases) == 1
                assert rec_leases[0].client_id == "teleop_spoke"

                # Stop episode -> releases 'recording' lease cleanly
                session.stop_episode(outcome="success")
                assert hmi.list_leases(resource="recording") == ()

                # --- Part C: Reverse handoff (teleop starts, HMI hands off 'recording' & stops) ---
                # Teleop's 'body' lease must stay healthy and sink.lease_error must remain None!
                session.start_episode(run_id="teleop_run_003")
                rec_lease_3 = hmi.list_leases(resource="recording")[0]
                assert rec_lease_3.client_id == "teleop_spoke"
                hmi.acquire_lease(
                    resource="recording",
                    mode="handoff",
                    expected_epoch=rec_lease_3.lease_epoch,
                )
                hmi.acquisition.stop(
                    expected_run_id="teleop_run_003", outcome="success"
                )
                hmi.release_lease(resource="recording")
                assert sink.lease_error is None
                assert hmi.list_leases(resource="body")[0].client_id == "teleop_spoke"
            finally:
                session.close()


# ---------------------------------------------------------------------------
# 5. Headless GET /v1/tasks/active fetch (UDS + HTTP) & CLI fallback
# ---------------------------------------------------------------------------


class _MockSupervisorHTTPHandler(http.server.BaseHTTPRequestHandler):
    payload: dict[str, Any] | None = None
    status_code: int = 200
    requests_seen: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_GET(self) -> None:
        self.requests_seen.append(self.path)
        if self.path != "/v1/tasks/active":
            self.send_response(404)
            self.end_headers()
            return
        if self.status_code != 200 or self.payload is None:
            self.send_response(self.status_code)
            self.end_headers()
            return
        raw = json.dumps(self.payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _UnixSupervisorServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def test_supervisor_active_task_fetch_over_uds_http_and_fallback(
    tmp_path: Path,
) -> None:
    # 1. UDS fetch
    sock_path = tmp_path / "supervisor.sock"
    _MockSupervisorHTTPHandler.status_code = 200
    _MockSupervisorHTTPHandler.requests_seen = []
    _MockSupervisorHTTPHandler.payload = {
        "task_id": "sort_blocks_v2",
        "task_description": "Sort wooden blocks by color into bins",
        "scene_id": "tabletop_station_a",
        "assignment_id": "assign-2026-12-15-01",
    }
    uds_srv = _UnixSupervisorServer(str(sock_path), _MockSupervisorHTTPHandler)
    uds_thread = threading.Thread(target=uds_srv.serve_forever, daemon=True)
    uds_thread.start()
    try:
        fetched = fetch_active_task(supervisor_socket=sock_path, timeout_s=2.0)
        assert fetched == ActiveTask(
            task_id="sort_blocks_v2",
            task_description="Sort wooden blocks by color into bins",
            scene_id="tabletop_station_a",
            assignment_id="assign-2026-12-15-01",
        )
    finally:
        uds_srv.shutdown()
        uds_srv.server_close()
        uds_thread.join(timeout=2.0)

    # 2. HTTP URL fetch wired into RecordingCoordinator -> StartAcquisition
    tcp_srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _MockSupervisorHTTPHandler
    )
    host, port = tcp_srv.server_address[:2]
    tcp_thread = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
    tcp_thread.start()
    try:
        sink = _FakeSinkForS3()
        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(
                recording=RecordingConfig(
                    enabled=False,
                    stream_sidecar=False,
                    sidecar_in_run_dir=False,
                    task="cli_fallback_task",
                    task_id="cli_fallback_id",
                    supervisor_url=f"http://{host}:{port}",
                )
            ),
            sink,
        )
        session.start()
        try:
            session.start_episode(run_id="ep_sup_01")
            assert len(sink.start_recording_calls) == 1
            call = sink.start_recording_calls[0]
            assert call["task_id"] == "sort_blocks_v2"
            assert call["task_description"] == "Sort wooden blocks by color into bins"
            assert call["task"] == "Sort wooden blocks by color into bins"
            assert call["scene_id"] == "tabletop_station_a"
            assert call["assignment_id"] == "assign-2026-12-15-01"
            session.stop_episode(outcome="success")
        finally:
            session.close()
    finally:
        tcp_srv.shutdown()
        tcp_srv.server_close()
        tcp_thread.join(timeout=2.0)

    # 3. Graceful fallback to CLI --task / --task-id when supervisor is unreachable
    sink_fb = _FakeSinkForS3()
    session_fb = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                stream_sidecar=False,
                sidecar_in_run_dir=False,
                task="cli_fallback_prompt",
                task_id="cli_fallback_slug",
                supervisor_socket=tmp_path / "missing_supervisor.sock",
                supervisor_timeout_s=0.2,
            )
        ),
        sink_fb,
    )
    session_fb.start()
    try:
        session_fb.start_episode(run_id="ep_fb_01")
        call_fb = sink_fb.start_recording_calls[0]
        assert call_fb["task_id"] == "cli_fallback_slug"
        assert call_fb["task_description"] == "cli_fallback_prompt"
        assert call_fb["task"] == "cli_fallback_prompt"
        session_fb.stop_episode(outcome="success")
    finally:
        session_fb.close()

    # 4. CLI parser exposes --supervisor-url, --supervisor-socket, --task-description
    parser = build_parser()
    ns = parser.parse_args(
        [
            "run",
            "--supervisor-url",
            "https://127.0.0.1:8443",
            "--supervisor-socket",
            "/run/litchi/supervisor.sock",
            "--task-description",
            "Pick and place widget",
        ]
    )
    assert ns.supervisor_url == "https://127.0.0.1:8443"
    assert ns.supervisor_socket == Path("/run/litchi/supervisor.sock")
    assert ns.task_description == "Pick and place widget"


# ---------------------------------------------------------------------------
# 6. Extended GET /v1/session/status (homing_state, clutch_engaged, last_event)
# ---------------------------------------------------------------------------


def _assert_rfc3339(value: Any) -> None:
    assert isinstance(value, str) and value.endswith("Z")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None


def _assert_last_event_wire_shape(event: Any) -> dict[str, Any]:
    assert isinstance(event, dict)
    assert set(event.keys()) == {"seq", "code", "message", "params", "at"}
    assert isinstance(event["seq"], int) and not isinstance(event["seq"], bool)
    assert event["seq"] >= 1
    assert isinstance(event["code"], str) and event["code"]
    assert isinstance(event["message"], str)
    assert isinstance(event["params"], dict)
    _assert_rfc3339(event["at"])
    return event


def test_control_bridge_status_exposes_homing_clutch_and_last_event(
    tmp_path: Path,
) -> None:
    sock_path = tmp_path / "teleop.sock"
    sink = _FakeSinkForS3()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            start_clutched=True,
            home_joints={"left_arm": (0.0,) * 7, "right_arm": (0.0,) * 7},
            home_hold_s=0.1,
            home_max_speed_rad_s=1.0,
            control_socket=sock_path,
            recording=RecordingConfig(enabled=False, stream_sidecar=False),
        ),
        sink,
    )
    session.start()
    try:
        # Initial idle state
        code, st0 = _unix_get_json(sock_path, "/v1/session/status")
        assert code == 200
        assert st0["schema_version"] == SESSION_CONTROL_SCHEMA_VERSION
        assert st0["homing_state"] == "idle"
        assert st0["clutch_engaged"] == {"left": False, "right": False}
        ev0 = _assert_last_event_wire_shape(st0["last_event"])

        # Engage left clutch only -> clutch_engaged reflects per-side state
        session._handle_trigger(
            TriggerEvent(kind="left_clutch_toggle", stamp_s=1.0, source="pedal"),
            tick_s=1.0,
        )
        code, st_clutch = _unix_get_json(sock_path, "/v1/session/status")
        assert code == 200
        assert st_clutch["clutch_engaged"] == {"left": True, "right": False}
        ev_clutch = _assert_last_event_wire_shape(st_clutch["last_event"])
        assert ev_clutch["seq"] >= ev0["seq"]

        # Start Hold-to-Home: arming -> moving -> homed -> idle on release
        session._handle_trigger(
            TriggerEvent(kind="home_hold", stamp_s=2.0, source="pico"),
            tick_s=2.0,
        )
        assert (
            _unix_get_json(sock_path, "/v1/session/status")[1]["homing_state"]
            == "arming"
        )

        session.step(now_s=2.15)
        st_moving = _unix_get_json(sock_path, "/v1/session/status")[1]
        assert st_moving["homing_state"] == "moving"
        assert st_moving["clutch_engaged"] == {"left": False, "right": False}
        ev_moving = _assert_last_event_wire_shape(st_moving["last_event"])
        assert ev_moving["code"] == "HOMING_STARTED"
        assert ev_moving["seq"] > ev_clutch["seq"]

        session.step(now_s=3.50)
        st_homed = _unix_get_json(sock_path, "/v1/session/status")[1]
        assert st_homed["homing_state"] == "homed"
        ev_homed = _assert_last_event_wire_shape(st_homed["last_event"])
        assert ev_homed["code"] == "HOMING_COMPLETED"
        assert ev_homed["seq"] > ev_moving["seq"]

        session._handle_trigger(
            TriggerEvent(kind="home_release", stamp_s=3.60, source="pico"),
            tick_s=3.60,
        )
        assert (
            _unix_get_json(sock_path, "/v1/session/status")[1]["homing_state"] == "idle"
        )

        # Abort mid-move -> homing_state == "aborted"
        sink.arm_joints = {"left_arm": (0.3,) * 7, "right_arm": (-0.3,) * 7}
        session._handle_trigger(
            TriggerEvent(kind="home_hold", stamp_s=4.0, source="pico"),
            tick_s=4.0,
        )
        session.step(now_s=4.15)
        assert (
            _unix_get_json(sock_path, "/v1/session/status")[1]["homing_state"]
            == "moving"
        )
        session._handle_trigger(
            TriggerEvent(kind="home_release", stamp_s=4.20, source="pico"),
            tick_s=4.20,
        )
        st_abort = _unix_get_json(sock_path, "/v1/session/status")[1]
        assert st_abort["homing_state"] == "aborted"
        ev_abort = _assert_last_event_wire_shape(st_abort["last_event"])
        assert ev_abort["code"] == "HOMING_ABORTED"
        assert ev_abort["seq"] > ev_homed["seq"]
    finally:
        session.close()


def test_control_bridge_null_last_event_when_no_events_recorded() -> None:
    """Verify control_bridge serializes last_event=None cleanly when no events exist yet."""

    class _EmptyTarget:
        def control_status(self) -> dict[str, Any]:
            return {
                "ok": True,
                "held": False,
                "motion_stopped": True,
                "recording_active": False,
                "active_run_id": None,
                "active_episode_uuid": None,
                "updated_at": "2026-12-15T08:00:00Z",
                "homing_state": "idle",
                "clutch_engaged": {"left": False, "right": False},
                "last_event": None,
            }

        def request_hold(self, **_: Any) -> dict[str, Any]:
            return {"ok": True, "held": True, "motion_stopped": True}

        def request_resume(self, **_: Any) -> dict[str, Any]:
            return {"ok": True, "held": False}

    with SessionControlBridge(_EmptyTarget(), tcp_address=("127.0.0.1", 0)) as bridge:
        addr = bridge.tcp_address
        assert addr is not None
        conn = http.client.HTTPConnection(addr[0], addr[1], timeout=5.0)
        try:
            conn.request("GET", "/v1/session/status")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()
        assert resp.status == 200
        assert body["homing_state"] == "idle"
        assert body["clutch_engaged"] == {"left": False, "right": False}
        assert body["last_event"] is None


def test_session_telemetry_last_event_monotonic_seq_params_and_rfc3339() -> None:
    """SessionTelemetry assigns monotonic seq >= 1 past ring wrap and emits canonical RFC 3339 wire shape."""
    telemetry = SessionTelemetry(SessionStats())
    assert telemetry.last_event_dict() is None

    for idx in range(52):
        telemetry.record_event(
            "INFO",
            "session",
            f"event {idx}",
            code="TEST_EVENT",
            params={"idx": idx},
        )
    ev52 = _assert_last_event_wire_shape(telemetry.last_event_dict())
    assert ev52["seq"] == 52
    assert ev52["code"] == "TEST_EVENT"
    assert ev52["message"] == "event 51"
    assert ev52["params"] == {"idx": 51}

    # record_event_entry advances seq monotonically and preserves exact RFC 3339 timestamp & params
    exact_ns = 1_797_321_600_123_456_789  # 2026-12-15T08:00:00.123456Z
    telemetry.record_event_entry(
        EventEntry(
            timestamp_s=exact_ns * 1e-9,
            level="WARN",
            source="pico",
            message="left tracking lost",
            code="PICO_TRACKING_LOST",
            timestamp_ns=exact_ns,
            params={"side": "left"},
        )
    )
    ev53 = _assert_last_event_wire_shape(telemetry.last_event_dict())
    assert ev53 == {
        "seq": 53,
        "code": "PICO_TRACKING_LOST",
        "message": "left tracking lost",
        "params": {"side": "left"},
        "at": "2026-12-15T08:00:00.123456Z",
    }


def test_derive_input_faults_ignores_non_pico_non_manus_devices() -> None:
    """Pure function sanity: synthetic/gello devices do not trigger Pico/Manus fault codes."""
    arm_diag = {
        "left": InputHealth("gello", "left", True, 0.0, None, True, 0, 0),
    }
    hand_diag = {
        "left": InputHealth("synthetic", "left", True, 0.0, None, True, 0, 0),
    }
    assert derive_input_faults(arm_diag, hand_diag) == {}
