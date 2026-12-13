from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from stator.client.servo import ServoStats
from stator.core.tracing import current_trace_id
from stator_teleop.core import (
    FRANKA_WUJI_PROFILE,
    MANUS_25_KEYPOINT_NAMES,
    TIANJI_SHARPA_PROFILE,
    WUJI_UNPREFIXED_JOINTS,
    ArmInputSample,
    ArmJointSample,
    ArmMappingConfig,
    ArmSide,
    HandInputSample,
    InputHealth,
    JointArmMappingConfig,
    OneEuroConfig,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    ServoTelemetry,
    SessionConfig,
    SessionSnapshot,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.inputs.background import BackgroundPoller
from stator_teleop.inputs.gello import (
    ADDR_PRESENT_POSITION,
    LEN_PRESENT_POSITION,
    DynamixelSdkBus,
    GelloArmInput,
    franka7_gello_config,
)
from stator_teleop.inputs.manus import ManusHandInput
from stator_teleop.inputs.triggers import ScriptedTriggerSource
from stator_teleop.mapping import IncrementalArmMapper, JointArmMapper
from stator_teleop.session import TeleopSession
from stator_teleop.sink import StatorControlSink


def _wait_until(
    predicate: Any, *, timeout_s: float = 1.5, step_s: float = 0.005
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


class TestMapperWhiteBoxTelemetry:
    def test_joint_mapper_relative_tracks_delta_limit_and_slew_clamps(self) -> None:
        cfg = JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=100.0, beta=0.0, d_cutoff=100.0),
            max_relative_delta_rad=(0.2, 0.2),
            max_target_velocity_rad_s=0.5,
        )
        mapper = JointArmMapper(cfg, dof=2, joint_limits=((-0.15, 0.15), (-0.15, 0.15)))
        mapper.begin_align()

        q0 = mapper.step(
            ArmJointSample("left", (0.0, 0.0), True, 1.0),
            robot_joints=(0.0, 0.0),
            now_s=1.0,
        )
        assert q0 == pytest.approx((0.0, 0.0))
        assert mapper.state == "engaged"
        assert mapper.last_target_positions == q0
        assert mapper.last_delta_max_rad == pytest.approx(0.0)
        assert not mapper.delta_clamped
        assert not mapper.clamped_limits
        assert not mapper.slew_clamped

        # Command a large leader step that trips delta clamp (0.2), joint limit (0.15),
        # and velocity slew (0.5 * 0.1 = 0.05).
        q1 = mapper.step(
            ArmJointSample("left", (0.5, 0.0), True, 1.1),
            robot_joints=(0.0, 0.0),
            now_s=1.1,
        )
        assert q1 is not None
        assert mapper.delta_clamped is True
        assert mapper.clamped_limits is True
        assert mapper.slew_clamped is True
        assert mapper.last_delta_max_rad == pytest.approx(0.2)
        assert mapper.last_target_positions == q1

        mapper.set_clutched()
        assert mapper.last_target_positions == ()
        assert mapper.last_delta_max_rad is None
        assert mapper.delta_clamped is False
        assert mapper.clamped_limits is False
        assert mapper.slew_clamped is False

    def test_joint_mapper_absolute_tracks_align_slew_and_limits(self) -> None:
        cfg = JointArmMappingConfig(
            mode="absolute",
            start_align_tol_rad=0.05,
            slew_rate_rad_s=1.0,
            one_euro=OneEuroConfig(min_cutoff=100.0, beta=0.0, d_cutoff=100.0),
        )
        mapper = JointArmMapper(cfg, dof=2, joint_limits=((-1.0, 1.0), (-1.0, 1.0)))
        mapper.begin_align()

        first = mapper.step(
            ArmJointSample("left", (1.5, 0.0), True, 1.0),
            robot_joints=(0.0, 0.0),
            now_s=1.0,
        )
        assert first == pytest.approx((0.0, 0.0))
        assert mapper.state == "aligning"
        assert mapper.last_align_error_rad == pytest.approx(1.5)

        second = mapper.step(
            ArmJointSample("left", (1.5, 0.0), True, 1.1),
            robot_joints=(0.0, 0.0),
            now_s=1.1,
        )
        assert second == pytest.approx((0.1, 0.0))
        assert mapper.clamped_limits is True
        assert mapper.slew_clamped is True
        assert mapper.last_target_positions == second

    def test_incremental_mapper_exposes_anchor_and_deltas(self) -> None:
        mapper = IncrementalArmMapper(
            ArmMappingConfig(
                operator_frame="torso",
                position_scale=1.0,
                one_euro=OneEuroConfig(min_cutoff=100.0, beta=0.0, d_cutoff=100.0),
            ),
            base_frame="base",
        )
        assert mapper.is_anchored is False
        assert mapper.last_target_pose is None
        assert mapper.last_align_error_rad is None

        mapper.begin_align()
        op0 = Pose("torso", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        rob0 = Pose("base", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0)
        p0 = mapper.step(ArmInputSample("left", op0, True, 1.0), rob0, now_s=1.0)
        assert p0 is not None
        assert mapper.is_anchored is True
        assert mapper.last_align_error_rad == pytest.approx(0.0)
        assert mapper.last_target_pose == p0

        op1 = Pose("torso", 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        p1 = mapper.step(ArmInputSample("left", op1, True, 1.1), rob0, now_s=1.1)
        assert p1 is not None
        assert mapper.last_delta_pos_m is not None and mapper.last_delta_pos_m > 0.0
        assert mapper.last_delta_rot_rad == pytest.approx(0.0, abs=1e-6)

        mapper.set_clutched()
        assert mapper.is_anchored is False
        assert mapper.last_target_pose is None


class TestBackgroundPollerHealth:
    def test_health_tracks_hz_errors_recovery_and_staleness(self) -> None:
        clock = {"t": 100.0}
        state = {"step": 0, "fail": False, "none_mode": False}
        lock = threading.Lock()

        def clock_fn() -> float:
            with lock:
                return clock["t"]

        def read_fn() -> int | None:
            with lock:
                if state["fail"]:
                    raise RuntimeError("serial timeout")
                if state["none_mode"]:
                    return None
                state["step"] += 1
                clock["t"] += 0.01  # 100 Hz synthetic stamps
                return state["step"]

        poller: BackgroundPoller[int] = BackgroundPoller(
            read_fn,
            name="health-test",
            interval_s=0.001,
            clock_fn=clock_fn,
        )
        initial = poller.health("gello", "left", stale_timeout_s=0.25)
        assert initial.alive is False
        assert initial.stale is True
        assert initial.hz == 0.0
        assert initial.sample_age_s is None

        poller.start()
        try:
            assert _wait_until(lambda: poller.read_count >= 10)
            healthy = poller.health("gello", "left", stale_timeout_s=0.25)
            assert healthy.alive is True
            assert healthy.stale is False
            assert healthy.hz == pytest.approx(100.0, rel=0.05)
            assert healthy.read_count >= 10
            assert healthy.error_count == 0
            assert healthy.last_error is None

            # Trigger an error, then recover: snapshot error clears, health remembers last_error + count
            with lock:
                state["fail"] = True
            assert _wait_until(lambda: poller.error_count >= 1)
            prev_reads = poller.read_count
            with lock:
                state["fail"] = False
            assert _wait_until(
                lambda: poller.read_count > prev_reads and poller.snapshot()[2] is None
            )
            recovered = poller.health("gello", "left", stale_timeout_s=0.25)
            assert recovered.error_count >= 1
            assert recovered.last_error == "serial timeout"
            assert poller.snapshot()[2] is None

            # Advance clock while reader returns None -> stale & null_read_count > 0
            with lock:
                state["none_mode"] = True
            assert _wait_until(lambda: poller.null_read_count >= 1)
            with lock:
                clock["t"] += 1.0
            stale_health = poller.health("gello", "left", stale_timeout_s=0.25)
            assert stale_health.stale is True
            assert stale_health.hz == 0.0
            assert stale_health.sample_age_s is not None
            assert stale_health.sample_age_s >= 0.99
        finally:
            poller.stop()


class TestInputDiagnostics:
    def test_gello_diagnostics_reports_glitches_drops_and_comm_errors(self) -> None:
        cfg = franka7_gello_config(
            side="left",
            port="/dev/null",
            stale_timeout_s=0.5,
            max_joint_jump_rad=0.2,
            disable_torque_on_start=False,
        )

        class _FakeBus:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._calls = 0
                self.comm_error_count = 0
                self.last_comm_error: str | None = None

            def disable_torque(self, _ids: Sequence[int]) -> None:
                pass

            def read_raw_radians(self) -> tuple[float, ...] | None:
                with self._lock:
                    self._calls += 1
                    n = self._calls
                if n == 1:
                    return (0.0,) * 7
                if n == 2:
                    # Glitch jump (> 0.2 rad)
                    return (1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if n == 3:
                    # Wrong length -> dropped_count
                    return (0.0, 0.0)
                if n == 4:
                    self.comm_error_count += 1
                    self.last_comm_error = "comm_result=-3001"
                    return None
                return (0.01,) * 7

            def close(self, *, cancel: bool = False) -> None:
                del cancel

        bus = _FakeBus()
        gello = GelloArmInput(
            arms=(cfg,),
            bus_factory=lambda _c: bus,
            poll_interval_s=0.002,
        )
        # Pre-start diagnostics
        pre = gello.diagnostics()
        assert pre["left"].alive is False
        assert pre["left"].stale is True

        gello.start()
        try:
            assert _wait_until(
                lambda: (
                    gello.diagnostics()["left"].read_count >= 5
                    and gello.diagnostics()["left"].glitch_count >= 1
                    and gello.diagnostics()["left"].dropped_count >= 1
                    and gello.diagnostics()["left"].error_count >= 1
                )
            )
            diag = gello.diagnostics()["left"]
            assert diag.device == "gello"
            assert diag.side == "left"
            assert diag.alive is True
            assert diag.stale is False
            assert diag.glitch_count == 1
            assert diag.dropped_count == 1
            assert diag.error_count == 1
            assert diag.last_error == "comm_result=-3001"
        finally:
            gello.close()

    def test_dynamixel_sdk_bus_counts_comm_errors(self) -> None:
        cfg = franka7_gello_config(side="left", port="/dev/null")

        class _FakeSyncRead:
            def __init__(self, *_args: Any) -> None:
                self._call = 0

            def addParam(self, _id: int) -> bool:
                return True

            def clearParam(self) -> None:
                pass

            def txRxPacket(self) -> int:
                self._call += 1
                return -3001 if self._call == 1 else 0

            def isAvailable(self, dxl_id: int, _addr: int, _len: int) -> bool:
                return not (self._call == 2 and dxl_id == 1)

            def getData(self, _id: int, _addr: int, _len: int) -> int:
                return 0

        class _FakeDxl:
            COMM_SUCCESS = 0
            GroupSyncRead = _FakeSyncRead

        bus = DynamixelSdkBus(
            cfg,
            _FakeDxl(),
            port_handler=object(),
            packet_handler=object(),
            owns_port=False,
        )
        assert ADDR_PRESENT_POSITION == 132 and LEN_PRESENT_POSITION == 4
        assert bus.read_raw_radians() is None
        assert bus.comm_error_count == 1
        assert bus.last_comm_error == "comm_result=-3001"

        assert bus.read_raw_radians() is None
        assert bus.comm_error_count == 2
        assert bus.last_comm_error == "servo 1 data unavailable"

        ok = bus.read_raw_radians()
        assert ok is not None and len(ok) == 7
        assert bus.comm_error_count == 2

    def test_manus_diagnostics_tracks_per_side_drops_and_hz(self) -> None:
        @dataclass(frozen=True)
        class _KP:
            position: tuple[float, float, float]

        @dataclass(frozen=True)
        class _Frame:
            side: str
            keypoints: tuple[_KP, ...]
            timestamp_s: float
            sequence: int

        def _valid_frame(side: str, seq: int) -> _Frame:
            return _Frame(
                side=side,
                keypoints=tuple(
                    _KP((0.01 * i, 0.0, 0.0))
                    for i in range(len(MANUS_25_KEYPOINT_NAMES))
                ),
                timestamp_s=10.0 + 0.01 * seq,
                sequence=seq,
            )

        clock = {"t": 1.0}
        frames_left = [
            _Frame("left", (_KP((0.0, 0.0, 0.0)),), 10.0, 1),  # invalid keypoint count
            _valid_frame("right", 2),  # mismatched side
            _valid_frame("left", 3),
            _valid_frame("left", 4),
            _valid_frame("left", 5),
        ]

        class _Glove:
            def __init__(self) -> None:
                self._idx = 0

            def connect(self) -> None:
                pass

            def disconnect(self) -> None:
                pass

            def read_frame(self, side: str, timeout_s: float = 0.0) -> Any:
                if side != "left":
                    return None
                if self._idx >= len(frames_left):
                    return None
                item = frames_left[self._idx]
                self._idx += 1
                clock["t"] += 0.01
                return item

        adapter = ManusHandInput(
            sides=("left", "right"),
            stale_timeout_s=0.5,
            glove_factory=lambda _s: _Glove(),
            background=False,
            clock_fn=lambda: clock["t"],
        )
        adapter.start()
        try:
            for i in range(5):
                adapter.poll(1.0 + i * 0.01)
            diag = adapter.diagnostics()
            assert diag["left"].device == "manus"
            assert diag["left"].dropped_count == 2
            assert diag["left"].read_count == 3
            assert diag["left"].stale is False
            assert diag["left"].hz == pytest.approx(100.0, rel=0.05)
            assert diag["right"].read_count == 0
            assert diag["right"].stale is True
        finally:
            adapter.close()


class TestSinkServoStats:
    def test_servo_stats_reads_servo_session_and_error_counters(self) -> None:
        class _FakeServo:
            def __init__(self, *, fail_send: bool = False) -> None:
                self._fail_send = fail_send
                self.stats = ServoStats(
                    frames_sent=42,
                    accepted_count=40,
                    rejected_count=2,
                    avg_rtt_ms=1.5,
                    p99_rtt_ms=4.2,
                    max_rtt_ms=6.1,
                    last_rtt_ms=1.2,
                    max_gap_ms=18.5,
                    last_error_code="deadline_exceeded",
                )

            def __enter__(self) -> _FakeServo:
                return self

            def send(self, _cmd: Any) -> None:
                if self._fail_send:
                    raise RuntimeError("send boom")

            def close(self, *, cancel: bool = False) -> None:
                del cancel

        class _FakeClient:
            def __init__(self) -> None:
                self.fail_observe = False
                self.servo = _FakeServo()

            def __call__(self, **_kw: Any) -> _FakeClient:
                return self

            def describe(self) -> None:
                pass

            def acquire_lease(self, **_kw: Any) -> Any:
                return type("Lease", (), {"lease_epoch": 3})()

            def release_lease(self) -> None:
                pass

            def observe(self, **_kw: Any) -> Any:
                if self.fail_observe:
                    raise RuntimeError("observe boom")
                raise AssertionError("not expected")

            def servo_session(self, **_kw: Any) -> _FakeServo:
                return self.servo

            def close(self, *, cancel: bool = False) -> None:
                del cancel

        fake_client = _FakeClient()
        sink = StatorControlSink("localhost:50051", client_factory=fake_client)
        assert sink.servo_stats() is None

        sink.connect()
        sink.start_servo(["left_arm"], ttl_s=0.15)
        st = sink.servo_stats()
        assert isinstance(st, ServoTelemetry)
        assert st.frames_sent == 42
        assert st.accepted_count == 40
        assert st.rejected_count == 2
        assert st.avg_rtt_ms == pytest.approx(1.5)
        assert st.p99_rtt_ms == pytest.approx(4.2)
        assert st.max_rtt_ms == pytest.approx(6.1)
        assert st.last_rtt_ms == pytest.approx(1.2)
        assert st.max_gap_ms == pytest.approx(18.5)
        assert st.last_error_code == "deadline_exceeded"
        assert st.observe_errors == 0
        assert st.send_errors == 0

        fake_client.fail_observe = True
        with pytest.raises(RuntimeError, match="observe boom"):
            sink.observe(["left_arm"], [])

        fake_client.servo._fail_send = True
        with pytest.raises(RuntimeError, match="send boom"):
            sink.send_servo(TeleopCommand(arm_joints={"left_arm": (0.0,) * 7}))

        st_after = sink.servo_stats()
        assert st_after is not None
        assert st_after.observe_errors == 1
        assert st_after.send_errors == 1
        sink.close()


class _ObsFakeSink:
    def __init__(self) -> None:
        self.trace_ids_seen: list[str] = []
        self.recording_starts: list[dict[str, Any]] = []
        self.servo = ServoTelemetry(
            frames_sent=5,
            accepted_count=5,
            rejected_count=0,
            avg_rtt_ms=1.1,
            p99_rtt_ms=2.0,
            max_rtt_ms=2.5,
            last_rtt_ms=1.0,
            max_gap_ms=16.7,
        )

    def connect(self) -> None:
        self.trace_ids_seen.append(current_trace_id())

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {"ok": True}

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: str = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource, mode, stop_on_takeover
        return 7

    def release_lease(self, *, resource: str = "body") -> None:
        del resource

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={
                g: Pose("torso", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0) for g in arm_groups
            },
            arm_joints={g: (0.0,) * 7 for g in arm_groups},
            hand_positions={},
            stamp_s=1.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        pass

    def send_servo(self, command: TeleopCommand) -> None:
        self.trace_ids_seen.append(current_trace_id())

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        pass

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del collection_mode, tags, traceparent, _extra
        self.recording_starts.append(
            {"run_id": run_id, "metadata": dict(metadata or {})}
        )
        return {"run_id": run_id or "run_001"}

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del kind, payload, expected_run_id
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: str | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del outcome_reason, tags_update, metadata_update, expected_run_id, _extra
        return {"outcome": outcome}

    def servo_stats(self) -> ServoTelemetry:
        return self.servo

    def close(self) -> None:
        pass


class _ObsFakeJointArmInput:
    @property
    def name(self) -> str:
        return "fake_gello"

    def start(self) -> None:
        pass

    def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
        return {
            "left": ArmJointSample("left", (0.05,) * 7, True, now_s),
            "right": ArmJointSample("right", (0.0,) * 7, True, now_s),
        }

    def diagnostics(self) -> dict[ArmSide, InputHealth]:
        return {
            "left": InputHealth(
                device="gello",
                side="left",
                alive=True,
                hz=120.0,
                sample_age_s=0.004,
                stale=False,
                read_count=100,
                error_count=0,
                glitch_count=1,
            ),
            "right": InputHealth(
                device="gello",
                side="right",
                alive=True,
                hz=118.0,
                sample_age_s=0.005,
                stale=False,
                read_count=99,
                error_count=0,
            ),
        }

    def close(self) -> None:
        pass


class _ObsFakeHandInput:
    @property
    def name(self) -> str:
        return "fake_manus"

    def start(self) -> None:
        pass

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        return {
            "left": HandInputSample(
                side="left",
                joint_names=WUJI_UNPREFIXED_JOINTS,
                positions=tuple(0.02 * i for i in range(len(WUJI_UNPREFIXED_JOINTS))),
                stamp_s=now_s,
            )
        }

    def diagnostics(self) -> dict[ArmSide, InputHealth]:
        return {
            "left": InputHealth(
                device="manus",
                side="left",
                alive=True,
                hz=90.0,
                sample_age_s=0.008,
                stale=False,
                read_count=80,
                error_count=0,
                dropped_count=2,
            )
        }

    def close(self) -> None:
        pass


class TestSessionSnapshotAndTraceScope:
    def test_run_propagates_trace_scope_and_sidecar_metadata(
        self, tmp_path: Path
    ) -> None:
        sink = _ObsFakeSink()
        config = SessionConfig(
            target="10.0.0.5:50051",
            rate_hz=50.0,
            joint_arm_mapping=JointArmMappingConfig(mode="relative"),
            recording=RecordingConfig(
                enabled=True,
                run_id="ep_trace_01",
                sidecar_dir=tmp_path,
            ),
        )
        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            config,
            sink,
            arm_input=_ObsFakeJointArmInput(),
            hand_input=_ObsFakeHandInput(),
        )
        assert current_trace_id() == ""

        # Fake clock that triggers an overrun on tick 2
        clock_vals = iter([0.0, 0.0, 0.05, 0.05, 0.055, 0.055, 0.06])

        stats = session.run(
            max_ticks=3,
            sleep_fn=lambda _dt: None,
            clock_fn=lambda: next(clock_vals, 0.1),
        )

        # Scope cleared after run exits
        assert current_trace_id() == ""
        assert stats.trace_id.startswith("teleop-")
        assert len(sink.trace_ids_seen) >= 2
        assert all(tid == stats.trace_id for tid in sink.trace_ids_seen)

        # Trace ID stored in recorder metadata and sidecar JSONL header
        assert sink.recording_starts[0]["metadata"]["trace_id"] == stats.trace_id
        sidecar_path = tmp_path / "ep_trace_01.jsonl"
        header = json.loads(sidecar_path.read_text(encoding="utf-8").splitlines()[0])
        assert header["kind"] == "header"
        assert header["metadata"]["trace_id"] == stats.trace_id

        snap = session.snapshot()
        assert isinstance(snap, SessionSnapshot)
        assert snap.trace_id == stats.trace_id
        assert snap.loop.overrun_count >= 1
        assert snap.loop.ticks == 3
        assert snap.loop.commands_sent == 3

    def test_snapshot_contains_full_whitebox_telemetry_and_is_thread_safe(self) -> None:
        sink = _ObsFakeSink()
        triggers = ScriptedTriggerSource(
            events=[(0.0, "episode_start", None, {"run_id": "ep_obs"})]
        )
        config = SessionConfig(
            target="127.0.0.1:50051",
            rate_hz=60.0,
            joint_arm_mapping=JointArmMappingConfig(mode="relative"),
        )
        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            config,
            sink,
            arm_input=_ObsFakeJointArmInput(),
            hand_input=_ObsFakeHandInput(),
            triggers=(triggers,),
        )
        session.start()
        try:
            errors: list[Exception] = []
            stop_reader = threading.Event()
            reader_started = threading.Event()
            observed_ticks: list[int] = []

            def _ui_reader() -> None:
                while not stop_reader.is_set():
                    try:
                        snap_inner = session.snapshot()
                        assert snap_inner.profile == FRANKA_WUJI_PROFILE.name
                        observed_ticks.append(snap_inner.loop.ticks)
                        reader_started.set()
                    except Exception as exc:  # pragma: no cover
                        errors.append(exc)
                        reader_started.set()
                        break

            reader = threading.Thread(target=_ui_reader, daemon=True)
            reader.start()
            assert reader_started.wait(timeout=1.0)
            for idx in range(20):
                session.step(1.0 + idx * 0.016)
            assert session.flush_recording_ops(timeout_s=2.0)
            stop_reader.set()
            reader.join(timeout=1.0)
            assert not reader.is_alive()
            assert not errors
            assert len(observed_ticks) >= 2

            snap = session.snapshot()
            assert snap.profile == FRANKA_WUJI_PROFILE.name
            assert snap.target == "127.0.0.1:50051"
            assert snap.phase == "running"
            assert snap.lease_epoch == 7
            assert snap.recording_active is True
            assert snap.recording_run_id == "ep_obs"
            assert (
                snap.recording_elapsed_s is not None and snap.recording_elapsed_s >= 0.0
            )
            assert snap.episodes_started == 1
            assert snap.loop.ticks == 20
            assert snap.loop.commands_sent == 20
            assert snap.loop.step_ms_avg >= 0.0
            assert snap.loop.step_ms_max >= snap.loop.step_ms_avg

            assert snap.arms["left"].state == "engaged"
            assert snap.arms["left"].control_space == "joint"
            assert snap.arms["left"].mapping_mode == "relative"
            assert len(snap.arms["left"].target_joints) == 7
            assert snap.arms["left"].input_health is not None
            assert snap.arms["left"].input_health.hz == pytest.approx(120.0)
            assert snap.arms["left"].input_health.glitch_count == 1

            assert snap.hands["left"].active is True
            assert snap.hands["left"].clutched is False
            assert snap.hands["left"].dof == len(WUJI_UNPREFIXED_JOINTS)
            assert snap.hands["left"].min_rad == pytest.approx(0.0)
            assert snap.hands["left"].max_rad is not None
            assert snap.hands["left"].max_rad > 0.0
            assert snap.hands["left"].input_health is not None
            assert snap.hands["left"].input_health.dropped_count == 2

            assert snap.servo is not None
            assert snap.servo.frames_sent == 5
            assert snap.servo.accepted_count == 5

            assert len(snap.events) > 0
            assert any("ep_obs" in ev.message for ev in snap.events)
        finally:
            session.close()

    def test_snapshot_events_ring_buffer_is_bounded_and_cartesian_arm_works(
        self,
    ) -> None:
        sink = _ObsFakeSink()
        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(target="localhost:50051", rate_hz=60.0),
            sink,
        )
        session.start()
        try:
            for idx in range(70):
                session._handle_trigger(
                    TriggerEvent(
                        kind="mode_next", stamp_s=1.0 + idx * 0.01, source="test"
                    )
                )
            snap = session.snapshot()
            assert len(snap.events) == 50
            assert snap.arms["left"].control_space == "cartesian"
            assert snap.arms["left"].mapping_mode == "incremental"
        finally:
            session.close()

    def test_exit_stats_capture_loop_and_servo_telemetry_before_sink_close(
        self,
    ) -> None:
        class _ClosingClearsServoSink(_ObsFakeSink):
            def __init__(self) -> None:
                super().__init__()
                self.servo = ServoTelemetry(
                    frames_sent=12,
                    accepted_count=11,
                    rejected_count=1,
                    avg_rtt_ms=1.75,
                    p99_rtt_ms=3.4,
                    max_rtt_ms=4.1,
                    last_rtt_ms=1.5,
                    max_gap_ms=19.2,
                )
                self._closed = False

            def servo_stats(self) -> ServoTelemetry | None:
                return None if self._closed else self.servo

            def close(self) -> None:
                self._closed = True

        sink = _ClosingClearsServoSink()
        config = SessionConfig(
            target="127.0.0.1:50051",
            rate_hz=50.0,
            joint_arm_mapping=JointArmMappingConfig(mode="relative", one_euro=None),
        )
        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            config,
            sink,
            arm_input=_ObsFakeJointArmInput(),
            hand_input=_ObsFakeHandInput(),
        )

        # Fake clock that triggers at least one overrun
        clock_vals = iter([0.0, 0.0, 0.05, 0.05, 0.055, 0.055, 0.06, 0.06])
        stats = session.run(
            max_ticks=3,
            sleep_fn=lambda _dt: None,
            clock_fn=lambda: next(clock_vals, 0.1),
        )
        assert sink._closed is True

        payload = asdict(stats)
        assert payload["ticks"] == 3
        assert payload["actual_hz"] > 0.0
        assert payload["step_ms_avg"] >= 0.0
        assert payload["step_ms_max"] >= payload["step_ms_avg"]
        assert payload["overrun_count"] >= 1
        assert payload["servo_frames_sent"] == 12
        assert payload["servo_rejected"] == 1
        assert payload["servo_avg_rtt_ms"] == pytest.approx(1.75)
        assert payload["servo_p99_rtt_ms"] == pytest.approx(3.4)
        assert payload["servo_max_gap_ms"] == pytest.approx(19.2)

    def test_sidecar_records_arm_target_and_hand_target_alongside_inputs(
        self, tmp_path: Path
    ) -> None:
        sink = _ObsFakeSink()
        config = SessionConfig(
            target="127.0.0.1:50051",
            rate_hz=60.0,
            joint_arm_mapping=JointArmMappingConfig(mode="relative", one_euro=None),
            recording=RecordingConfig(
                enabled=True,
                run_id="ep_targets_01",
                sidecar_dir=tmp_path,
            ),
        )
        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            config,
            sink,
            arm_input=_ObsFakeJointArmInput(),
            hand_input=_ObsFakeHandInput(),
        )
        session.run(
            max_ticks=3,
            sleep_fn=lambda _dt: None,
        )

        sidecar_path = tmp_path / "ep_targets_01.jsonl"
        records = [
            json.loads(line)
            for line in sidecar_path.read_text(encoding="utf-8").splitlines()
        ]
        kinds = [r["kind"] for r in records]
        assert "arm_joint" in kinds
        assert "hand" in kinds
        assert "arm_target" in kinds
        assert "hand_target" in kinds

        arm_targets = [r for r in records if r["kind"] == "arm_target"]
        hand_targets = [r for r in records if r["kind"] == "hand_target"]
        assert any(
            r["group"] == "left_arm" and len(r["positions"]) == 7 for r in arm_targets
        )
        assert any(
            r["group"] == "left_hand"
            and len(r["positions"]) == len(WUJI_UNPREFIXED_JOINTS)
            for r in hand_targets
        )
