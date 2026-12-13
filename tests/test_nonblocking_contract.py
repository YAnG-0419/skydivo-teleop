from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from plumb import build_default_engine, load_config_into_engine
from plumb.testing import make_repo
import pytest

from stator_teleop.core import (
    MANUS_25_KEYPOINT_NAMES,
    ArmJointSample,
    ArmSide,
    HumanHandFrame,
)
from stator_teleop.inputs.background import BackgroundPoller
from stator_teleop.inputs.gello import GelloArmInput, franka7_gello_config
from stator_teleop.inputs.litchi_glove import LitchiGloveHandInput
from stator_teleop.inputs.manus import ManusHandInput

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TELEOP_RULES_PATH = _REPO_ROOT / "tools" / "teleop_rules.py"


@dataclass(frozen=True, slots=True)
class _MockKeypoint:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _MockManusFrame:
    side: ArmSide
    keypoints: tuple[_MockKeypoint, ...]
    timestamp_s: float
    sequence: int


def _make_manus_frame(
    side: ArmSide, *, sequence: int, offset: float = 0.1
) -> _MockManusFrame:
    kps = tuple(
        _MockKeypoint(
            position=(offset + 0.01 * i, 0.02 * i, -0.01 * i),
            orientation=(0.0, 0.0, 0.0, 1.0),
        )
        for i in range(len(MANUS_25_KEYPOINT_NAMES))
    )
    return _MockManusFrame(
        side=side,
        keypoints=kps,
        timestamp_s=time.monotonic(),
        sequence=sequence,
    )


def _make_glove_points(offset: float = 0.0) -> np.ndarray:
    pts = np.zeros((25, 3), dtype=np.float64)
    for i in range(25):
        pts[i] = [offset + 0.008 * i, 0.015 * i, -0.004 * i]
    return pts


def _wait_until(
    predicate: Any, *, timeout_s: float = 1.5, step_s: float = 0.005
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


class TestBackgroundPoller:
    def test_start_snapshot_read_count_error_recovery_and_stop(self) -> None:
        state = {"step": 0, "fail": False}
        lock = threading.Lock()

        def read_fn() -> int | None:
            with lock:
                if state["fail"]:
                    raise RuntimeError("transient bus hiccup")
                state["step"] += 1
                step = state["step"]
            if step == 2:
                return None
            return step

        poller: BackgroundPoller[int] = BackgroundPoller(
            read_fn,
            name="test-poller",
            interval_s=0.002,
        )
        assert not poller.alive
        assert poller.read_count == 0
        assert poller.snapshot() == (None, None, None)

        poller.start()
        poller.start()  # idempotent
        assert poller.alive

        assert _wait_until(lambda: poller.read_count >= 3)
        sample, stamp_s, err = poller.snapshot()
        assert sample is not None and sample >= 3
        assert stamp_s is not None and stamp_s > 0.0
        assert err is None

        # Inject error: captured without stopping thread or clobbering last good sample
        with lock:
            state["fail"] = True
        assert _wait_until(lambda: poller.snapshot()[2] is not None)
        sample_during_err, _, captured_err = poller.snapshot()
        assert isinstance(captured_err, RuntimeError)
        assert sample_during_err is not None

        # Recover cleanly
        prev_count = poller.read_count
        with lock:
            state["fail"] = False
        assert _wait_until(
            lambda: poller.read_count > prev_count and poller.snapshot()[2] is None
        )
        recovered_sample, _, cleared_err = poller.snapshot()
        assert recovered_sample is not None
        assert cleared_err is None

        poller.stop()
        poller.stop()  # idempotent
        assert not poller.alive

    def test_rejects_negative_interval(self) -> None:
        with pytest.raises(ValueError, match="interval_s"):
            BackgroundPoller(lambda: None, interval_s=-0.01)


class TestNonBlockingInputLatency:
    def test_manus_default_background_poll_stays_under_5ms_with_250ms_reader(
        self,
    ) -> None:
        read_delay_s = 0.25

        class _SlowManusGlove:
            def __init__(self) -> None:
                self._seq = 0
                self.connected = False
                self.disconnected = False

            def connect(self) -> None:
                self.connected = True

            def disconnect(self) -> None:
                self.disconnected = True

            def read_frame(self, side: str, timeout_s: float = 0.0) -> _MockManusFrame:
                time.sleep(read_delay_s)
                self._seq += 1
                arm_side: ArmSide = "left" if side == "left" else "right"
                return _make_manus_frame(arm_side, sequence=self._seq, offset=0.2)

        glove = _SlowManusGlove()
        adapter = ManusHandInput(
            sides=("left",),
            stale_timeout_s=1.0,
            glove_factory=lambda _side: glove,
            poll_interval_s=0.005,
        )
        try:
            adapter.start()
            assert glove.connected is True

            # Tight 20-call poll burst while the 250ms hardware read is in flight
            latencies_s: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                adapter.poll(time.monotonic())
                latencies_s.append(time.perf_counter() - t0)

            assert max(latencies_s) < 0.005, (
                f"ManusHandInput.poll() blocked the control loop: max={max(latencies_s):.4f}s"
            )

            # Once the 250ms background read finishes, poll() observes the fresh frame
            observed: dict[ArmSide, HumanHandFrame] = {}

            def _got_frame() -> bool:
                res = adapter.poll(time.monotonic())
                if "left" in res:
                    observed.update(res)
                    return True
                return False

            assert _wait_until(_got_frame, timeout_s=1.5)
            assert isinstance(observed["left"], HumanHandFrame)
            assert observed["left"].is_valid()
            assert observed["left"].positions[0, 0] == pytest.approx(0.2)
            assert len(adapter._pollers) == 1
            poller = adapter._pollers[0]
            assert poller.alive
        finally:
            adapter.close()

        assert glove.disconnected is True
        assert not poller.alive

    def test_litchi_glove_default_background_poll_stays_under_5ms_with_250ms_reader(
        self,
    ) -> None:
        read_delay_s = 0.25

        class _SlowLitchiReader:
            def __init__(self) -> None:
                self.started = False
                self.closed = False

            def start(self) -> None:
                self.started = True

            def read(self) -> dict[str, Any]:
                time.sleep(read_delay_s)
                return {
                    "positions": _make_glove_points(offset=0.3),
                    "timestamp_s": time.monotonic(),
                }

            def close(self) -> None:
                self.closed = True

        slow_reader = _SlowLitchiReader()
        adapter = LitchiGloveHandInput(
            sides=("right",),
            stale_timeout_s=1.0,
            reader_factory=lambda _side, _cfg: slow_reader,
            poll_interval_s=0.005,
        )
        try:
            adapter.start()
            assert slow_reader.started is True

            # Tight 20-call poll burst while the 250ms hardware read is in flight
            latencies_s: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                adapter.poll(time.monotonic())
                latencies_s.append(time.perf_counter() - t0)

            assert max(latencies_s) < 0.005, (
                f"LitchiGloveHandInput.poll() blocked the control loop: "
                f"max={max(latencies_s):.4f}s"
            )

            # Once the 250ms background read finishes, poll() observes the fresh frame
            observed: dict[ArmSide, HumanHandFrame] = {}

            def _got_frame() -> bool:
                res = adapter.poll(time.monotonic())
                if "right" in res:
                    observed.update(res)
                    return True
                return False

            assert _wait_until(_got_frame, timeout_s=1.5)
            assert isinstance(observed["right"], HumanHandFrame)
            assert observed["right"].is_valid()
            assert observed["right"].side == "right"
            assert len(adapter._pollers) == 1
            poller = adapter._pollers[0]
            assert poller.alive
        finally:
            adapter.close()

        assert slow_reader.closed is True
        assert not poller.alive

    def test_gello_default_background_poll_stays_under_5ms_with_250ms_bus(
        self,
    ) -> None:
        read_delay_s = 0.25

        class _SlowGelloBus:
            def __init__(self, dof: int) -> None:
                self._dof = dof
                self.closed = False
                self.torque_disabled_ids: list[tuple[int, ...]] = []

            def disable_torque(self, motor_ids: Any) -> None:
                self.torque_disabled_ids.append(tuple(int(i) for i in motor_ids))

            def read_raw_radians(self) -> tuple[float, ...]:
                time.sleep(read_delay_s)
                return tuple(0.1 * idx for idx in range(self._dof))

            def close(self) -> None:
                self.closed = True

        arm_cfg = franka7_gello_config(
            side="left", port="/dev/null", stale_timeout_s=1.0
        )
        slow_bus = _SlowGelloBus(len(arm_cfg.all_motor_ids))
        adapter = GelloArmInput(
            arms=(arm_cfg,),
            bus_factory=lambda _cfg: slow_bus,
            poll_interval_s=0.005,
        )
        try:
            adapter.start()
            assert slow_bus.torque_disabled_ids == [arm_cfg.joint_ids]

            latencies_s: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                adapter.poll(time.monotonic())
                latencies_s.append(time.perf_counter() - t0)

            assert max(latencies_s) < 0.005, (
                f"GelloArmInput.poll() blocked the control loop: max={max(latencies_s):.4f}s"
            )

            observed: dict[ArmSide, ArmJointSample] = {}

            def _got_sample() -> bool:
                res = adapter.poll(time.monotonic())
                if "left" in res:
                    observed.update(res)
                    return True
                return False

            assert _wait_until(_got_sample, timeout_s=1.5)
            assert isinstance(observed["left"], ArmJointSample)
            assert observed["left"].is_valid()
            assert len(observed["left"].positions) == 7
        finally:
            adapter.close()

        assert slow_bus.closed is True


def _run_teleop011_on_tmp_repo(tmp_path: Path, files: dict[str, str]) -> Any:
    plumb_toml = f"""
[plumb]
plugins = ["{_TELEOP_RULES_PATH.as_posix()}"]

[[rules]]
id = "teleop.nonblocking_poll_step"
code = "TELEOP011"
type = "teleop.nonblocking_poll_step"
include_globs = [
    "src/stator_teleop/inputs/**/*.py",
    "src/stator_teleop/session/**/*.py",
]
fix_hint = "Move blocking device I/O into BackgroundPoller (src/stator_teleop/inputs/background.py)."
""".lstrip()
    repo_root = make_repo(tmp_path, {"plumb.toml": plumb_toml, **files})
    engine = build_default_engine()
    from plumb import BUILTIN_RULE_FACTORIES

    load_config_into_engine(engine, repo_root, rule_factories=BUILTIN_RULE_FACTORIES)
    return engine.run(repo_root, audit_rules=True)


class TestTeleop011StaticRule:
    def test_catches_blocking_calls_in_poll_and_step(self, tmp_path: Path) -> None:
        bad_input = """
from __future__ import annotations
import select
import subprocess
import time
from time import sleep as snooze


class BadInput:
    def poll(self, now_s: float) -> dict:
        time.sleep(0.1)
        snooze(0.05)
        self._pkt.txRxPacket()
        self._ser.readline()
        select.select([0], [], [])
        select.select([0], [], [], 0.25)
        self._ev.wait()
        self._thread.join(timeout=0.5)
        self._sock.recv_frame()
        subprocess.run(["echo", "hi"])
        input("pause")
        return {}
""".lstrip()

        bad_session = """
from __future__ import annotations
import time


class BadSession:
    def step(self, now_s: float) -> None:
        time.sleep(0.02)
        self._sock.recv(1024)
""".lstrip()

        result = _run_teleop011_on_tmp_repo(
            tmp_path,
            {
                "src/stator_teleop/inputs/bad_input.py": bad_input,
                "src/stator_teleop/session/bad_session.py": bad_session,
            },
        )

        teleop011_diags = [d for d in result.diagnostics if d.code == "TELEOP011"]
        assert len(teleop011_diags) == 13
        messages = [d.message for d in teleop011_diags]
        assert any("time.sleep" in m for m in messages)
        assert any("snooze" in m for m in messages)
        assert any("txRxPacket" in m for m in messages)
        assert any("readline" in m for m in messages)
        assert any("select.select() without timeout=0" in m for m in messages)
        assert any("select.select() with non-zero timeout" in m for m in messages)
        assert any(".wait()" in m for m in messages)
        assert any(".join()" in m for m in messages)
        assert any("recv_frame" in m for m in messages)
        assert any("subprocess.run" in m for m in messages)
        assert any("input()" in m for m in messages)
        assert any("self._sock.recv" in m and "step()" in m for m in messages)
        for diag in teleop011_diags:
            assert "BackgroundPoller" in diag.fix_hint

        # Audit confirms rule is non-vacuous
        stats = {s.rule_id: s for s in result.rule_stats}
        assert stats["teleop.nonblocking_poll_step"].files_inspected == 2

    def test_allows_nonblocking_snapshot_select_zero_and_nonblocking_recv(
        self, tmp_path: Path
    ) -> None:
        clean_input = """
from __future__ import annotations
import select
import socket
import time


class CleanInput:
    def start(self) -> None:
        # Blocking setup in start() is allowed
        time.sleep(0.01)

    def _bg_read(self) -> None:
        # Blocking I/O in background helper is allowed
        self._pkt.txRxPacket()
        self._ser.read_until(b"\\n")

    def poll(self, now_s: float) -> dict:
        sample, stamp_s, err = self._poller.snapshot()
        select.select([0], [], [], 0.0)
        select.select([0], [], [], timeout=0)
        self._ev.wait(0)
        self._ev.wait(timeout=0.0)
        self._sock.recv_multipart(flags=zmq.NOBLOCK)
        self._sock.recv(1024, socket.MSG_DONTWAIT)
        self._sock.recv(1024, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        self._sock.recv_frame(timeout_s=0.0)
        label = ",".join(["a", "b"])
        raw = b"".join([b"x"])

        def _nested_bg_helper() -> None:
            time.sleep(0.5)

        return {"sample": sample, "label": label, "raw": raw}
""".lstrip()

        result = _run_teleop011_on_tmp_repo(
            tmp_path,
            {"src/stator_teleop/inputs/clean_input.py": clean_input},
        )
        assert result.ok, [d.format_text() for d in result.diagnostics]
        assert result.diagnostics == ()
        stats = {s.rule_id: s for s in result.rule_stats}
        assert stats["teleop.nonblocking_poll_step"].files_inspected == 1

    def test_rejects_masked_or_misplaced_nonblocking_flags(
        self, tmp_path: Path
    ) -> None:
        tricky_input = """
from __future__ import annotations
import socket


class TrickyInput:
    def poll(self, now_s: float) -> dict:
        self._sock.recv(1024, 0 & socket.MSG_DONTWAIT)
        self._sock.recv(1024, flags=0 & socket.MSG_DONTWAIT)
        self._sock.recv(socket.MSG_DONTWAIT)
        self._sock.recv(1024, 0, socket.MSG_DONTWAIT)
        return {}
""".lstrip()

        result = _run_teleop011_on_tmp_repo(
            tmp_path,
            {"src/stator_teleop/inputs/tricky_input.py": tricky_input},
        )
        teleop011_diags = [d for d in result.diagnostics if d.code == "TELEOP011"]
        assert len(teleop011_diags) == 4

    def test_catches_blocking_calls_in_extracted_execute_control_tick_r16(
        self, tmp_path: Path
    ) -> None:
        bad_tick = """
from __future__ import annotations
import time


def execute_control_tick(session: object, now_s: float | None = None) -> None:
    time.sleep(0.05)
    session._worker.join(timeout=1.0)
    session._sock.recv(512)
""".lstrip()

        result = _run_teleop011_on_tmp_repo(
            tmp_path,
            {"src/stator_teleop/session/tick.py": bad_tick},
        )
        teleop011_diags = [d for d in result.diagnostics if d.code == "TELEOP011"]
        assert len(teleop011_diags) == 3
        messages = [d.message for d in teleop011_diags]
        assert any(
            "time.sleep" in m and "execute_control_tick()" in m for m in messages
        )
        assert any(".join()" in m and "execute_control_tick()" in m for m in messages)
        assert any(
            "session._sock.recv" in m and "execute_control_tick()" in m
            for m in messages
        )
