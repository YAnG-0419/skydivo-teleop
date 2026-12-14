"""Tests for Layer 4 async Sharpa V4 hand retargeting adapter, selection, and CLI."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import importlib
import json
import logging
import threading
import time
from typing import Any

import numpy as np
import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_SHARPA_PROFILE,
    MANUS_25_KEYPOINT_NAMES,
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    ArmSide,
    HandInputSample,
    HumanHandFrame,
    SessionConfig,
)
from stator_teleop.mapping import HandRetargeter, LowPassHandRetargeter
from stator_teleop.session import (
    AsyncSharpaV4HandRetargeter,
    SessionStats,
    TeleopSession,
    human_hand_frame_to_v4_keypoints,
    probe_sharpa_v4_available,
)
from stator_teleop.session import sharpa_v4 as sharpa_v4_module
from stator_teleop.session import tick as tick_module
from stator_teleop.session.tick import HandRetargeterManager

cli_main_module = importlib.import_module("stator_teleop.cli.main")


class _MinimalFakeSink:
    def __init__(self) -> None:
        self.sent_commands: list[Any] = []
        self.closed = False

    def connect(self) -> None:
        pass

    def check_capabilities(
        self,
        arm_groups: Any,
        hand_groups: Any,
        *,
        arm_spaces: Any = None,
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return {"ok": True, "issues": []}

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

    def start_servo(self, groups: Any, *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: Any) -> None:
        self.sent_commands.append(command)

    def stop(self, level: str = "controlled_stop", groups: Any = None) -> None:
        del level, groups

    def close(self, *, cancel: bool = False) -> None:
        del cancel
        self.closed = True


def _make_human_hand(
    side: ArmSide = "left",
    *,
    tag: float = 0.0,
    stamp_s: float = 1.0,
    with_orientations: bool = True,
    keypoint_names: tuple[str, ...] = MANUS_25_KEYPOINT_NAMES,
) -> HumanHandFrame:
    positions = np.zeros((25, 3), dtype=np.float64)
    for i in range(25):
        positions[i] = (tag + i * 0.01, i * 0.02, i * 0.03)
    orientations: np.ndarray | None = None
    if with_orientations:
        orientations = np.zeros((25, 4), dtype=np.float64)
        for i in range(25):
            # xyzw order with distinct components for conversion verification
            orientations[i] = (0.1 + i * 0.001, 0.2, 0.3, 0.9)
    return HumanHandFrame(
        side=side,
        positions=positions,
        stamp_s=stamp_s,
        keypoint_names=keypoint_names,
        orientations_xyzw=orientations,
    )


def _wait_until(predicate: Any, *, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class _SlowStubBackend:
    """Stub V4 backend that records calls and sleeps to simulate CasADi solve latency."""

    def __init__(
        self,
        *,
        solve_delay_s: float = 0.05,
        fail_first_n: int = 0,
        output_scale: float = 1.0,
    ) -> None:
        self.solve_delay_s = solve_delay_s
        self.fail_first_n = fail_first_n
        self.output_scale = output_scale
        self.lock = threading.Lock()
        self.retarget_calls: list[tuple[str, float]] = []
        self.reset_calls: list[str | None] = []
        self.close_calls: int = 0
        self.in_solve = threading.Event()
        self.release_solve: threading.Event | None = None

    def retarget(
        self,
        side: str,
        keypoints_25x7: Iterable[Iterable[float]],
    ) -> tuple[float, ...]:
        rows = [list(row) for row in keypoints_25x7]
        tag = float(rows[0][0])
        with self.lock:
            call_idx = len(self.retarget_calls)
            self.retarget_calls.append((side, tag))
        self.in_solve.set()
        if self.release_solve is not None:
            self.release_solve.wait(timeout=2.0)
        elif self.solve_delay_s > 0.0:
            time.sleep(self.solve_delay_s)
        if call_idx < self.fail_first_n:
            raise RuntimeError(f"synthetic solver failure #{call_idx}")
        return tuple(tag * self.output_scale for _ in range(22))

    def reset(self, side: str | None = None) -> None:
        with self.lock:
            self.reset_calls.append(side)

    def close(self) -> None:
        with self.lock:
            self.close_calls += 1


def test_human_hand_frame_to_v4_keypoints_xyzw_to_wxyz_and_identity_fallback() -> None:
    frame = _make_human_hand("left", tag=0.5, with_orientations=True)
    rows = human_hand_frame_to_v4_keypoints(frame)
    assert len(rows) == 25
    assert all(len(row) == 7 for row in rows)
    # Row 0: pos=(0.5, 0.0, 0.0), xyzw=(0.1, 0.2, 0.3, 0.9) -> wxyz=(0.9, 0.1, 0.2, 0.3)
    assert rows[0] == pytest.approx([0.5, 0.0, 0.0, 0.9, 0.1, 0.2, 0.3])
    # Row 4: pos=(0.54, 0.08, 0.12), xyzw=(0.104, 0.2, 0.3, 0.9)
    assert rows[4] == pytest.approx([0.54, 0.08, 0.12, 0.9, 0.104, 0.2, 0.3])

    # Fallback to identity wxyz=[1, 0, 0, 0] when orientations_xyzw is None
    frame_no_ori = _make_human_hand("right", tag=0.25, with_orientations=False)
    rows_no_ori = human_hand_frame_to_v4_keypoints(frame_no_ori)
    assert len(rows_no_ori) == 25
    assert rows_no_ori[0] == pytest.approx([0.25, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert rows_no_ori[24] == pytest.approx([0.49, 0.48, 0.72, 1.0, 0.0, 0.0, 0.0])

    # Reorders permuted keypoint_names back to MANUS_25_KEYPOINT_NAMES order
    reversed_names = tuple(reversed(MANUS_25_KEYPOINT_NAMES))
    perm_pos = np.arange(25 * 3, dtype=np.float64).reshape(25, 3)
    perm_ori = np.zeros((25, 4), dtype=np.float64)
    perm_ori[:, 3] = 1.0
    perm_ori[24] = (0.11, 0.22, 0.33, 0.88)  # wrist is at index 24 when reversed
    perm_frame = HumanHandFrame(
        side="left",
        positions=perm_pos,
        stamp_s=1.0,
        keypoint_names=reversed_names,
        orientations_xyzw=perm_ori,
    )
    reordered = human_hand_frame_to_v4_keypoints(perm_frame)
    assert reordered[0] == pytest.approx([72.0, 73.0, 74.0, 0.88, 0.11, 0.22, 0.33])

    # Rejects invalid frames
    nan_pos = np.zeros((25, 3), dtype=np.float64)
    nan_pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        human_hand_frame_to_v4_keypoints(
            HumanHandFrame(side="left", positions=nan_pos, stamp_s=1.0)
        )


def test_async_sharpa_v4_nonblocking_coalescing_and_clamping() -> None:
    backend = _SlowStubBackend(solve_delay_s=0.05)
    sharpa_prof = FRANKA_SHARPA_PROFILE.hands["left"]
    clamped_prof = replace(
        sharpa_prof,
        joint_limits=tuple((0.0, 0.5) for _ in range(22)),
    )

    ret = AsyncSharpaV4HandRetargeter(backend=backend)
    try:
        assert isinstance(ret, HandRetargeter)
        assert ret.name == "sharpa-v4"
        assert ret.supported_models == ("sharpa",)

        # First submission returns immediately (<5 ms) with None before first solve finishes.
        t0 = time.perf_counter()
        out0 = ret.retarget(_make_human_hand("left", tag=0.1), clamped_prof)
        elapsed_first = time.perf_counter() - t0
        assert out0 is None
        assert elapsed_first < 0.005

        # Wait until the worker enters the first 50 ms solve, then burst 10 intermediate frames.
        assert backend.in_solve.wait(timeout=1.0)
        t_burst0 = time.perf_counter()
        for idx in range(1, 11):
            res = ret.retarget(_make_human_hand("left", tag=0.1 * idx), clamped_prof)
            assert res is None  # first solve still running; never blocks
        burst_elapsed = time.perf_counter() - t_burst0
        assert burst_elapsed < 0.02

        # Latest frame (tag=1.0, clamped to 0.5) must be delivered while intermediate frames dropped.
        assert _wait_until(
            lambda: (
                ret.retarget(_make_human_hand("left", tag=1.0), clamped_prof)
                == pytest.approx((0.5,) * 22)
            ),
            timeout_s=2.0,
        )
        # Because intermediate frames 0.1..0.9 were coalesced while solve 0 ran,
        # far fewer than 11 backend calls should have been made.
        with backend.lock:
            seen_tags = [tag for _, tag in backend.retarget_calls]
        assert len(seen_tags) < 6
        assert seen_tags[-1] == pytest.approx(1.0)

        # Rejects wrong frame type without blocking
        wrong_sample = HandInputSample(
            side="left",
            joint_names=SHARPA_UNPREFIXED_JOINTS,
            positions=(0.0,) * 22,
            stamp_s=2.0,
        )
        assert ret.retarget(wrong_sample, clamped_prof) is None
    finally:
        ret.close()


def test_async_sharpa_v4_reset_discards_stale_solve_and_close_is_idempotent() -> None:
    backend = _SlowStubBackend(solve_delay_s=0.0)
    backend.release_solve = threading.Event()
    left_prof = FRANKA_SHARPA_PROFILE.hands["left"]
    right_prof = FRANKA_SHARPA_PROFILE.hands["right"]

    ret = AsyncSharpaV4HandRetargeter(backend=backend)
    try:
        # Start an in-flight solve for left, then reset("left") BEFORE it finishes.
        assert ret.retarget(_make_human_hand("left", tag=0.4), left_prof) is None
        assert backend.in_solve.wait(timeout=1.0)

        ret.reset("left")
        # Release the in-flight pre-reset solve; its stale result MUST be discarded.
        backend.release_solve.set()
        assert _wait_until(
            lambda: backend.reset_calls == ["left"],
            timeout_s=1.0,
        )
        # No cached result should exist for left immediately after reset.
        backend.release_solve = None
        assert ret.retarget(_make_human_hand("left", tag=0.2), left_prof) is None
        assert _wait_until(
            lambda: (
                ret.retarget(_make_human_hand("left", tag=0.2), left_prof)
                == pytest.approx((0.2,) * 22)
            ),
            timeout_s=1.0,
        )

        # Populate right hand too (0.15 is within all Sharpa Wave limits), then reset ONLY left -> right stays cached.
        assert _wait_until(
            lambda: (
                ret.retarget(_make_human_hand("right", tag=0.15), right_prof)
                == pytest.approx((0.15,) * 22)
            ),
            timeout_s=1.0,
        )
        ret.reset("left")
        assert _wait_until(
            lambda: backend.reset_calls == ["left", "left"],
            timeout_s=1.0,
        )
        # Right hand still has cached 0.15; left is cleared.
        assert ret.retarget(
            _make_human_hand("right", tag=0.15), right_prof
        ) == pytest.approx((0.15,) * 22)
        assert ret.retarget(_make_human_hand("left", tag=0.12), left_prof) is None

        # Full reset(None) clears both sides and queues backend.reset(None).
        ret.reset()
        assert _wait_until(
            lambda: None in backend.reset_calls,
            timeout_s=1.0,
        )
        assert ret.retarget(_make_human_hand("right", tag=0.18), right_prof) is None
    finally:
        ret.close()
        ret.close()  # idempotent second call

    assert ret.closed is True
    assert not ret._worker.is_alive()
    assert backend.close_calls == 1


def test_async_sharpa_v4_survives_backend_errors_with_throttled_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = _SlowStubBackend(solve_delay_s=0.0, fail_first_n=2)
    left_prof = FRANKA_SHARPA_PROFILE.hands["left"]

    with caplog.at_level(logging.WARNING, logger=sharpa_v4_module.__name__):
        with AsyncSharpaV4HandRetargeter(
            backend=backend, error_log_interval_s=60.0
        ) as ret:
            # First two solves raise RuntimeError; third succeeds (0.22 is within all Sharpa limits).
            for tag in (0.1, 0.15, 0.2):
                ret.retarget(_make_human_hand("left", tag=tag), left_prof)
                time.sleep(0.02)
            assert _wait_until(
                lambda: (
                    ret.retarget(_make_human_hand("left", tag=0.22), left_prof)
                    == pytest.approx((0.22,) * 22)
                ),
                timeout_s=1.0,
            )

    warning_msgs = [
        rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert len(warning_msgs) == 1
    assert "Sharpa V4 backend retarget failed" in warning_msgs[0]


def test_auto_selection_prefers_sharpa_v4_when_available_and_shares_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_backends: list[_SlowStubBackend] = []

    class _FakeAsyncV4(AsyncSharpaV4HandRetargeter):
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = dict(kwargs)
            backend = _SlowStubBackend(solve_delay_s=0.0)
            created_backends.append(backend)
            super().__init__(backend=backend)

    monkeypatch.setattr(
        tick_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (True, ""),
    )
    monkeypatch.setattr(tick_module, "AsyncSharpaV4HandRetargeter", _FakeAsyncV4)

    mgr = HandRetargeterManager()
    cfg = SessionConfig(
        hand_retargeter="auto",
        sharpa_v4_assets_dir="/opt/sharpa-v4",
        sharpa_v4_python="/opt/retarget-v4/bin/python",
        sharpa_v4_filter_alpha=0.75,
    )
    try:
        left_ret = mgr.get(
            "left",
            _make_human_hand("left", tag=0.2),
            FRANKA_SHARPA_PROFILE.hands["left"],
            cfg,
        )
        right_ret = mgr.get(
            "right",
            _make_human_hand("right", tag=0.3),
            FRANKA_SHARPA_PROFILE.hands["right"],
            cfg,
        )
        assert isinstance(left_ret, _FakeAsyncV4)
        assert left_ret is right_ret  # single shared V4 worker for both hands
        assert left_ret.name == "sharpa-v4"
        assert left_ret.init_kwargs["assets_dir"] == "/opt/sharpa-v4"
        assert left_ret.init_kwargs["worker_python"] == "/opt/retarget-v4/bin/python"
        assert left_ret.init_kwargs["filter_alpha"] == pytest.approx(0.75)
        assert mgr.resolved_name("left", cfg) == "sharpa-v4"
        assert mgr.resolved_name("right", cfg) == "sharpa-v4"

        # Per-side reset only resets that side on the shared worker
        mgr.reset(["left"], FRANKA_SHARPA_PROFILE.hands)
        assert _wait_until(
            lambda: created_backends[0].reset_calls == ["left"], timeout_s=1.0
        )
    finally:
        mgr.close()

    assert len(created_backends) == 1
    assert created_backends[0].close_calls == 1


def test_auto_selection_falls_back_to_sharpa_skeleton_with_single_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        tick_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (False, "LITCHI_RETARGET_V4_ASSETS_DIR is not staged"),
    )
    mgr = HandRetargeterManager()
    cfg = SessionConfig(hand_retargeter="auto")
    try:
        with caplog.at_level(logging.WARNING, logger=tick_module.__name__):
            left_ret = mgr.get(
                "left",
                _make_human_hand("left"),
                FRANKA_SHARPA_PROFILE.hands["left"],
                cfg,
            )
            right_ret = mgr.get(
                "right",
                _make_human_hand("right"),
                FRANKA_SHARPA_PROFILE.hands["right"],
                cfg,
            )
        assert left_ret.name == "sharpa-skeleton"
        assert right_ret.name == "sharpa-skeleton"
        assert mgr.resolved_name("left", cfg) == "sharpa-skeleton"
        assert mgr.resolved_name("right", cfg) == "sharpa-skeleton"

        warnings = [
            rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "LITCHI_RETARGET_V4_ASSETS_DIR is not staged" in warnings[0]
        assert "sharpa-skeleton" in warnings[0]
    finally:
        mgr.close()


def test_explicit_sharpa_v4_raises_actionable_error_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sharpa_v4_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (False, "missing retarget-v4 CPython 3.10 interpreter"),
    )

    # 1. Direct HandRetargeterManager.get() raises RuntimeError with exact reason
    mgr = HandRetargeterManager()
    cfg = SessionConfig(hand_retargeter="sharpa-v4")
    with pytest.raises(
        RuntimeError,
        match="missing retarget-v4 CPython 3.10 interpreter",
    ):
        mgr.get(
            "left",
            _make_human_hand("left"),
            FRANKA_SHARPA_PROFILE.hands["left"],
            cfg,
        )

    # 2. TeleopSession.start() eagerly validates & fails fast before entering control loop
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
    )
    with pytest.raises(
        RuntimeError,
        match="missing retarget-v4 CPython 3.10 interpreter",
    ):
        session.start()


def test_teleop_session_close_and_run_finally_close_v4_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_backends: list[_SlowStubBackend] = []

    class _FakeAsyncV4(AsyncSharpaV4HandRetargeter):
        def __init__(self, **_kwargs: Any) -> None:
            backend = _SlowStubBackend(solve_delay_s=0.0)
            created_backends.append(backend)
            super().__init__(backend=backend)

    monkeypatch.setattr(
        tick_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (True, ""),
    )
    monkeypatch.setattr(tick_module, "AsyncSharpaV4HandRetargeter", _FakeAsyncV4)

    class _DualHandInput:
        name = "fake-manus"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": _make_human_hand("left", tag=0.15, stamp_s=now_s),
                "right": _make_human_hand("right", tag=0.25, stamp_s=now_s),
            }

        def close(self) -> None:
            pass

    cfg = SessionConfig(
        hand_retargeter="sharpa-v4",
        hand_retargeter_config={"lp_alpha": 0.5},
        start_clutched=False,
        require_grip=False,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_DualHandInput(),
    )
    stats = session.run(max_ticks=2, sleep_fn=lambda _: None)
    assert stats.ticks == 2
    assert len(created_backends) == 1
    assert created_backends[0].close_calls == 1

    # Also verify lp_alpha wrapping preserves SideScopedHandRetargeter + clean close
    mgr = HandRetargeterManager()
    ret = mgr.get(
        "left",
        _make_human_hand("left", tag=0.1),
        FRANKA_SHARPA_PROFILE.hands["left"],
        cfg,
    )
    assert isinstance(ret, LowPassHandRetargeter)
    assert ret.name == "sharpa-v4"
    mgr.close()
    assert created_backends[-1].close_calls == 1


def test_session_config_and_cli_sharpa_v4_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # SessionConfig validates sharpa_v4_filter_alpha in (0.0, 1.0]
    for bad_alpha in (0.0, -0.5, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="sharpa_v4_filter_alpha"):
            SessionConfig(sharpa_v4_filter_alpha=bad_alpha)  # type: ignore[arg-type]

    # list-devices exposes sharpa-v4
    rc_dev = cli_main(["list-devices"])
    assert rc_dev == 0
    devices_payload = json.loads(capsys.readouterr().out)
    assert "sharpa-v4" in devices_payload["hand_retargeters"]

    captured: list[SessionConfig] = []

    class _CapturingSession:
        def __init__(
            self, _profile: Any, config: SessionConfig, _sink: Any, **_kwargs: Any
        ) -> None:
            captured.append(config)

        def run(self, **_kwargs: Any) -> SessionStats:
            return SessionStats(ticks=0)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)

    rc = cli_main(
        [
            "run",
            "--profile",
            "franka-sharpa",
            "--arm-input",
            "none",
            "--hand-input",
            "synthetic-skeleton",
            "--hand-retargeter",
            "sharpa-v4",
            "--sharpa-v4-assets-dir",
            "/tmp/sharpa-assets",
            "--sharpa-v4-python",
            "/tmp/retarget-v4/bin/python",
            "--sharpa-v4-filter-alpha",
            "0.65",
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    cfg = captured[-1]
    assert cfg.hand_retargeter == "sharpa-v4"
    assert cfg.sharpa_v4_assets_dir == "/tmp/sharpa-assets"
    assert cfg.sharpa_v4_python == "/tmp/retarget-v4/bin/python"
    assert cfg.sharpa_v4_filter_alpha == pytest.approx(0.65)

    # Per-side overrides also accept sharpa-v4
    rc2 = cli_main(
        [
            "run",
            "--profile",
            "franka-sharpa",
            "--arm-input",
            "none",
            "--left-retargeter",
            "sharpa-v4",
            "--right-retargeter",
            "sharpa-skeleton",
            "--max-ticks",
            "1",
        ]
    )
    assert rc2 == 0
    cfg2 = captured[-1]
    assert cfg2.hand_retargeter == "auto"
    assert cfg2.hand_retargeter_overrides == {
        "left": "sharpa-v4",
        "right": "sharpa-skeleton",
    }

    # Invalid CLI --sharpa-v4-filter-alpha is rejected
    with pytest.raises(ValueError, match="sharpa_v4_filter_alpha"):
        cli_main(
            [
                "run",
                "--profile",
                "franka-sharpa",
                "--arm-input",
                "none",
                "--hand-retargeter",
                "sharpa-v4",
                "--sharpa-v4-filter-alpha",
                "0.0",
                "--max-ticks",
                "1",
            ]
        )


def test_probe_sharpa_v4_available_reports_missing_package_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_import() -> Any:
        raise ModuleNotFoundError("No module named 'litchi_hardware.sharpa'")

    monkeypatch.setattr(sharpa_v4_module, "_load_sharpa_v4_api", _raise_import)
    ok, reason = probe_sharpa_v4_available()
    assert ok is False
    assert "litchi-hardware-sharpa" in reason


def test_auto_sharpa_v4_prewarms_in_start_and_never_spawns_on_tick(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _DualHandInput:
        name = "fake-manus"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": _make_human_hand("left", tag=0.15, stamp_s=now_s),
                "right": _make_human_hand("right", tag=0.25, stamp_s=now_s),
            }

        def close(self) -> None:
            pass

    # 1. Available V4: eagerly pre-warmed during TeleopSession.start(), NOT on tick 1.
    created_backends: list[_SlowStubBackend] = []
    probe_calls: list[dict[str, Any]] = []

    class _FakeAsyncV4(AsyncSharpaV4HandRetargeter):
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            backend = _SlowStubBackend(solve_delay_s=0.0)
            created_backends.append(backend)
            super().__init__(backend=backend)

    def _probe_ok(**kwargs: Any) -> tuple[bool, str]:
        probe_calls.append(dict(kwargs))
        return (True, "")

    monkeypatch.setattr(tick_module, "probe_sharpa_v4_available", _probe_ok)
    monkeypatch.setattr(tick_module, "AsyncSharpaV4HandRetargeter", _FakeAsyncV4)

    cfg = SessionConfig(
        hand_retargeter="auto",
        start_clutched=False,
        require_grip=False,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_DualHandInput(),
    )
    try:
        session.start()
        assert len(probe_calls) == 1
        assert len(created_backends) == 1

        def _forbid_tick_probe(**_kwargs: Any) -> tuple[bool, str]:
            raise AssertionError("probe_sharpa_v4_available must not run on 60 Hz tick")

        def _forbid_tick_spawn(**_kwargs: Any) -> Any:
            raise AssertionError(
                "AsyncSharpaV4HandRetargeter must not spawn on 60 Hz tick"
            )

        monkeypatch.setattr(
            tick_module, "probe_sharpa_v4_available", _forbid_tick_probe
        )
        monkeypatch.setattr(
            tick_module, "AsyncSharpaV4HandRetargeter", _forbid_tick_spawn
        )

        session.step(1.0)
        assert session._hand_retargeter_mgr.resolved_name("left", cfg) == "sharpa-v4"
        assert session._hand_retargeter_mgr.resolved_name("right", cfg) == "sharpa-v4"
    finally:
        session.close()
    assert created_backends[0].close_calls == 1

    # 2. Startup failure during start(): falls back cleanly once, never spawns on tick.
    monkeypatch.setattr(
        tick_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (True, ""),
    )

    def _raise_startup(**_kwargs: Any) -> Any:
        raise RuntimeError("casadi worker init failed")

    monkeypatch.setattr(tick_module, "AsyncSharpaV4HandRetargeter", _raise_startup)

    session_fail = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_DualHandInput(),
    )
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=tick_module.__name__):
            session_fail.start()
            start_warnings = [
                rec.getMessage()
                for rec in caplog.records
                if rec.levelno == logging.WARNING
            ]
            assert len(start_warnings) == 1
            assert "casadi worker init failed" in start_warnings[0]
            assert "sharpa-skeleton" in start_warnings[0]

            monkeypatch.setattr(
                tick_module, "probe_sharpa_v4_available", _forbid_tick_probe
            )
            monkeypatch.setattr(
                tick_module, "AsyncSharpaV4HandRetargeter", _forbid_tick_spawn
            )

            cmd = session_fail.step(1.0)
            assert cmd is not None
            assert set(cmd.hand_joints) == {"left_hand", "right_hand"}
            assert (
                session_fail._hand_retargeter_mgr.resolved_name("left", cfg)
                == "sharpa-skeleton"
            )
            assert (
                session_fail._hand_retargeter_mgr.resolved_name("right", cfg)
                == "sharpa-skeleton"
            )
            all_warnings = [
                rec.getMessage()
                for rec in caplog.records
                if rec.levelno == logging.WARNING
            ]
            assert len(all_warnings) == 1
    finally:
        session_fail.close()

    # 3. Direct HandRetargeterManager.prepare() when unavailable: warns once, never probes on get().
    monkeypatch.setattr(
        tick_module,
        "probe_sharpa_v4_available",
        lambda **_kwargs: (False, "assets not staged"),
    )
    mgr = HandRetargeterManager()
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=tick_module.__name__):
            mgr.prepare(FRANKA_SHARPA_PROFILE, cfg)
            prep_warnings = [
                rec.getMessage()
                for rec in caplog.records
                if rec.levelno == logging.WARNING
            ]
            assert len(prep_warnings) == 1
            assert "assets not staged" in prep_warnings[0]

            monkeypatch.setattr(
                tick_module, "probe_sharpa_v4_available", _forbid_tick_probe
            )
            monkeypatch.setattr(
                tick_module, "AsyncSharpaV4HandRetargeter", _forbid_tick_spawn
            )
            left_ret = mgr.get(
                "left",
                _make_human_hand("left"),
                FRANKA_SHARPA_PROFILE.hands["left"],
                cfg,
            )
            right_ret = mgr.get(
                "right",
                _make_human_hand("right"),
                FRANKA_SHARPA_PROFILE.hands["right"],
                cfg,
            )
            assert left_ret.name == "sharpa-skeleton"
            assert right_ret.name == "sharpa-skeleton"
            assert (
                len([rec for rec in caplog.records if rec.levelno == logging.WARNING])
                == 1
            )
    finally:
        mgr.close()


def test_partial_prepare_failure_on_second_side_closes_first_side_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_backends: list[_SlowStubBackend] = []

    class _PartialFailAsyncV4(AsyncSharpaV4HandRetargeter):
        def __init__(self, *, worker_python: str | None = None, **_kwargs: Any) -> None:
            if worker_python == "/opt/v4-right/python":
                raise RuntimeError("right V4 worker startup failed")
            backend = _SlowStubBackend(solve_delay_s=0.0)
            created_backends.append(backend)
            super().__init__(backend=backend)

    monkeypatch.setattr(tick_module, "AsyncSharpaV4HandRetargeter", _PartialFailAsyncV4)

    cfg = SessionConfig(
        hand_retargeter="sharpa-v4",
        hand_retargeter_side_configs={
            "left": {"worker_python": "/opt/v4-left/python"},
            "right": {"worker_python": "/opt/v4-right/python"},
        },
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="right V4 worker startup failed"):
        session.start()

    assert len(created_backends) == 1
    assert created_backends[0].close_calls == 1
    assert session._hand_retargeter_mgr._shared_v4 == {}
