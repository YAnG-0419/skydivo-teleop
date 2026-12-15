"""Tests for Layer 4 synchronous Wuji SDK hand retargeting adapter, selection, and CLI."""

from __future__ import annotations

from dataclasses import replace
import importlib
import json
import logging
import math
from typing import Any

import numpy as np
import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_WUJI_PROFILE,
    MANUS_25_KEYPOINT_NAMES,
    TIANJI_WUJI_PROFILE,
    WUJI_HAND2_JOINT_LIMITS,
    WUJI_UNPREFIXED_JOINTS,
    ArmSide,
    HandInputSample,
    HumanHandFrame,
    SessionConfig,
)
from stator_teleop.mapping import HandRetargeter, LowPassHandRetargeter
from stator_teleop.mapping.retarget_hands import make_synthetic_human_hand_frame
from stator_teleop.session import (
    WUJI_SDK_RETARGETER_NAME,
    SessionStats,
    TeleopSession,
    WujiSdkHandRetargeter,
    WujiSdkSession,
    human_hand_frame_to_mediapipe_21,
    probe_wuji_sdk_available,
)
from stator_teleop.session import tick as tick_module
from stator_teleop.session import wuji_sdk as wuji_sdk_module
from stator_teleop.session.tick import HandRetargeterManager
from stator_teleop.session.wuji_sdk import (
    MANUS_TO_MEDIAPIPE_INDICES,
    MEDIAPIPE_KEYPOINT_COUNT,
    WUJI_SDK_DOF,
)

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


class _StubWujiSession:
    """In-memory test double for ``wuji_sdk.RetargetSession``."""

    def __init__(
        self,
        side: ArmSide,
        *,
        fail_first_n: int = 0,
        bad_outputs: list[Any] | None = None,
        output_scale: float = 1.0,
    ) -> None:
        self.side = side
        self.fail_first_n = fail_first_n
        self.bad_outputs = list(bad_outputs or ())
        self.output_scale = output_scale
        self.step_calls: list[np.ndarray] = []
        self.reset_count: int = 0

    def step(self, keypoints: np.ndarray) -> np.ndarray | Any:
        call_idx = len(self.step_calls)
        self.step_calls.append(keypoints.copy())
        if call_idx < self.fail_first_n:
            raise RuntimeError(f"synthetic wuji-sdk failure #{call_idx}")
        if self.bad_outputs:
            return self.bad_outputs.pop(0)
        tag = float(keypoints[0, 0])
        return np.full(WUJI_SDK_DOF, tag * self.output_scale, dtype=np.float32)

    def reset(self) -> None:
        self.reset_count += 1


def _make_human_hand(
    side: ArmSide = "left",
    *,
    tag: float = 0.0,
    stamp_s: float = 1.0,
    keypoint_names: tuple[str, ...] = MANUS_25_KEYPOINT_NAMES,
) -> HumanHandFrame:
    positions = np.zeros((25, 3), dtype=np.float64)
    for i in range(25):
        positions[i] = (tag + i * 0.01, i * 0.02, i * 0.03)
    return HumanHandFrame(
        side=side,
        positions=positions,
        stamp_s=stamp_s,
        keypoint_names=keypoint_names,
    )


def _rotation_matrix_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _wuji_urdf_thumb_dir(side: ArmSide, cmc_flex: float, cmc_abd: float) -> np.ndarray:
    """Exact Wuji Hand 2 URDF FK thumb shaft unit vector in ``(e_fwd, e_radial, e_palmar)``."""
    if side == "left":
        r_flex = _rotation_matrix_zyx(-1.9919, -1.0591, 1.6615) @ _rot_x(-cmc_flex)
        r_abd = _rotation_matrix_zyx(-0.025238, 0.70051, -0.20529) @ _rot_y(cmc_abd)
        e_palmar = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        r_flex = _rotation_matrix_zyx(1.9921, -1.059, -1.6617) @ _rot_x(cmc_flex)
        r_abd = _rotation_matrix_zyx(0.025238, 0.70051, 0.20529) @ _rot_y(cmc_abd)
        e_palmar = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_wrist = (r_flex @ r_abd) @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_wrist, e_fwd)),
            float(np.dot(v_wrist, e_radial)),
            float(np.dot(v_wrist, e_palmar)),
        ],
        dtype=np.float64,
    )


def _wuji_urdf_finger_dir(
    side: ArmSide,
    finger: str,
    mcp_flex: float,
    mcp_abd: float,
) -> np.ndarray:
    """Exact Wuji Hand 2 URDF FK finger proximal shaft unit vector in ``(e_fwd, e_radial, e_palmar)``."""
    rpy_table: dict[tuple[ArmSide, str], tuple[float, float, float]] = {
        ("left", "index"): (0.0397801377022703, -0.136929341252724, -0.100403924639931),
        ("left", "middle"): (
            0.033913594707111,
            0.011157971722942,
            0.000715284906568205,
        ),
        ("left", "ring"): (0.016663, 0.14175, 0.068321),
        ("left", "pinky"): (0.00981701706873381, 0.248975826730062, 0.13602514715951),
        ("right", "index"): (-0.039792, -0.13705, 0.10041),
        ("right", "middle"): (-0.03391, 0.011037, -0.00071534),
        ("right", "ring"): (-0.016655, 0.14163, -0.06832),
        ("right", "pinky"): (-0.029938, 0.24886, -0.13602),
    }
    roll, pitch, yaw = rpy_table[(side, finger)]
    flex_sign = -1.0 if side == "left" else 1.0
    r_flex = _rotation_matrix_zyx(yaw, pitch, roll) @ _rot_x(flex_sign * mcp_flex)
    r_abd = _rot_y(mcp_abd)
    e_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_palmar = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0], dtype=np.float64)
    v_wrist = (r_flex @ r_abd) @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_wrist, e_fwd)),
            float(np.dot(v_wrist, e_radial)),
            float(np.dot(v_wrist, e_palmar)),
        ],
        dtype=np.float64,
    )


def test_human_hand_frame_to_mediapipe_21_mapping_reordering_and_validation() -> None:
    assert len(MANUS_TO_MEDIAPIPE_INDICES) == MEDIAPIPE_KEYPOINT_COUNT == 21
    # Drops the 4 non-thumb metacarpals (indices 5, 10, 15, 20).
    assert set(range(25)) - set(MANUS_TO_MEDIAPIPE_INDICES) == {5, 10, 15, 20}

    frame = _make_human_hand("left", tag=0.5)
    kp = human_hand_frame_to_mediapipe_21(frame)
    assert kp.dtype == np.float32
    assert kp.shape == (21, 3)
    expected = np.asarray(
        [frame.positions[i] for i in MANUS_TO_MEDIAPIPE_INDICES],
        dtype=np.float32,
    )
    np.testing.assert_allclose(kp, expected)

    # Reorders permuted keypoint_names back to MANUS_25_KEYPOINT_NAMES before slicing.
    perm = list(reversed(range(25)))
    reordered_frame = HumanHandFrame(
        side="right",
        positions=frame.positions[perm],
        stamp_s=1.0,
        keypoint_names=tuple(MANUS_25_KEYPOINT_NAMES[i] for i in perm),
    )
    kp_reordered = human_hand_frame_to_mediapipe_21(reordered_frame)
    assert kp_reordered.dtype == np.float32
    np.testing.assert_allclose(kp_reordered, expected)

    # Rejects missing required Manus-25 keypoints.
    short_frame = HumanHandFrame(
        side="left",
        positions=np.zeros((21, 3), dtype=np.float64),
        stamp_s=1.0,
        keypoint_names=MANUS_25_KEYPOINT_NAMES[:21],
    )
    with pytest.raises(ValueError, match="missing required Manus-25 keypoints"):
        human_hand_frame_to_mediapipe_21(short_frame)

    # Rejects invalid / NaN frames.
    nan_pos = np.zeros((25, 3), dtype=np.float64)
    nan_pos[3, 1] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        human_hand_frame_to_mediapipe_21(
            HumanHandFrame(side="left", positions=nan_pos, stamp_s=1.0)
        )

    # Rejects finite float64 values that overflow float32 to inf.
    overflow_pos = np.zeros((25, 3), dtype=np.float64)
    overflow_pos[0, 0] = 1e40
    with pytest.raises(ValueError, match="finite float32"):
        human_hand_frame_to_mediapipe_21(
            HumanHandFrame(side="left", positions=overflow_pos, stamp_s=1.0)
        )


def test_wuji_sdk_retargeter_stub_clamping_isolation_reset_and_validation() -> None:
    sessions: dict[ArmSide, _StubWujiSession] = {}

    def _factory(side: ArmSide) -> WujiSdkSession:
        sess = _StubWujiSession(side)
        sessions[side] = sess
        return sess

    ret = WujiSdkHandRetargeter(sides=("left", "right"), session_factory=_factory)
    assert isinstance(ret, HandRetargeter)
    assert ret.name == WUJI_SDK_RETARGETER_NAME == "wuji-sdk"
    assert ret.supported_models == ("wuji",)
    assert set(sessions) == {"left", "right"}
    assert isinstance(sessions["left"], WujiSdkSession)

    left_prof = TIANJI_WUJI_PROFILE.hands["left"]
    clamped_prof = replace(left_prof, joint_limits=((0.0, 0.5),) * WUJI_SDK_DOF)
    unclamped_prof = replace(left_prof, joint_limits=())

    # Clamps to profile.joint_limits when non-empty.
    out_clamped = ret.retarget(_make_human_hand("left", tag=0.8), clamped_prof)
    assert out_clamped == pytest.approx((0.5,) * WUJI_SDK_DOF)
    assert len(sessions["left"].step_calls) == 1
    assert sessions["left"].step_calls[0].shape == (21, 3)
    assert sessions["left"].step_calls[0].dtype == np.float32
    assert len(sessions["right"].step_calls) == 0

    # Passes through unclamped when profile.joint_limits is empty.
    out_unclamped = ret.retarget(_make_human_hand("right", tag=0.8), unclamped_prof)
    assert out_unclamped == pytest.approx((0.8,) * WUJI_SDK_DOF)
    assert len(sessions["right"].step_calls) == 1

    # Per-side reset("left") only resets left; reset() resets all configured sides.
    ret.reset("left")
    assert sessions["left"].reset_count == 1
    assert sessions["right"].reset_count == 0
    ret.reset()
    assert sessions["left"].reset_count == 2
    assert sessions["right"].reset_count == 1

    with pytest.raises(ValueError, match="Invalid hand side"):
        ret.reset("center")  # type: ignore[arg-type]

    # Single-side instance returns None for unconfigured side and ignores wrong frame types.
    left_only = WujiSdkHandRetargeter(
        sides=("left",),
        session_factory=lambda side: _StubWujiSession(side),
    )
    assert (
        left_only.retarget(
            _make_human_hand("right", tag=0.2), TIANJI_WUJI_PROFILE.hands["right"]
        )
        is None
    )
    wrong_sample = HandInputSample(
        side="left",
        joint_names=WUJI_UNPREFIXED_JOINTS,
        positions=(0.0,) * WUJI_SDK_DOF,
        stamp_s=1.0,
    )
    assert left_only.retarget(wrong_sample, left_prof) is None

    # Constructor validates sides and error_log_interval_s.
    with pytest.raises(ValueError, match="non-empty"):
        WujiSdkHandRetargeter(sides=(), session_factory=_factory)
    with pytest.raises(ValueError, match="Invalid hand sides"):
        WujiSdkHandRetargeter(sides=("middle",), session_factory=_factory)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Duplicate hand sides"):
        WujiSdkHandRetargeter(sides=("left", "left"), session_factory=_factory)
    with pytest.raises(ValueError, match="error_log_interval_s"):
        WujiSdkHandRetargeter(error_log_interval_s=-1.0, session_factory=_factory)


def test_wuji_sdk_retargeter_survives_backend_errors_and_bad_outputs_with_throttled_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sess = _StubWujiSession(
        "left",
        fail_first_n=2,
        bad_outputs=[
            np.zeros(19, dtype=np.float32),  # wrong length
            np.zeros((5, 4), dtype=np.float32),  # wrong ndim
            np.full(WUJI_SDK_DOF, float("nan"), dtype=np.float32),  # non-finite
        ],
    )
    ret = WujiSdkHandRetargeter(
        sides=("left",),
        session_factory=lambda _side: sess,
        error_log_interval_s=60.0,
    )
    left_prof = TIANJI_WUJI_PROFILE.hands["left"]

    with caplog.at_level(logging.WARNING, logger=wuji_sdk_module.__name__):
        # 2 backend exceptions + 3 invalid outputs -> all return None, only 1 throttled warning.
        for idx in range(5):
            assert (
                ret.retarget(_make_human_hand("left", tag=0.1 * idx), left_prof) is None
            )
        # Subsequent valid output recovers cleanly.
        recovered = ret.retarget(_make_human_hand("left", tag=0.25), left_prof)
        assert recovered == pytest.approx((0.25,) * WUJI_SDK_DOF)

    warnings = [
        rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "Wuji SDK backend step failed" in warnings[0]


def test_probe_wuji_sdk_available_reports_missing_package_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_import() -> Any:
        raise ModuleNotFoundError("No module named 'wuji_sdk'")

    monkeypatch.setattr(wuji_sdk_module, "_load_wuji_sdk_api", _raise_import)
    ok, reason = probe_wuji_sdk_available()
    assert ok is False
    assert "wuji-sdk" in reason
    assert "uv sync --extra wuji" in reason


def test_auto_selection_prefers_wuji_sdk_prewarms_isolates_sides_and_supports_lp_alpha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_sessions: dict[ArmSide, _StubWujiSession] = {}
    probe_calls: list[int] = []

    class _FakeWujiSdkRetargeter(WujiSdkHandRetargeter):
        def __init__(self, *, sides: Any = ("left", "right"), **kwargs: Any) -> None:
            def _make(side: ArmSide) -> WujiSdkSession:
                sess = _StubWujiSession(side)
                created_sessions[side] = sess
                return sess

            super().__init__(sides=sides, session_factory=_make, **kwargs)

    def _probe_ok() -> tuple[bool, str]:
        probe_calls.append(1)
        return (True, "")

    monkeypatch.setattr(tick_module, "probe_wuji_sdk_available", _probe_ok)
    monkeypatch.setattr(tick_module, "WujiSdkHandRetargeter", _FakeWujiSdkRetargeter)

    class _DualHandInput:
        name = "fake-manus"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": _make_human_hand("left", tag=0.2, stamp_s=now_s),
                "right": _make_human_hand("right", tag=0.4, stamp_s=now_s),
            }

        def close(self) -> None:
            pass

    cfg = SessionConfig(
        hand_retargeter="auto",
        hand_retargeter_config={"lp_alpha": 0.5},
        start_clutched=False,
        require_grip=False,
    )
    session = TeleopSession(
        TIANJI_WUJI_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_DualHandInput(),
    )
    try:
        session.start()
        # Probed once and eagerly prewarmed both sides in start().
        assert len(probe_calls) == 1
        assert set(created_sessions) == {"left", "right"}

        def _forbid_tick_probe() -> tuple[bool, str]:
            raise AssertionError("probe_wuji_sdk_available must not run on 60 Hz tick")

        def _forbid_tick_init(**_kwargs: Any) -> Any:
            raise AssertionError(
                "WujiSdkHandRetargeter must not initialize on 60 Hz tick"
            )

        monkeypatch.setattr(tick_module, "probe_wuji_sdk_available", _forbid_tick_probe)
        monkeypatch.setattr(tick_module, "WujiSdkHandRetargeter", _forbid_tick_init)

        cmd = session.step(1.0)
        assert cmd is not None
        assert set(cmd.hand_joints) == {"left_hand", "right_hand"}
        assert cmd.hand_joints["left_hand"] == pytest.approx((0.2,) * WUJI_SDK_DOF)
        assert cmd.hand_joints["right_hand"] == pytest.approx((0.4,) * WUJI_SDK_DOF)

        mgr = session._hand_retargeter_mgr
        assert mgr.resolved_name("left", cfg) == "wuji-sdk"
        assert mgr.resolved_name("right", cfg) == "wuji-sdk"

        left_cached = mgr._cached[("left", HumanHandFrame)]
        right_cached = mgr._cached[("right", HumanHandFrame)]
        assert isinstance(left_cached, LowPassHandRetargeter)
        assert isinstance(right_cached, LowPassHandRetargeter)
        assert left_cached.inner is not right_cached.inner

        # Per-side reset resets ONLY the requested side once.
        mgr.reset(["left"], TIANJI_WUJI_PROFILE.hands)
        assert created_sessions["left"].reset_count == 1
        assert created_sessions["right"].reset_count == 0
    finally:
        session.close()


def test_auto_selection_falls_back_to_wuji_skeleton_with_single_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Unavailable package during direct HandRetargeterManager.get().
    monkeypatch.setattr(
        tick_module,
        "probe_wuji_sdk_available",
        lambda: (
            False,
            "wuji-sdk is not installed; install with: uv sync --extra wuji",
        ),
    )
    mgr = HandRetargeterManager()
    cfg = SessionConfig(hand_retargeter="auto")
    try:
        with caplog.at_level(logging.WARNING, logger=tick_module.__name__):
            left_ret = mgr.get(
                "left",
                _make_human_hand("left"),
                FRANKA_WUJI_PROFILE.hands["left"],
                cfg,
            )
            right_ret = mgr.get(
                "right",
                _make_human_hand("right"),
                FRANKA_WUJI_PROFILE.hands["right"],
                cfg,
            )
        assert left_ret.name == "wuji-skeleton"
        assert right_ret.name == "wuji-skeleton"
        assert mgr.resolved_name("left", cfg) == "wuji-skeleton"
        assert mgr.resolved_name("right", cfg) == "wuji-skeleton"

        warnings = [
            rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "uv sync --extra wuji" in warnings[0]
        assert "wuji-skeleton" in warnings[0]
    finally:
        mgr.close()

    # 2. Init failure during TeleopSession.start(): warns once, never re-probes on tick.
    monkeypatch.setattr(tick_module, "probe_wuji_sdk_available", lambda: (True, ""))

    def _raise_init(**_kwargs: Any) -> Any:
        raise RuntimeError("wuji-sdk solver model init failed")

    monkeypatch.setattr(tick_module, "WujiSdkHandRetargeter", _raise_init)

    class _DualHandInput:
        name = "fake-manus"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": make_synthetic_human_hand_frame(
                    "left", curl=0.5, stamp_s=now_s
                ),
                "right": make_synthetic_human_hand_frame(
                    "right", curl=0.5, stamp_s=now_s
                ),
            }

        def close(self) -> None:
            pass

    session = TeleopSession(
        TIANJI_WUJI_PROFILE,
        SessionConfig(
            hand_retargeter="auto",
            start_clutched=False,
            require_grip=False,
        ),
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_DualHandInput(),
    )
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=tick_module.__name__):
            session.start()

            def _forbid_tick_probe() -> tuple[bool, str]:
                raise AssertionError("probe_wuji_sdk_available must not run on tick")

            monkeypatch.setattr(
                tick_module, "probe_wuji_sdk_available", _forbid_tick_probe
            )
            cmd = session.step(1.0)
            assert cmd is not None
            assert set(cmd.hand_joints) == {"left_hand", "right_hand"}
            assert (
                session._hand_retargeter_mgr.resolved_name("left", session.config)
                == "wuji-skeleton"
            )
            assert (
                session._hand_retargeter_mgr.resolved_name("right", session.config)
                == "wuji-skeleton"
            )
        warnings = [
            rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "wuji-sdk solver model init failed" in warnings[0]
        assert "uv sync --extra wuji" in warnings[0]
    finally:
        session.close()


def test_explicit_wuji_sdk_fails_fast_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wuji_sdk_module,
        "probe_wuji_sdk_available",
        lambda: (
            False,
            "wuji-sdk is not installed (No module named 'wuji_sdk'); install with: uv sync --extra wuji",
        ),
    )

    # 1. Direct HandRetargeterManager.get() raises RuntimeError mentioning wuji-sdk.
    mgr = HandRetargeterManager()
    cfg = SessionConfig(hand_retargeter="wuji-sdk")
    with pytest.raises(RuntimeError, match="wuji-sdk"):
        mgr.get(
            "left",
            _make_human_hand("left"),
            FRANKA_WUJI_PROFILE.hands["left"],
            cfg,
        )

    # 2. TeleopSession.start() eagerly fails fast for global --retargeter wuji-sdk.
    session = TeleopSession(
        TIANJI_WUJI_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="wuji-sdk"):
        session.start()

    # 3. TeleopSession.start() eagerly fails fast for per-side --left-retargeter wuji-sdk.
    side_cfg = SessionConfig(
        hand_retargeter="auto",
        hand_retargeter_overrides={"left": "wuji-sdk", "right": "wuji-skeleton"},
    )
    session_side = TeleopSession(
        TIANJI_WUJI_PROFILE,
        side_cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="wuji-sdk"):
        session_side.start()


def test_cli_exposes_and_parses_wuji_sdk_retargeter(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_dev = cli_main(["list-devices"])
    assert rc_dev == 0
    devices_payload = json.loads(capsys.readouterr().out)
    assert "wuji-sdk" in devices_payload["hand_retargeters"]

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
            "tianji-wuji",
            "--arm-input",
            "none",
            "--hand-input",
            "synthetic-skeleton",
            "--retargeter",
            "wuji-sdk",
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    assert captured[-1].hand_retargeter == "wuji-sdk"

    rc2 = cli_main(
        [
            "run",
            "--profile",
            "tianji-wuji",
            "--arm-input",
            "none",
            "--left-retargeter",
            "wuji-sdk",
            "--right-retargeter",
            "wuji-skeleton",
            "--max-ticks",
            "1",
        ]
    )
    assert rc2 == 0
    assert captured[-1].hand_retargeter == "auto"
    assert captured[-1].hand_retargeter_overrides == {
        "left": "wuji-sdk",
        "right": "wuji-skeleton",
    }


def test_real_wuji_sdk_retargeting_limits_fk_signs_and_auto_session() -> None:
    pytest.importorskip("wuji_sdk")

    ok, reason = probe_wuji_sdk_available()
    assert ok is True
    assert reason == ""

    def _converged_pose(
        side: ArmSide, *, curl: float, spread: float
    ) -> tuple[float, ...]:
        retargeter = WujiSdkHandRetargeter(sides=(side,))
        profile = TIANJI_WUJI_PROFILE.hands[side]
        frame = make_synthetic_human_hand_frame(side, curl=curl, spread=spread)
        out: tuple[float, ...] | None = None
        for _ in range(8):
            out = retargeter.retarget(frame, profile)
            assert out is not None
            assert len(out) == WUJI_SDK_DOF == 20
            for val, (lo, hi) in zip(out, WUJI_HAND2_JOINT_LIMITS, strict=True):
                assert math.isfinite(val)
                assert lo - 1e-9 <= val <= hi + 1e-9
        assert out is not None
        return out

    for side in ("left", "right"):
        q_open = _converged_pose(side, curl=0.0, spread=0.0)
        q_spread = _converged_pose(side, curl=0.0, spread=1.0)
        q_adduct = _converged_pose(side, curl=0.0, spread=-1.0)
        q_fist = _converged_pose(side, curl=1.0, spread=0.0)

        # Fist clearly flexes fingers relative to open hand.
        assert q_fist[4] > q_open[4] + 0.5  # index_finger_mcp_flex
        assert q_fist[6] > q_open[6] + 0.8  # index_finger_pip
        assert q_fist[8] > q_open[8] + 0.5  # middle_finger_mcp_flex
        assert q_fist[12] > q_open[12] + 0.5  # ring_finger_mcp_flex

        # Spread (+1.0) vs adduct (-1.0) abduction signs match Wuji Hand 2 URDF FK:
        # Thumb & index move radially (+e_radial), ring & pinky move ulnar (-e_radial).
        t_spread = _wuji_urdf_thumb_dir(side, q_spread[0], q_spread[1])
        t_adduct = _wuji_urdf_thumb_dir(side, q_adduct[0], q_adduct[1])
        assert t_spread[1] > t_adduct[1] + 0.1

        idx_spread = _wuji_urdf_finger_dir(side, "index", 0.0, q_spread[5])
        idx_adduct = _wuji_urdf_finger_dir(side, "index", 0.0, q_adduct[5])
        ring_spread = _wuji_urdf_finger_dir(side, "ring", 0.0, q_spread[13])
        ring_adduct = _wuji_urdf_finger_dir(side, "ring", 0.0, q_adduct[13])
        pinky_spread = _wuji_urdf_finger_dir(side, "pinky", 0.0, q_spread[17])
        pinky_adduct = _wuji_urdf_finger_dir(side, "pinky", 0.0, q_adduct[17])
        assert idx_spread[1] > idx_adduct[1] + 0.2
        assert ring_spread[1] < ring_adduct[1] - 0.15
        assert pinky_spread[1] < pinky_adduct[1] - 0.25

    # End-to-end TeleopSession with hand_retargeter="auto" resolves to "wuji-sdk".
    class _RealSyntheticHandInput:
        name = "synthetic-skeleton"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": make_synthetic_human_hand_frame(
                    "left", curl=0.6, spread=0.2, stamp_s=now_s
                ),
                "right": make_synthetic_human_hand_frame(
                    "right", curl=0.6, spread=0.2, stamp_s=now_s
                ),
            }

        def close(self) -> None:
            pass

    cfg = SessionConfig(
        hand_retargeter="auto",
        start_clutched=False,
        require_grip=False,
    )
    session = TeleopSession(
        TIANJI_WUJI_PROFILE,
        cfg,
        _MinimalFakeSink(),  # type: ignore[arg-type]
        hand_input=_RealSyntheticHandInput(),
    )
    try:
        session.start()
        cmd = session.step(1.0)
        assert cmd is not None
        assert set(cmd.hand_joints) == {"left_hand", "right_hand"}
        assert session._hand_retargeter_mgr.resolved_name("left", cfg) == "wuji-sdk"
        assert session._hand_retargeter_mgr.resolved_name("right", cfg) == "wuji-sdk"
        for grp in ("left_hand", "right_hand"):
            positions = cmd.hand_joints[grp]
            assert len(positions) == 20
            for val, (lo, hi) in zip(positions, WUJI_HAND2_JOINT_LIMITS, strict=True):
                assert math.isfinite(val)
                assert lo - 1e-9 <= val <= hi + 1e-9
    finally:
        session.close()
