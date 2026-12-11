from __future__ import annotations

import builtins
from dataclasses import dataclass
from enum import StrEnum
import sys
import types
from typing import Any

import numpy as np
import pytest

from stator_teleop.core import MANUS_25_KEYPOINT_NAMES, ArmSide, HumanHandFrame
from stator_teleop.inputs.manus import ManusHandInput, manus_frame_to_human_hand


class _HandSide(StrEnum):
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True, slots=True)
class _HardwarePose:
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _HandSkeletonSchema:
    id: str
    keypoint_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _HandTrackingFrame:
    side: _HandSide | str
    keypoints: tuple[Any, ...]
    timestamp_s: float | None
    schema: _HandSkeletonSchema | None = None
    frame_id: str = "manus_hand"
    sequence: int | None = None


_SCHEMA = _HandSkeletonSchema(
    id="manus_sharpa_25_v1",
    keypoint_names=MANUS_25_KEYPOINT_NAMES,
)


def _make_keypoints(
    *,
    offset: float = 0.0,
    nan_pos_index: int | None = None,
    nan_ori_index: int | None = None,
) -> tuple[_HardwarePose, ...]:
    keypoints: list[_HardwarePose] = []
    for idx in range(25):
        pos = (
            offset + idx * 0.01,
            0.02 * idx,
            -0.01 * idx,
        )
        ori = (0.0, 0.0, 0.0, 1.0)
        if idx == nan_pos_index:
            pos = (float("nan"), pos[1], pos[2])
        if idx == nan_ori_index:
            ori = (0.0, float("inf"), 0.0, 1.0)
        keypoints.append(_HardwarePose(position=pos, orientation=ori))
    return tuple(keypoints)


def _make_frame(
    side: _HandSide | str = _HandSide.LEFT,
    *,
    timestamp_s: float | None = 12.5,
    sequence: int | None = 1,
    offset: float = 0.0,
    frame_id: str = "manus_hand",
    nan_pos_index: int | None = None,
    nan_ori_index: int | None = None,
) -> _HandTrackingFrame:
    return _HandTrackingFrame(
        side=side,
        keypoints=_make_keypoints(
            offset=offset,
            nan_pos_index=nan_pos_index,
            nan_ori_index=nan_ori_index,
        ),
        timestamp_s=timestamp_s,
        schema=_SCHEMA,
        frame_id=frame_id,
        sequence=sequence,
    )


def _block_import(monkeypatch: pytest.MonkeyPatch, blocked_name: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    for key in list(sys.modules):
        if key == blocked_name or key.startswith(f"{blocked_name}."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


class TestManusFrameToHumanHand:
    def test_converts_litchi_hardware_frame_accurately(self) -> None:
        raw = _make_frame(
            _HandSide.RIGHT,
            timestamp_s=42.25,
            sequence=7,
            offset=0.5,
            frame_id="manus_hand",
        )

        hand = manus_frame_to_human_hand(raw, fallback_stamp_s=99.0)

        assert isinstance(hand, HumanHandFrame)
        assert hand.is_valid()
        assert hand.side == "right"
        assert hand.stamp_s == pytest.approx(42.25)
        assert hand.keypoint_names == MANUS_25_KEYPOINT_NAMES
        assert hand.schema_id == "manus_sharpa_25_v1"
        assert hand.frame_id == "manus_hand"
        assert hand.positions.shape == (25, 3)
        assert hand.positions.dtype == np.float64
        assert hand.positions.flags.writeable is False
        assert hand.orientations_xyzw is not None
        assert hand.orientations_xyzw.shape == (25, 4)
        assert hand.orientations_xyzw.dtype == np.float64
        assert hand.orientations_xyzw.flags.writeable is False

        expected_positions = np.array(
            [[0.5 + i * 0.01, 0.02 * i, -0.01 * i] for i in range(25)],
            dtype=np.float64,
        )
        expected_orientations = np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (25, 1)
        )
        np.testing.assert_allclose(hand.positions, expected_positions)
        np.testing.assert_allclose(hand.orientations_xyzw, expected_orientations)

    def test_supports_duck_typed_xyz_and_fallback_stamp(self) -> None:
        @dataclass(frozen=True)
        class _XYZPose:
            x: float
            y: float
            z: float
            qx: float
            qy: float
            qz: float
            qw: float

        kps = tuple(
            _XYZPose(float(i), 0.1, -0.2, 0.0, 0.0, 0.0, 1.0) for i in range(25)
        )
        raw = _HandTrackingFrame(
            side="left",
            keypoints=kps,
            timestamp_s=None,
            schema=None,
            frame_id="",
        )

        hand = manus_frame_to_human_hand(raw, fallback_stamp_s=15.5)

        assert hand.side == "left"
        assert hand.stamp_s == pytest.approx(15.5)
        assert hand.frame_id == "wrist"
        assert hand.keypoint_names == MANUS_25_KEYPOINT_NAMES
        assert hand.positions.shape == (25, 3)
        assert hand.orientations_xyzw is not None
        assert hand.orientations_xyzw.shape == (25, 4)
        assert hand.positions[24, 0] == pytest.approx(24.0)

        # Unset timestamp_s=0.0 also uses fallback_stamp_s
        raw_zero_ts = _make_frame("left", timestamp_s=0.0)
        hand_zero = manus_frame_to_human_hand(raw_zero_ts, fallback_stamp_s=21.0)
        assert hand_zero.stamp_s == pytest.approx(21.0)

    def test_supports_position_only_duck_typed_keypoints(self) -> None:
        @dataclass(frozen=True)
        class _PosOnly:
            x: float
            y: float
            z: float

        raw = _HandTrackingFrame(
            side="left",
            keypoints=tuple(_PosOnly(0.01 * i, 0.0, 0.0) for i in range(25)),
            timestamp_s=1.25,
            schema=_SCHEMA,
        )

        hand = manus_frame_to_human_hand(raw, fallback_stamp_s=5.0)
        assert hand.is_valid()
        assert hand.orientations_xyzw is None
        assert hand.positions.shape == (25, 3)

    def test_rejects_invalid_count_nan_and_bad_side(self) -> None:
        short_frame = _HandTrackingFrame(
            side=_HandSide.LEFT,
            keypoints=_make_keypoints()[:24],
            timestamp_s=1.0,
            schema=_SCHEMA,
        )
        with pytest.raises(ValueError, match="25 keypoints"):
            manus_frame_to_human_hand(short_frame, fallback_stamp_s=1.0)

        nan_pos = _make_frame(_HandSide.LEFT, nan_pos_index=4)
        with pytest.raises(ValueError, match="non-finite"):
            manus_frame_to_human_hand(nan_pos, fallback_stamp_s=1.0)

        nan_ori = _make_frame(_HandSide.RIGHT, nan_ori_index=12)
        with pytest.raises(ValueError, match="non-finite"):
            manus_frame_to_human_hand(nan_ori, fallback_stamp_s=1.0)

        bad_side = _make_frame("center")
        with pytest.raises(ValueError, match="Unsupported Manus hand side"):
            manus_frame_to_human_hand(bad_side, fallback_stamp_s=1.0)

        bad_fallback = _make_frame(_HandSide.LEFT, timestamp_s=None)
        with pytest.raises(ValueError, match="finite"):
            manus_frame_to_human_hand(bad_fallback, fallback_stamp_s=float("nan"))


class _FakeSharedManusGlove:
    """Mimics `litchi_hardware.manus.ManusGlove` / `ManusZmqGlove` API."""

    def __init__(self, *, raise_on_disconnect: bool = False) -> None:
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.read_timeouts: list[float | None] = []
        self.frames: dict[ArmSide, Any] = {}
        self.raise_on_disconnect = raise_on_disconnect

    def connect(self) -> None:
        self.connect_calls += 1

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        if self.raise_on_disconnect:
            raise RuntimeError("disconnect boom")

    def read_frame(self, side: str, timeout_s: float | None = None) -> Any:
        self.read_timeouts.append(timeout_s)
        key: ArmSide = "left" if side == "left" else "right"
        value = self.frames.get(key)
        if value is None:
            raise TimeoutError(f"no {side} frame")
        if isinstance(value, BaseException):
            raise value
        return value


class _FakePerSideGlove:
    """Per-side mock exposing `open`/`read`/`close`."""

    def __init__(self, side: ArmSide) -> None:
        self.side = side
        self.opened = False
        self.closed = False
        self.frame: Any = None

    def open(self) -> None:
        self.opened = True

    def read(self) -> Any:
        if self.frame is None:
            raise TimeoutError("no frame")
        return self.frame

    def close(self) -> None:
        self.closed = True


class TestManusHandInput:
    def test_fresh_frames_both_hands_and_clean_close(self) -> None:
        glove = _FakeSharedManusGlove()
        glove.frames["left"] = _make_frame(
            _HandSide.LEFT, timestamp_s=10.1, sequence=1, offset=0.1
        )
        glove.frames["right"] = _make_frame(
            _HandSide.RIGHT, timestamp_s=10.2, sequence=1, offset=0.2
        )

        adapter = ManusHandInput(
            sides=("left", "right"),
            stale_timeout_s=0.25,
            glove_factory=lambda _side: glove,
            background=False,
        )
        assert adapter.name == "manus"

        with pytest.raises(RuntimeError, match="not started"):
            adapter.poll(10.0)

        adapter.start()
        adapter.start()  # idempotent
        assert glove.connect_calls == 1

        frames = adapter.poll(10.0)
        assert set(frames) == {"left", "right"}
        assert frames["left"].positions[0, 0] == pytest.approx(0.1)
        assert frames["right"].positions[0, 0] == pytest.approx(0.2)
        assert frames["left"].keypoint_names == MANUS_25_KEYPOINT_NAMES
        # Non-blocking read must pass timeout_s=0.0
        assert glove.read_timeouts == [0.0, 0.0]

        adapter.close()
        adapter.close()  # idempotent, never raises
        assert glove.disconnect_calls == 1

        with pytest.raises(RuntimeError, match="not started"):
            adapter.poll(10.1)

    def test_duplicate_skip_and_stale_timeout_expiry(self) -> None:
        glove = _FakeSharedManusGlove()
        left_seq1 = _make_frame(
            _HandSide.LEFT, timestamp_s=100.0, sequence=1, offset=0.1
        )
        right_ts1 = _make_frame(
            _HandSide.RIGHT, timestamp_s=100.0, sequence=None, offset=0.2
        )
        glove.frames["left"] = left_seq1
        glove.frames["right"] = right_ts1

        adapter = ManusHandInput(
            sides=("left", "right"),
            stale_timeout_s=0.25,
            glove_factory=lambda _side: glove,
            background=False,
        )
        adapter.start()

        # t=1.00: both hands receive fresh frames
        p0 = adapter.poll(1.00)
        assert set(p0) == {"left", "right"}

        # t=1.15: same duplicate frames returned; retained within stale_timeout_s (0.15 <= 0.25)
        p1 = adapter.poll(1.15)
        assert set(p1) == {"left", "right"}
        assert p1["left"] is p0["left"]
        assert p1["right"] is p0["right"]

        # t=1.20: right hand updates timestamp while left times out (non-blocking)
        glove.frames["left"] = None
        glove.frames["right"] = _make_frame(
            _HandSide.RIGHT, timestamp_s=100.2, sequence=None, offset=0.3
        )
        p2 = adapter.poll(1.20)
        assert set(p2) == {"left", "right"}
        assert p2["right"].positions[0, 0] == pytest.approx(0.3)

        # t=1.30: left is now stale (1.30 - 1.00 = 0.30 > 0.25); right still fresh (0.10 <= 0.25)
        glove.frames["left"] = left_seq1  # still stale duplicate seq=1
        p3 = adapter.poll(1.30)
        assert list(p3) == ["right"]

        # t=1.35: left still returning stale seq=1 must NOT be re-accepted as fresh
        p4 = adapter.poll(1.35)
        assert list(p4) == ["right"]

        # t=1.40: left receives seq=2 -> immediately resumes
        glove.frames["left"] = _make_frame(
            _HandSide.LEFT, timestamp_s=100.4, sequence=2, offset=0.4
        )
        p5 = adapter.poll(1.40)
        assert set(p5) == {"left", "right"}
        assert p5["left"].positions[0, 0] == pytest.approx(0.4)

        adapter.close()

    def test_invalid_frame_dropped_without_clobbering_fresh_cache(self) -> None:
        glove = _FakeSharedManusGlove()
        glove.frames["left"] = _make_frame(
            _HandSide.LEFT, timestamp_s=5.0, sequence=1, offset=0.25
        )
        adapter = ManusHandInput(
            sides=("left",),
            stale_timeout_s=0.25,
            glove_factory=lambda _side: glove,
            background=False,
        )
        adapter.start()

        p0 = adapter.poll(1.0)
        assert p0["left"].positions[0, 0] == pytest.approx(0.25)

        # Corrupt frame (NaN keypoint) is dropped; previous valid frame retained while fresh
        glove.frames["left"] = _make_frame(
            _HandSide.LEFT, timestamp_s=5.1, sequence=2, nan_pos_index=0
        )
        p1 = adapter.poll(1.1)
        assert p1["left"].positions[0, 0] == pytest.approx(0.25)

        # Once past stale_timeout_s with only invalid frames, side is dropped
        assert adapter.poll(1.3) == {}
        adapter.close()

    def test_per_side_factory_and_never_raises_on_close(self) -> None:
        created: dict[ArmSide, _FakePerSideGlove] = {}

        def factory(side: ArmSide) -> _FakePerSideGlove:
            handle = _FakePerSideGlove(side)
            created[side] = handle
            return handle

        adapter = ManusHandInput(
            sides=("left", "right"),
            glove_factory=factory,
            background=False,
        )
        adapter.start()
        assert created["left"].opened is True
        assert created["right"].opened is True

        created["left"].frame = _make_frame(_HandSide.LEFT, timestamp_s=2.0, sequence=1)
        frames = adapter.poll(2.0)
        assert list(frames) == ["left"]

        adapter.close()
        assert created["left"].closed is True
        assert created["right"].closed is True

        # Faulty disconnect still never raises on close()
        faulty = _FakeSharedManusGlove(raise_on_disconnect=True)
        faulty_adapter = ManusHandInput(
            sides=("left",), glove_factory=lambda _side: faulty
        )
        faulty_adapter.start()
        faulty_adapter.close()
        faulty_adapter.close()
        assert faulty.disconnect_calls == 1

    def test_lazy_import_error_when_sdk_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "litchi_hardware")
        adapter = ManusHandInput(transport="zmq", glove_factory=None)
        with pytest.raises(RuntimeError, match="litchi-hardware-manus"):
            adapter.start()

    def test_lazy_import_selects_native_or_zmq_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created_calls: list[tuple[str, dict[str, Any]]] = []

        class _StubNative(_FakeSharedManusGlove):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__()
                created_calls.append(("native", kwargs))

        class _StubZmq(_FakeSharedManusGlove):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__()
                created_calls.append(("zmq", kwargs))

        pkg = types.ModuleType("litchi_hardware")
        manus_mod = types.ModuleType("litchi_hardware.manus")
        manus_mod.ManusGlove = _StubNative  # type: ignore[attr-defined]
        manus_mod.ManusZmqGlove = _StubZmq  # type: ignore[attr-defined]
        pkg.manus = manus_mod  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "litchi_hardware", pkg)
        monkeypatch.setitem(sys.modules, "litchi_hardware.manus", manus_mod)

        native_adapter = ManusHandInput(
            sides=("left", "right"),
            transport="native",
            calibration_dir="/tmp/cal",
        )
        native_adapter.start()
        native_adapter.close()

        zmq_adapter = ManusHandInput(
            sides=("left", "right"),
            transport="zmq",
            zmq_endpoint="tcp://127.0.0.1:2044",
            calibration_dir="/tmp/cal",
        )
        zmq_adapter.start()
        zmq_adapter.close()

        assert created_calls == [
            ("native", {"calibration_dir": "/tmp/cal"}),
            (
                "zmq",
                {"calibration_dir": "/tmp/cal", "endpoint": "tcp://127.0.0.1:2044"},
            ),
        ]

    def test_readonly_surface_and_constructor_validation(self) -> None:
        public_attrs = [a for a in dir(ManusHandInput) if not a.startswith("_")]
        for forbidden in (
            "haptic",
            "vibrat",
            "torque",
            "force",
            "publish",
            "write",
            "send",
        ):
            assert not any(forbidden in attr.lower() for attr in public_attrs), (
                f"ManusHandInput exposes forbidden attribute in {public_attrs}"
            )

        with pytest.raises(ValueError, match="transport"):
            ManusHandInput(transport="bluetooth")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stale_timeout_s"):
            ManusHandInput(stale_timeout_s=0.0)
        with pytest.raises(ValueError, match="hand side"):
            ManusHandInput(sides=("middle",))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="zmq_endpoint"):
            ManusHandInput(zmq_endpoint="  ")
        with pytest.raises(ValueError, match="calibration_dir"):
            ManusHandInput(calibration_dir="")
