from __future__ import annotations

import builtins
from collections.abc import Mapping
from dataclasses import dataclass
import sys
import types
from typing import Any

import numpy as np
import pytest

from stator_teleop.core import MANUS_25_KEYPOINT_NAMES, ArmSide, HumanHandFrame
from stator_teleop.inputs.litchi_glove import (
    MEDIAPIPE_21_KEYPOINT_NAMES,
    LitchiGloveHandInput,
    mediapipe21_to_manus25,
    normalize_glove_skeleton,
)


def _block_import(monkeypatch: pytest.MonkeyPatch, blocked_name: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, blocked_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


def _make_mp21(offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    for i in range(21):
        pts[i] = [0.01 * i, 0.02 * i, 0.005 * i]
    return pts + np.asarray(offset, dtype=np.float64)


def _make_manus25(offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    pts = np.zeros((25, 3), dtype=np.float64)
    for i in range(25):
        pts[i] = [0.008 * i, 0.015 * i, -0.004 * i]
    return pts + np.asarray(offset, dtype=np.float64)


def _unit_quats(n: int) -> np.ndarray:
    quats = np.zeros((n, 4), dtype=np.float64)
    quats[:, 3] = 1.0
    for i in range(n):
        angle = 0.02 * i
        quats[i, 2] = np.sin(angle)
        quats[i, 3] = np.cos(angle)
    return quats


@dataclass
class _GloveFrameObj:
    positions: np.ndarray
    orientations_xyzw: np.ndarray | None = None
    timestamp_s: float | None = None
    schema_id: str | None = None


class _MockGloveReader:
    def __init__(self, frame: Any = None, *, fail_on_read: bool = False) -> None:
        self.frame = frame
        self.fail_on_read = fail_on_read
        self.started = False
        self.closed = False
        self.close_calls = 0
        self.read_calls = 0

    def start(self) -> None:
        self.started = True

    def read(self) -> Any:
        self.read_calls += 1
        if self.fail_on_read:
            raise OSError("usb read timeout")
        return self.frame

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1


class TestMediaPipe21ToManus25:
    def test_exact_indexing_wrist_shift_and_metacarpal_interpolation(self) -> None:
        assert len(MEDIAPIPE_21_KEYPOINT_NAMES) == 21
        assert len(MANUS_25_KEYPOINT_NAMES) == 25

        world_offset = (1.5, -0.4, 0.8)
        pts_21 = _make_mp21(offset=world_offset)
        rel_21 = pts_21 - pts_21[0]

        pts_25 = mediapipe21_to_manus25(pts_21)
        assert pts_25.shape == (25, 3)
        assert pts_25.dtype == np.float64

        # Wrist shifted to exact origin
        np.testing.assert_allclose(pts_25[0], [0.0, 0.0, 0.0], atol=1e-12)
        assert MANUS_25_KEYPOINT_NAMES[0] == "wrist"

        # Thumb maps (1, 2, 3, 4) -> (1, 2, 3, 4)
        np.testing.assert_allclose(pts_25[1:5], rel_21[1:5], atol=1e-12)

        # Each of the 4 fingers gets 0.35*wrist + 0.65*mcp followed by (mcp, pip, dip, tip)
        finger_slots = (
            ("index", 5, 5),
            ("middle", 10, 9),
            ("ring", 15, 13),
            ("pinky", 20, 17),
        )
        for finger_name, manus_start, mp_start in finger_slots:
            assert MANUS_25_KEYPOINT_NAMES[manus_start] == f"{finger_name}_metacarpal"
            expected_meta = 0.35 * rel_21[0] + 0.65 * rel_21[mp_start]
            np.testing.assert_allclose(pts_25[manus_start], expected_meta, atol=1e-12)
            np.testing.assert_allclose(
                pts_25[manus_start + 1 : manus_start + 5],
                rel_21[mp_start : mp_start + 4],
                atol=1e-12,
            )

    @pytest.mark.parametrize(
        "bad_shape",
        [(20, 3), (25, 3), (21, 2), (21, 4), (63,), (1, 21, 3)],
    )
    def test_shape_validation(self, bad_shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="shape"):
            mediapipe21_to_manus25(np.zeros(bad_shape, dtype=np.float64))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_non_finite_rejection(self, bad_val: float) -> None:
        pts = _make_mp21()
        pts[7, 1] = bad_val
        with pytest.raises(ValueError, match="finite"):
            mediapipe21_to_manus25(pts)


class TestNormalizeGloveSkeleton:
    def test_25_point_world_space_normalization_and_mm_scaling(self) -> None:
        pts_mm = _make_manus25(offset=(0.5, 0.2, 1.0)) * 1000.0
        ori_25 = _unit_quats(25)

        frame = normalize_glove_skeleton(
            pts_mm,
            side="right",
            stamp_s=42.5,
            orientations_xyzw=ori_25,
            scale_to_meters=0.001,
        )

        assert isinstance(frame, HumanHandFrame)
        assert frame.is_valid()
        assert frame.side == "right"
        assert frame.stamp_s == 42.5
        assert frame.frame_id == "wrist"
        assert frame.schema_id == "litchi_glove_v1"
        assert frame.keypoint_names == MANUS_25_KEYPOINT_NAMES
        assert frame.positions.shape == (25, 3)
        assert frame.positions.flags.writeable is False
        assert frame.orientations_xyzw is not None
        assert frame.orientations_xyzw.flags.writeable is False

        expected = _make_manus25() - _make_manus25()[0]
        np.testing.assert_allclose(frame.positions[0], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(frame.positions, expected, atol=1e-12)
        np.testing.assert_allclose(frame.orientations_xyzw, ori_25, atol=1e-12)

    def test_21_point_normalization_with_scaling_and_21_orientations(self) -> None:
        pts_mm = _make_mp21(offset=(0.25, -0.1, 0.3)) * 1000.0
        ori_21 = _unit_quats(21)

        frame = normalize_glove_skeleton(
            pts_mm,
            side="left",
            stamp_s=12.0,
            orientations_xyzw=ori_21,
            scale_to_meters=0.001,
            schema_id="litchi_glove_mp21_v1",
        )

        assert frame.is_valid()
        assert frame.side == "left"
        assert frame.schema_id == "litchi_glove_mp21_v1"
        expected_pos = mediapipe21_to_manus25(_make_mp21())
        np.testing.assert_allclose(frame.positions, expected_pos, atol=1e-12)
        assert frame.orientations_xyzw is not None
        assert frame.orientations_xyzw.shape == (25, 4)
        np.testing.assert_allclose(frame.orientations_xyzw[0:5], ori_21[0:5])
        np.testing.assert_allclose(frame.orientations_xyzw[5], ori_21[0])
        np.testing.assert_allclose(frame.orientations_xyzw[6:10], ori_21[5:9])

    def test_rejects_nan_and_invalid_arguments(self) -> None:
        pts_25 = _make_manus25()
        pts_nan = pts_25.copy()
        pts_nan[3, 2] = np.nan
        with pytest.raises(ValueError, match="finite"):
            normalize_glove_skeleton(pts_nan, side="left", stamp_s=1.0)

        with pytest.raises(ValueError, match="shape"):
            normalize_glove_skeleton(
                np.zeros((18, 3)),
                side="left",
                stamp_s=1.0,
            )

        with pytest.raises(ValueError, match="side"):
            normalize_glove_skeleton(
                pts_25,
                side="center",  # type: ignore[arg-type]
                stamp_s=1.0,
            )

        with pytest.raises(ValueError, match="stamp_s"):
            normalize_glove_skeleton(pts_25, side="left", stamp_s=float("nan"))

        with pytest.raises(ValueError, match="scale_to_meters"):
            normalize_glove_skeleton(
                pts_25, side="left", stamp_s=1.0, scale_to_meters=0.0
            )

        with pytest.raises(ValueError, match="schema_id"):
            normalize_glove_skeleton(pts_25, side="left", stamp_s=1.0, schema_id="")

        with pytest.raises(ValueError, match="incompatible"):
            normalize_glove_skeleton(
                pts_25,
                side="left",
                stamp_s=1.0,
                orientations_xyzw=_unit_quats(21),
            )

        bad_ori = _unit_quats(25)
        bad_ori[2, 0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            normalize_glove_skeleton(
                pts_25,
                side="left",
                stamp_s=1.0,
                orientations_xyzw=bad_ori,
            )


class TestLitchiGloveHandInput:
    def test_accepts_21pt_and_25pt_arrays_dicts_and_objects(self) -> None:
        seen_configs: dict[ArmSide, dict[str, Any]] = {}
        left_reader = _MockGloveReader(
            frame=_make_mp21(offset=(0.3, 0.2, 0.1)) * 1000.0
        )
        right_reader = _MockGloveReader(
            frame={
                "positions": _make_manus25(offset=(-0.2, 0.1, 0.4)) * 1000.0,
                "orientations_xyzw": _unit_quats(25),
                "timestamp_s": 10.0,
            }
        )

        def factory(side: ArmSide, cfg: Mapping[str, Any]) -> _MockGloveReader:
            seen_configs[side] = dict(cfg)
            return left_reader if side == "left" else right_reader

        adapter = LitchiGloveHandInput(
            sides=("left", "right"),
            device_configs={
                "left": {"port": "/dev/ttyUSB0"},
                "right": {"port": "/dev/ttyUSB1"},
            },
            scale_to_meters=0.001,
            stale_timeout_s=0.25,
            reader_factory=factory,
            background=False,
        )
        assert adapter.name == "litchi_glove"
        assert adapter.poll(10.0) == {}  # before start()

        adapter.start()
        assert left_reader.started is True
        assert right_reader.started is True
        assert seen_configs == {
            "left": {"port": "/dev/ttyUSB0"},
            "right": {"port": "/dev/ttyUSB1"},
        }

        frames = adapter.poll(10.05)
        assert set(frames) == {"left", "right"}
        assert frames["left"].is_valid()
        assert frames["left"].stamp_s == 10.05
        np.testing.assert_allclose(
            frames["left"].positions,
            mediapipe21_to_manus25(_make_mp21()),
            atol=1e-12,
        )
        assert frames["right"].is_valid()
        assert frames["right"].stamp_s == 10.0
        assert frames["right"].orientations_xyzw is not None
        np.testing.assert_allclose(
            frames["right"].positions,
            _make_manus25() - _make_manus25()[0],
            atol=1e-12,
        )

        # Switch left reader to dataclass/object payload with 25-pt positions
        left_reader.frame = _GloveFrameObj(
            positions=_make_manus25(offset=(0.1, 0.1, 0.1)) * 1000.0,
            orientations_xyzw=_unit_quats(25),
            timestamp_s=10.10,
            schema_id="litchi_glove_obj_v1",
        )
        frames_obj = adapter.poll(10.12)
        assert frames_obj["left"].stamp_s == 10.10
        assert frames_obj["left"].schema_id == "litchi_glove_obj_v1"
        assert frames_obj["left"].orientations_xyzw is not None

        adapter.close()
        adapter.close()  # idempotent
        assert left_reader.closed is True
        assert right_reader.closed is True
        assert left_reader.close_calls == 1
        assert right_reader.close_calls == 1
        assert adapter.poll(10.2) == {}

    def test_stale_timeout_expiry_on_none_and_frozen_timestamps(self) -> None:
        left_reader = _MockGloveReader(frame=_make_mp21())
        right_reader = _MockGloveReader(
            frame={"positions": _make_manus25(), "timestamp_s": 1_700_000_000.0}
        )

        adapter = LitchiGloveHandInput(
            sides=("left", "right"),
            stale_timeout_s=0.25,
            reader_factory=lambda side, _cfg: (
                left_reader if side == "left" else right_reader
            ),
            background=False,
        )
        adapter.start()

        # t = 1.00: both sides fresh
        res0 = adapter.poll(1.00)
        assert set(res0) == {"left", "right"}

        # t = 1.20 (dt = 0.20 <= 0.25): left returns None, right has frozen wall-clock timestamp -> cached still valid
        left_reader.frame = None
        res1 = adapter.poll(1.20)
        assert set(res1) == {"left", "right"}
        assert res1["left"].stamp_s == 1.00
        assert res1["right"].stamp_s == 1_700_000_000.0

        # t = 1.26 (dt = 0.26 > 0.25): both sides expire
        res2 = adapter.poll(1.26)
        assert res2 == {}

        # Still frozen right timestamp stays expired on subsequent poll
        assert adapter.poll(1.30) == {}

        # Advancing right timestamp and new left array recover immediately
        left_reader.frame = _make_mp21()
        right_reader.frame = {
            "positions": _make_manus25(),
            "timestamp_s": 1_700_000_000.35,
        }
        res3 = adapter.poll(1.35)
        assert set(res3) == {"left", "right"}
        assert res3["left"].stamp_s == 1.35
        assert res3["right"].stamp_s == 1_700_000_000.35

        # Already-old monotonic timestamp is rejected immediately
        right_reader.frame = {"positions": _make_manus25(), "timestamp_s": 0.5}
        res4 = adapter.poll(1.40)
        assert set(res4) == {"left"}

        adapter.close()

    def test_bad_frame_resilience_does_not_crash_loop_or_block_other_side(self) -> None:
        good_25 = _make_manus25()
        nan_25 = good_25.copy()
        nan_25[4, 0] = np.nan
        inf_21 = _make_mp21()
        inf_21[0, 2] = np.inf

        left_reader = _MockGloveReader(frame=good_25)
        right_reader = _MockGloveReader(frame=good_25)

        adapter = LitchiGloveHandInput(
            sides=("left", "right"),
            stale_timeout_s=0.25,
            reader_factory=lambda side, _cfg: (
                left_reader if side == "left" else right_reader
            ),
            background=False,
        )
        adapter.start()

        assert set(adapter.poll(1.0)) == {"left", "right"}

        # NaN array on left: left dropped, right still emitted
        left_reader.frame = nan_25
        res_nan = adapter.poll(1.02)
        assert list(res_nan) == ["right"]

        # Inf 21-pt array on left
        left_reader.frame = inf_21
        assert list(adapter.poll(1.04)) == ["right"]

        # Malformed dict missing 'positions'
        left_reader.frame = {"timestamp_s": 1.06}
        assert list(adapter.poll(1.06)) == ["right"]

        # Non-finite timestamp_s
        left_reader.frame = {"positions": good_25, "timestamp_s": float("nan")}
        assert list(adapter.poll(1.08)) == ["right"]

        # Reader raises exception
        left_reader.fail_on_read = True
        assert list(adapter.poll(1.10)) == ["right"]

        # Non-finite now_s returns empty safely
        assert adapter.poll(float("nan")) == {}

        # Recovers cleanly on next valid frame
        left_reader.fail_on_read = False
        left_reader.frame = _make_mp21()
        res_recovered = adapter.poll(1.12)
        assert set(res_recovered) == {"left", "right"}

        adapter.close()

    def test_callable_and_poll_reader_variants_and_start_rollback(self) -> None:
        pts_21 = _make_mp21()

        class _PollReader:
            def __init__(self) -> None:
                self.stopped = False

            def poll(self, now_s: float) -> dict[str, Any]:
                return {"positions": pts_21, "timestamp_s": now_s}

            def stop(self) -> None:
                self.stopped = True

        poll_reader = _PollReader()
        adapter = LitchiGloveHandInput(
            sides=("left", "right"),
            reader_factory=lambda side, _cfg: (
                poll_reader if side == "left" else (lambda: _make_manus25())
            ),
            background=False,
        )
        adapter.start()
        frames = adapter.poll(5.0)
        assert set(frames) == {"left", "right"}
        assert frames["left"].stamp_s == 5.0
        adapter.close()
        assert poll_reader.stopped is True

        # Start rollback closes first reader if second side fails to open
        first_reader = _MockGloveReader()

        def failing_factory(side: ArmSide, _cfg: Mapping[str, Any]) -> Any:
            if side == "left":
                return first_reader
            raise RuntimeError("right glove disconnected")

        rollback_adapter = LitchiGloveHandInput(
            sides=("left", "right"),
            reader_factory=failing_factory,
        )
        with pytest.raises(RuntimeError, match="right glove disconnected"):
            rollback_adapter.start()
        assert first_reader.closed is True
        assert rollback_adapter.poll(1.0) == {}

    def test_missing_sdk_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "litchi_glove_sdk")
        adapter = LitchiGloveHandInput(sides=("left",))
        with pytest.raises(RuntimeError, match="litchi-glove-sdk"):
            adapter.start()

    def test_lazy_sdk_import_opens_reader_when_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened: list[tuple[ArmSide, dict[str, Any]]] = []
        mock_reader = _MockGloveReader(frame=_make_manus25())

        fake_sdk = types.ModuleType("litchi_glove_sdk")

        def open_reader(*, side: ArmSide, **kwargs: Any) -> _MockGloveReader:
            opened.append((side, kwargs))
            return mock_reader

        fake_sdk.open_reader = open_reader  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "litchi_glove_sdk", fake_sdk)

        adapter = LitchiGloveHandInput(
            sides=("right",),
            device_configs={"right": {"baudrate": 921600}},
            background=False,
        )
        adapter.start()
        assert opened == [("right", {"baudrate": 921600})]
        frames = adapter.poll(2.0)
        assert list(frames) == ["right"]
        adapter.close()
        assert mock_reader.closed is True

    def test_readonly_surface_and_constructor_validation(self) -> None:
        public_attrs = [a for a in dir(LitchiGloveHandInput) if not a.startswith("_")]
        for forbidden in (
            "haptic",
            "vibrat",
            "torque",
            "force",
            "feedback",
            "publish",
            "write",
            "send",
            "motor",
            "actuator",
        ):
            assert not any(forbidden in attr.lower() for attr in public_attrs), (
                f"LitchiGloveHandInput exposes forbidden attribute in {public_attrs}"
            )
        assert set(public_attrs) == {"name", "start", "poll", "close"}

        with pytest.raises(ValueError, match="scale_to_meters"):
            LitchiGloveHandInput(scale_to_meters=-1.0)
        with pytest.raises(ValueError, match="stale_timeout_s"):
            LitchiGloveHandInput(stale_timeout_s=0.0)
        with pytest.raises(ValueError, match="Unknown hand side"):
            LitchiGloveHandInput(sides=("middle",))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="device_configs"):
            LitchiGloveHandInput(device_configs={"middle": {}})  # type: ignore[dict-item]
