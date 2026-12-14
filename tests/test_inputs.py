from __future__ import annotations

import builtins
from collections.abc import Callable
from dataclasses import dataclass
import errno
import json
import math
import os
import queue
import sys
import threading
from typing import Any

import pytest

from stator_teleop.core import SHARPA_UNPREFIXED_JOINTS
from stator_teleop.inputs import (
    COLLEAGUE_KEYBOARD_KEY_MAP,
    COLLEAGUE_PEDAL_KEYCODE_MAP,
    DEFAULT_KEYBOARD_KEY_MAP,
    DEFAULT_PEDAL_KEYCODE_MAP,
    DEFAULT_PICO_BUTTON_MAP,
    ArmInputAdapter,
    AvatarExoHandInput,
    HandInputAdapter,
    KeyboardTriggerSource,
    PicoArmInput,
    PicoTriggerSource,
    ScriptedTriggerSource,
    SyntheticArmInput,
    SyntheticHandInput,
    TriggerSource,
    UsbPedalTriggerSource,
    create_trigger_source,
    list_trigger_sources,
)
from stator_teleop.mapping import openxr_to_torso_pose


def _block_import(monkeypatch: pytest.MonkeyPatch, blocked_name: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, blocked_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


class TestSyntheticArmInput:
    def test_circular_motion_matches_formula(self) -> None:
        adapter = SyntheticArmInput(
            sides=("left", "right"),
            radius=0.04,
            period_s=8.0,
            yaw=0.2,
            frame_id="torso",
            gripped=True,
        )
        assert adapter.name == "synthetic_arm"
        adapter.start()

        # t0 = 10.0 -> phase = 0
        s0 = adapter.poll(10.0)
        assert set(s0) == {"left", "right"}
        p0 = s0["left"].pose
        assert p0.frame_id == "torso"
        assert math.isclose(p0.x, 0.04, abs_tol=1e-12)
        assert math.isclose(p0.y, 0.0, abs_tol=1e-12)
        assert math.isclose(p0.z, 0.0, abs_tol=1e-12)
        assert math.isclose(p0.qz, 0.0, abs_tol=1e-12)
        assert math.isclose(p0.qw, 1.0, abs_tol=1e-12)
        assert s0["left"].gripped is True
        assert s0["left"].raw_grip == 1.0
        assert s0["left"].stamp_s == 10.0

        # Quarter period: elapsed = 2.0 -> phase = pi/2
        s1 = adapter.poll(12.0)
        p1 = s1["right"].pose
        assert math.isclose(p1.x, 0.0, abs_tol=1e-12)
        assert math.isclose(p1.y, 0.0, abs_tol=1e-12)
        assert math.isclose(p1.z, 0.04, abs_tol=1e-12)
        assert math.isclose(p1.qz, math.sin(0.1), abs_tol=1e-12)
        assert math.isclose(p1.qw, math.cos(0.1), abs_tol=1e-12)

        # Restart resets t0
        adapter.close()
        adapter.start()
        s_restart = adapter.poll(50.0)
        assert math.isclose(s_restart["left"].pose.x, 0.04, abs_tol=1e-12)
        assert math.isclose(s_restart["left"].pose.z, 0.0, abs_tol=1e-12)

    def test_single_side_ungripped_and_validation(self) -> None:
        adapter = SyntheticArmInput(sides=("left",), gripped=False, frame_id="base")
        samples = adapter.poll(1.0)
        assert list(samples) == ["left"]
        assert samples["left"].gripped is False
        assert samples["left"].raw_grip == 0.0
        assert samples["left"].pose.frame_id == "base"
        assert adapter.poll(float("nan")) == {}

        with pytest.raises(ValueError):
            SyntheticArmInput(period_s=0.0)
        with pytest.raises(ValueError):
            SyntheticArmInput(radius=-0.1)
        with pytest.raises(ValueError):
            SyntheticArmInput(frame_id="")
        with pytest.raises(ValueError):
            SyntheticArmInput(sides=("center",))  # type: ignore[arg-type]


class TestSyntheticHandInput:
    def test_smooth_non_negative_wave_and_abduction_zeroed(self) -> None:
        adapter = SyntheticHandInput(
            sides=("left", "right"),
            amplitude=0.4,
            period_s=4.0,
        )
        assert adapter.name == "synthetic_hand"
        adapter.start()

        # elapsed = 0 -> wave = 0
        s0 = adapter.poll(5.0)
        assert set(s0) == {"left", "right"}
        assert s0["left"].joint_names == SHARPA_UNPREFIXED_JOINTS
        assert len(s0["left"].positions) == 22
        assert all(math.isclose(v, 0.0, abs_tol=1e-12) for v in s0["left"].positions)

        # elapsed = 2.0 (half period) -> wave = amplitude = 0.4
        s_peak = adapter.poll(7.0)
        for name, val in zip(
            s_peak["right"].joint_names, s_peak["right"].positions, strict=True
        ):
            if name.endswith("_AA"):
                assert val == 0.0
            else:
                assert math.isclose(val, 0.4, abs_tol=1e-12)

        # elapsed = 1.0 (quarter period) -> wave = 0.2
        s_mid = adapter.poll(6.0)
        for name, val in zip(
            s_mid["left"].joint_names, s_mid["left"].positions, strict=True
        ):
            assert val >= 0.0
            expected = 0.0 if name.endswith("_AA") else 0.2
            assert math.isclose(val, expected, abs_tol=1e-12)

        # Validation
        assert adapter.poll(float("inf")) == {}
        with pytest.raises(ValueError):
            SyntheticHandInput(amplitude=-0.1)
        with pytest.raises(ValueError):
            SyntheticHandInput(period_s=0.0)


class _MockPicoSDK:
    def __init__(self) -> None:
        self.inited = False
        self.closed = False
        self.init_calls = 0
        self.close_calls = 0
        self.stamp_ns = 0
        self.left_pose: Any = [0.1, 1.2, -0.4, 0.0, 0.0, 0.0, 1.0]
        self.right_pose: Any = [-0.1, 1.2, -0.4, 0.0, 0.0, 0.0, 1.0]
        self.headset_pose: Any = [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.left_grip: float | None = 0.0
        self.right_grip: float | None = 0.0
        self.left_trigger: float | None = None
        self.right_trigger: float | None = None
        self.a_button = False
        self.b_button = False
        self.x_button = False
        self.y_button = False

    def init(self) -> None:
        self.inited = True
        self.init_calls += 1

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    def get_time_stamp_ns(self) -> int:
        return self.stamp_ns

    def get_headset_pose(self) -> Any:
        return self.headset_pose

    def get_left_controller_pose(self) -> Any:
        return self.left_pose

    def get_right_controller_pose(self) -> Any:
        return self.right_pose

    def get_left_grip(self) -> float | None:
        return self.left_grip

    def get_right_grip(self) -> float | None:
        return self.right_grip

    def get_left_trigger(self) -> float | None:
        return self.left_trigger

    def get_right_trigger(self) -> float | None:
        return self.right_trigger

    def get_A_button(self) -> bool:
        return self.a_button

    def get_B_button(self) -> bool:
        return self.b_button

    def get_X_button(self) -> bool:
        return self.x_button

    def get_Y_button(self) -> bool:
        return self.y_button


class TestPicoArmInput:
    def test_fresh_frame_openxr_transform_and_lifecycle(self) -> None:
        sdk = _MockPicoSDK()
        sdk.stamp_ns = 1_000_000
        sdk.left_pose = [0.2, 1.3, -0.5, 0.1, -0.2, 0.3, 0.95]
        sdk.left_grip = 0.1
        sdk.right_grip = 0.1

        adapter = PicoArmInput(sdk=sdk, sides=("left", "right"), operator_frame="torso")
        assert adapter.name == "pico"
        adapter.start()
        assert sdk.inited is True
        assert sdk.init_calls == 1

        samples = adapter.poll(10.0)
        assert set(samples) == {"left", "right"}
        expected_left = openxr_to_torso_pose(sdk.left_pose, frame_id="torso")
        assert samples["left"].pose == expected_left
        assert samples["left"].gripped is False
        assert samples["left"].raw_grip == 0.1
        assert samples["left"].stamp_s == 10.0

        adapter.close()
        adapter.close()  # idempotent
        assert sdk.closed is True
        assert sdk.close_calls == 1

    def test_cached_frame_skip_preserves_hysteresis_and_stale_timeout_resets(
        self,
    ) -> None:
        sdk = _MockPicoSDK()
        adapter = PicoArmInput(
            sdk=sdk,
            sides=("left",),
            low=0.35,
            high=0.65,
            stale_timeout_s=0.2,
        )
        adapter.start()

        # No frame yet (stamp_ns == 0)
        assert adapter.poll(1.0) == {}

        # Frame 1: release grip below low -> arms hysteresis
        sdk.stamp_ns = 100
        sdk.left_grip = 0.1
        s1 = adapter.poll(1.00)
        assert s1["left"].gripped is False

        # Frame 2: squeeze above high -> gripped True
        sdk.stamp_ns = 200
        sdk.left_grip = 0.9
        s2 = adapter.poll(1.02)
        assert s2["left"].gripped is True

        # Cached frame within stale_timeout_s (0.05s <= 0.2s): returns cached sample
        # with its original fresh stamp_s without resetting hysteresis.
        s_cached = adapter.poll(1.07)
        assert set(s_cached) == {"left"}
        assert s_cached["left"].gripped is True
        assert s_cached["left"].stamp_s == pytest.approx(1.02)

        # Frame 3: fresh stamp with deadband grip (0.5) stays gripped True
        sdk.stamp_ns = 300
        sdk.left_grip = 0.5
        s3 = adapter.poll(1.10)
        assert s3["left"].gripped is True

        # Cached frame past stale_timeout_s (1.35 - 1.10 = 0.25 > 0.2): marks stale
        s_stale = adapter.poll(1.35)
        assert s_stale == {}

        # Frame 4: fresh stamp with high grip (0.9) is NOT gripped until released below low
        sdk.stamp_ns = 400
        sdk.left_grip = 0.9
        s4 = adapter.poll(1.36)
        assert s4["left"].gripped is False

        # Frame 5: release below low, then Frame 6: squeeze above high -> re-engages
        sdk.stamp_ns = 500
        sdk.left_grip = 0.2
        assert adapter.poll(1.38)["left"].gripped is False
        sdk.stamp_ns = 600
        sdk.left_grip = 0.8
        assert adapter.poll(1.40)["left"].gripped is True

    def test_untracked_side_omitted_without_blocking_other_side(self) -> None:
        sdk = _MockPicoSDK()
        sdk.stamp_ns = 100
        sdk.left_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # invalid zero quat
        sdk.right_pose = [0.0, 1.0, -0.5, 0.0, 0.0, 0.0, 1.0]
        sdk.right_grip = 0.1

        adapter = PicoArmInput(sdk=sdk, sides=("left", "right"))
        adapter.start()
        samples = adapter.poll(2.0)
        assert list(samples) == ["right"]
        assert samples["right"].pose.is_valid()

    def test_missing_sdk_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "xrobotoolkit_sdk")
        adapter = PicoArmInput(sdk=None)
        with pytest.raises(RuntimeError, match="xrobotoolkit_sdk"):
            adapter.start()

    def test_heading_calibration_gates_poses_rotates_yaw_and_recalibrates(self) -> None:
        sdk = _MockPicoSDK()
        # OpenXR rotation of +90 deg around OpenXR +Y (up) maps to +90 deg torso yaw (+Z).
        # openxr_to_torso_pose maps (qx, qy, qz, qw) -> (-qz, -qx, qy, qw).
        q_yaw90_openxr = [0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)]
        sdk.headset_pose = [0.0, 1.6, 0.0, *q_yaw90_openxr]
        # Controller at torso (0.0, 0.5, 1.2) -> OpenXR (-0.5, 1.2, 0.0)
        sdk.left_pose = [-0.5, 1.2, 0.0, *q_yaw90_openxr]
        sdk.right_pose = [-0.5, 1.2, 0.0, *q_yaw90_openxr]
        sdk.left_grip = 0.0
        sdk.right_grip = 0.0

        plain = PicoArmInput(sdk=sdk, calibrate_heading=False)
        assert plain.heading_ready is True

        adapter = PicoArmInput(sdk=sdk, sides=("left", "right"), calibrate_heading=True)
        assert adapter.heading_ready is False
        adapter.start()

        # Frame 1: idle -> still uncalibrated, returns {}
        sdk.stamp_ns = 100
        assert adapter.poll(1.0) == {}
        assert adapter.heading_ready is False

        # Frame 2: press A -> captured, awaiting release, returns {}
        sdk.stamp_ns = 200
        sdk.a_button = True
        assert adapter.poll(1.02) == {}
        assert adapter.heading_ready is False

        # Frame 3: release A with neutral grips -> ready and emits calibrated poses
        sdk.stamp_ns = 300
        sdk.a_button = False
        samples = adapter.poll(1.04)
        assert adapter.heading_ready is True
        assert set(samples) == {"left", "right"}
        # Torso (0.0, 0.5, 1.2) rotated by -90 deg around Z -> (0.5, 0.0, 1.2)
        assert samples["left"].pose.x == pytest.approx(0.5, abs=1e-6)
        assert samples["left"].pose.y == pytest.approx(0.0, abs=1e-6)
        assert samples["left"].pose.z == pytest.approx(1.2, abs=1e-6)
        assert samples["left"].gripped is False

        # Frame 4: squeeze grip -> gripped True
        sdk.stamp_ns = 400
        sdk.left_grip = 0.9
        assert adapter.poll(1.06)["left"].gripped is True

        # Frame 5: press B -> clears heading and resets grip hysteresis
        sdk.stamp_ns = 500
        sdk.b_button = True
        assert adapter.poll(1.08) == {}
        assert adapter.heading_ready is False

        # Frame 6-8: release B & grips, look straight ahead (yaw 0), press & release B
        sdk.headset_pose = [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]
        sdk.left_grip = 0.0
        sdk.stamp_ns = 600
        sdk.b_button = False
        assert adapter.poll(1.10) == {}
        sdk.stamp_ns = 700
        sdk.b_button = True
        assert adapter.poll(1.12) == {}
        sdk.stamp_ns = 800
        sdk.b_button = False
        recal_samples = adapter.poll(1.14)
        assert adapter.heading_ready is True
        # Now yaw=0 -> torso (0.0, 0.5, 1.2) stays unchanged
        assert recal_samples["left"].pose.x == pytest.approx(0.0, abs=1e-6)
        assert recal_samples["left"].pose.y == pytest.approx(0.5, abs=1e-6)
        adapter.close()
        assert adapter.heading_ready is False

    def test_pico_jitter_within_timeout_keeps_session_engaged_without_stop(
        self,
    ) -> None:
        from stator_teleop.core import (
            ArmMappingConfig,
            Pose,
            RobotStateSnapshot,
            SessionConfig,
            get_profile,
        )
        from stator_teleop.session import TeleopSession

        class _FakeSink:
            def __init__(self) -> None:
                self.stops: list[tuple[str, tuple[str, ...]]] = []
                self.servos: int = 0

            def connect(self) -> None:
                return None

            def close(self) -> None:
                return None

            def check_capabilities(
                self, arm_groups, hand_groups, *, arm_spaces=None
            ) -> dict[str, object]:
                return {"ok": True, "issues": [], "warnings": [], "tools": []}

            def acquire_lease(
                self, *, resource="body", mode="exclusive", stop_on_takeover=True
            ) -> int:
                return 1

            def release_lease(self, *, resource="body") -> None:
                return None

            def observe(self, arm_groups, hand_groups) -> RobotStateSnapshot:
                return RobotStateSnapshot(
                    arm_poses={g: Pose("torso", 0.5, 0.0, 0.2) for g in arm_groups},
                    hand_positions={},
                    stamp_s=1.0,
                )

            def start_servo(self, groups, *, ttl_s: float) -> None:
                return None

            def send_servo(self, command) -> None:
                self.servos += 1

            def stop(self, level="controlled_stop", groups=None) -> None:
                self.stops.append((level, tuple(groups or ())))

            def start_recording(self, **kwargs):
                return {"ok": True, "run_id": "test"}

            def stop_recording(self, **kwargs):
                return {"ok": True}

            def cancel_recording(self, **kwargs):
                return {"ok": True}

            def mark_event(self, **kwargs):
                return {"ok": True}

            def stream_sidecar(self, **kwargs):
                return {"ok": True}

        sdk = _MockPicoSDK()
        sdk.stamp_ns = 100
        sdk.left_grip = 0.0
        sdk.right_grip = 0.0

        arm_input = PicoArmInput(
            sdk=sdk,
            sides=("left", "right"),
            stale_timeout_s=0.35,
        )
        sink = _FakeSink()
        profile = get_profile("tianji-wuji")
        cfg = SessionConfig(
            rate_hz=60.0,
            arm_mapping=ArmMappingConfig(
                operator_frame="torso",
                input_timeout_s=0.35,
            ),
        )
        session = TeleopSession(profile, cfg, sink, arm_input=arm_input)  # type: ignore[arg-type]
        session.start()

        # Frame 1: grips released -> arms hysteresis
        session.step(now_s=1.00)
        # Frame 2: squeeze right grip -> engages right_arm
        sdk.stamp_ns = 200
        sdk.right_grip = 1.0
        session.step(now_s=1.02)
        assert session.arm_states["right"] == "engaged"
        assert sink.stops == []

        # Simulate 60 Hz ticks across a 280ms PICO jitter spike (no new stamp_ns)
        for step_idx in range(1, 17):  # 1.02 + 0.272 = 1.292 (gap 0.272 <= 0.35)
            session.step(now_s=1.02 + step_idx * 0.017)
            assert session.arm_states["right"] == "engaged"
            assert sink.stops == []

        # Fresh frame arrives at 1.30 (280ms after 1.02): stays engaged with zero stops
        sdk.stamp_ns = 300
        sdk.right_grip = 1.0
        session.step(now_s=1.30)
        assert session.arm_states["right"] == "engaged"
        assert sink.stops == []
        assert sink.servos >= 17

        # True disconnect (> 0.35s without fresh frame) DOES pause and trigger controlled_stop
        session.step(now_s=1.70)
        assert session.arm_states["right"] == "paused"
        assert sink.stops == [("controlled_stop", ("right_arm",))]
        session.close()

    def test_pico_reconnect_fires_after_prolonged_silence(self) -> None:
        sdk = _MockPicoSDK()
        sdk.stamp_ns = 0
        adapter = PicoArmInput(
            sdk=sdk,
            sides=("left",),
            stale_timeout_s=0.35,
            reconnect_interval_s=3.0,
        )
        adapter.start()
        assert sdk.init_calls == 1
        assert sdk.close_calls == 0

        # First stale poll records reconnect timer baseline
        assert adapter.poll(10.0) == {}
        assert sdk.init_calls == 1
        # Before 3.0s elapsed: no reconnect
        assert adapter.poll(12.5) == {}
        assert sdk.init_calls == 1
        # At >= 3.0s elapsed: triggers close() + init()
        assert adapter.poll(13.1) == {}
        assert sdk.close_calls == 1
        assert sdk.init_calls == 2
        adapter.close()

    def test_ignore_grip_allows_wrist_strapped_heading_calibration(self) -> None:
        sdk = _MockPicoSDK()
        adapter = PicoArmInput(
            sdk=sdk,
            sides=("left", "right"),
            calibrate_heading=True,
            ignore_grip=True,
        )
        adapter.start()

        # Both grip paddles continuously squeezed (wrist straps), yet heading cal succeeds.
        sdk.left_grip = 1.0
        sdk.right_grip = 1.0
        sdk.stamp_ns = 100
        assert adapter.poll(1.0) == {}
        assert not adapter.heading_ready

        sdk.stamp_ns = 200
        sdk.a_button = True
        assert adapter.poll(1.02) == {}

        sdk.stamp_ns = 300
        sdk.a_button = False
        samples = adapter.poll(1.04)
        assert adapter.heading_ready
        assert set(samples) == {"left", "right"}
        assert samples["left"].raw_grip == 0.0
        assert samples["left"].gripped is False
        assert samples["right"].raw_grip == 0.0
        assert samples["right"].gripped is False
        adapter.close()


class TestPicoTriggerSource:
    def test_rising_edge_startup_suppression_and_registry(self) -> None:
        assert "pico" in list_trigger_sources()
        assert DEFAULT_PICO_BUTTON_MAP == {
            "X": "record_toggle",
            "Y": "episode_discard",
        }

        sdk = _MockPicoSDK()
        src = create_trigger_source("pico", sdk=sdk)
        assert isinstance(src, PicoTriggerSource)
        assert src.name == "pico"
        src.start()
        assert sdk.init_calls == 1

        # No fresh frame yet (stamp_ns == 0)
        assert src.poll(1.0) == []

        # Frame 1: X held at startup -> suppressed; Y released -> armed
        sdk.stamp_ns = 100
        sdk.x_button = True
        sdk.y_button = False
        assert src.poll(1.02) == []

        # Cached frame -> empty
        assert src.poll(1.03) == []

        # Frame 2: X still held -> still suppressed; Y pressed -> emits episode_discard
        sdk.stamp_ns = 200
        sdk.y_button = True
        ev2 = src.poll(1.04)
        assert [(e.kind, e.side, e.source, dict(e.payload)) for e in ev2] == [
            ("episode_discard", None, "pico", {"button": "Y"})
        ]
        assert ev2[0].stamp_s == 1.04

        # Frame 3: Y stays held -> no repeat; X released -> arms X
        sdk.stamp_ns = 300
        sdk.x_button = False
        assert src.poll(1.06) == []

        # Frame 4: X pressed -> emits record_toggle
        sdk.stamp_ns = 400
        sdk.x_button = True
        sdk.y_button = False
        ev4 = src.poll(1.08)
        assert [(e.kind, dict(e.payload)) for e in ev4] == [
            ("record_toggle", {"button": "X"})
        ]

        src.close()
        assert sdk.close_calls == 1
        assert src.poll(1.10) == []

        with pytest.raises(ValueError, match="Unknown PICO button"):
            PicoTriggerSource(sdk=sdk, button_map={"NOPE": "stop"})

    def test_shared_sdk_refcount_between_arm_input_and_trigger_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_sdk = _MockPicoSDK()
        monkeypatch.setitem(sys.modules, "xrobotoolkit_sdk", fake_sdk)

        arm = PicoArmInput(sdk=None)
        trig = PicoTriggerSource(sdk=None)

        arm.start()
        assert fake_sdk.init_calls == 1
        assert fake_sdk.close_calls == 0

        trig.start()
        assert fake_sdk.init_calls == 1
        assert fake_sdk.close_calls == 0

        # Starting again on an already-started instance must not leak refcount
        arm.start()
        trig.start()
        assert fake_sdk.init_calls == 1

        trig.close()
        assert fake_sdk.close_calls == 0

        arm.close()
        assert fake_sdk.close_calls == 1

        # Idempotent extra closes do not double-close SDK
        arm.close()
        trig.close()
        assert fake_sdk.close_calls == 1

        # Re-starting acquires and initializes SDK cleanly again
        trig.start()
        assert fake_sdk.init_calls == 2
        trig.close()
        assert fake_sdk.close_calls == 2

    def test_trigger_missing_sdk_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "xrobotoolkit_sdk")
        src = PicoTriggerSource(sdk=None)
        with pytest.raises(RuntimeError, match="xrobotoolkit_sdk"):
            src.start()

    def test_left_trigger_hold_release_startup_suppression_and_stale_failsafe(
        self,
    ) -> None:
        sdk = _MockPicoSDK()
        src = PicoTriggerSource(sdk=sdk, stale_timeout_s=0.35)
        src.start()

        # Held at startup -> suppressed until released below low threshold.
        sdk.stamp_ns = 100
        sdk.left_trigger = 0.9
        assert src.poll(1.0) == []

        # Released -> armed (no release event because never active).
        sdk.stamp_ns = 200
        sdk.left_trigger = 0.1
        assert src.poll(1.02) == []

        # Squeezed past high threshold -> emits home_hold.
        sdk.stamp_ns = 300
        sdk.left_trigger = 0.8
        ev_hold = src.poll(1.04)
        assert [e.kind for e in ev_hold] == ["home_hold"]
        assert ev_hold[0].payload["trigger"] == "LEFT_TRIGGER"

        # Hysteresis deadband (0.5) stays held without emitting duplicates.
        sdk.stamp_ns = 400
        sdk.left_trigger = 0.5
        assert src.poll(1.06) == []

        # Released below low threshold -> emits home_release.
        sdk.stamp_ns = 500
        sdk.left_trigger = 0.2
        ev_rel = src.poll(1.08)
        assert [e.kind for e in ev_rel] == ["home_release"]

        # Re-squeeze then stall PICO stream past stale_timeout_s -> fail-safe home_release.
        sdk.stamp_ns = 600
        sdk.left_trigger = 0.9
        assert [e.kind for e in src.poll(1.10)] == ["home_hold"]
        assert src.poll(1.30) == []  # within stale timeout
        ev_stale = src.poll(1.50)  # > 0.35s stale
        assert [e.kind for e in ev_stale] == ["home_release"]
        assert ev_stale[0].payload["reason"] == "stale"
        src.close()


class _FakeZenohPayload:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def to_bytes(self) -> bytes:
        return self._data


class _FakeZenohSample:
    def __init__(self, data: bytes) -> None:
        self.payload = _FakeZenohPayload(data)


class _FakeSubscriber:
    def __init__(self, key: str, callback: Callable[[Any], None]) -> None:
        self.key = key
        self.callback = callback
        self.undeclared = False

    def undeclare(self) -> None:
        self.undeclared = True


class _FakeZenohSession:
    def __init__(self) -> None:
        self.subscribers: dict[str, _FakeSubscriber] = {}
        self.closed = False

    def declare_subscriber(
        self, key: str, callback: Callable[[Any], None]
    ) -> _FakeSubscriber:
        sub = _FakeSubscriber(key, callback)
        self.subscribers[key] = sub
        return sub

    def emit(self, key: str, payload: bytes) -> None:
        self.subscribers[key].callback(_FakeZenohSample(payload))

    def close(self) -> None:
        self.closed = True


class TestAvatarExoHandInput:
    def test_subscribes_reorders_and_preserves_stamp(self) -> None:
        session = _FakeZenohSession()
        seen_config_paths: list[Any] = []

        def factory(cfg_path: Any) -> _FakeZenohSession:
            seen_config_paths.append(cfg_path)
            return session

        adapter = AvatarExoHandInput(
            zenoh_config_path="/tmp/zenoh.json5",
            sides=("left", "right"),
            session_factory=factory,
            key_prefix="glove/robot",
        )
        assert adapter.name == "avatar_exo"
        adapter.start()

        assert seen_config_paths == ["/tmp/zenoh.json5"]
        assert set(session.subscribers) == {"glove/robot/left", "glove/robot/right"}
        assert adapter.poll(1.0) == {}

        # Send reversed & side-prefixed joint names via JSON fallback
        reversed_names = [f"left_{j}" for j in reversed(SHARPA_UNPREFIXED_JOINTS)]
        reversed_positions = [float(i) * 0.01 for i in range(21, -1, -1)]
        payload = json.dumps(
            {"name": reversed_names, "position": reversed_positions}
        ).encode("utf-8")
        session.emit("glove/robot/left", payload)

        samples = adapter.poll(10.0)
        assert list(samples) == ["left"]
        sample = samples["left"]
        assert sample.joint_names == SHARPA_UNPREFIXED_JOINTS
        expected = tuple(float(i) * 0.01 for i in range(22))
        assert sample.positions == pytest.approx(expected)
        assert sample.stamp_s == 10.0

        # Subsequent poll without new packet retains stamp_s = 10.0
        samples_again = adapter.poll(10.5)
        assert samples_again["left"].stamp_s == 10.0

        # Malformed frame is dropped without clobbering last valid frame
        session.emit("glove/robot/left", b"not-json")
        samples_after_bad = adapter.poll(10.6)
        assert samples_after_bad["left"].positions == pytest.approx(expected)

        adapter.close()
        assert session.closed is True
        assert all(sub.undeclared for sub in session.subscribers.values())
        assert adapter.poll(11.0) == {}

    def test_custom_decoder_and_thread_safety(self) -> None:
        session = _FakeZenohSession()

        def custom_decoder(data: bytes) -> tuple[list[str], list[float]]:
            base = float(data.decode("utf-8"))
            return list(SHARPA_UNPREFIXED_JOINTS), [base + i * 0.001 for i in range(22)]

        adapter = AvatarExoHandInput(
            sides=("right",),
            session_factory=lambda: session,
            decoder=custom_decoder,
            key_prefix="custom/hand",
        )
        adapter.start()
        assert list(session.subscribers) == ["custom/hand/right"]

        errors: list[Exception] = []

        def writer() -> None:
            try:
                for step in range(50):
                    session.emit("custom/hand/right", str(step * 0.01).encode("utf-8"))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        thread = threading.Thread(target=writer)
        thread.start()
        for idx in range(50):
            polled = adapter.poll(1.0 + idx * 0.01)
            if "right" in polled:
                assert len(polled["right"].positions) == 22
        thread.join()

        assert not errors
        final = adapter.poll(5.0)
        assert final["right"].positions[0] == pytest.approx(0.49)
        adapter.close()

    def test_missing_zenoh_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "zenoh")
        adapter = AvatarExoHandInput(session_factory=None)
        with pytest.raises(RuntimeError, match="eclipse-zenoh"):
            adapter.start()


class TestScriptedTriggerSource:
    def test_emits_scheduled_events_once_in_chronological_order(self) -> None:
        src = ScriptedTriggerSource(
            events=[
                (1.0, "episode_success", None, {"note": "done"}),
                (0.0, "episode_start", None, {"episode": 1}),
                (0.5, "clutch_hold", "left", {}),
                (0.5, "clutch_hold", "right", {}),
            ]
        )
        assert src.name == "scripted"
        src.start()

        # t0 = 100.0 -> offset 0.0 fires immediately
        e0 = src.poll(100.0)
        assert [(e.kind, e.side, dict(e.payload)) for e in e0] == [
            ("episode_start", None, {"episode": 1})
        ]
        assert e0[0].source == "scripted"
        assert e0[0].stamp_s == 100.0

        # Polling again before 0.5 emits nothing
        assert src.poll(100.4) == []

        # At 100.5 both 0.5 events fire in original relative order
        e1 = src.poll(100.5)
        assert [(e.kind, e.side) for e in e1] == [
            ("clutch_hold", "left"),
            ("clutch_hold", "right"),
        ]

        # At 101.2 the 1.0 event fires once
        e2 = src.poll(101.2)
        assert [(e.kind, dict(e.payload)) for e in e2] == [
            ("episode_success", {"note": "done"})
        ]
        assert src.poll(105.0) == []

        # Restart replays script cleanly
        src.close()
        src.start()
        assert len(src.poll(200.0)) == 1

    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            ScriptedTriggerSource(events=[(-0.1, "stop", None, {})])
        with pytest.raises(ValueError):
            ScriptedTriggerSource(events=[(0.0, "stop", "middle", {})])  # type: ignore[list-item]


class TestKeyboardTriggerSource:
    def test_queue_and_callable_sources(self) -> None:
        q: queue.Queue[str] = queue.Queue()
        src = KeyboardTriggerSource(stream=q)
        assert src.name == "keyboard"
        src.start()

        assert src.poll(1.0) == []

        q.put("s")
        q.put("z")  # unknown key ignored
        q.put("fgx")
        q.put("CQ")  # uppercase mapped via lowercase fallback
        events = src.poll(2.0)
        assert [e.kind for e in events] == [
            "episode_start",
            "recover_arms",
            "teach_toggle",
            "reconnect",
            "clutch_toggle",
            "stop",
        ]
        assert all(e.source == "keyboard" and e.stamp_s == 2.0 for e in events)
        assert src.poll(2.1) == []
        src.close()

        # Callable source + custom key map
        keys_to_return = ["k"]
        custom = KeyboardTriggerSource(
            stream=lambda: keys_to_return.pop(0) if keys_to_return else "",
            key_map={"k": "takeover"},
        )
        custom.start()
        assert [e.kind for e in custom.poll(3.0)] == ["takeover"]
        assert custom.poll(3.1) == []
        custom.close()

    def test_non_blocking_pipe_via_select(self) -> None:
        r_fd, w_fd = os.pipe()
        r_file = os.fdopen(r_fd, "rb", buffering=0)
        try:
            src = KeyboardTriggerSource(stream=r_file)
            src.start()
            # Empty pipe must not block
            assert src.poll(1.0) == []

            os.write(w_fd, b"edtm")
            events = src.poll(1.5)
            assert [e.kind for e in events] == [
                "episode_success",
                "episode_discard",
                "takeover",
                "mode_next",
            ]
            assert src.poll(1.6) == []
            src.close()
        finally:
            os.close(w_fd)
            r_file.close()

    def test_default_key_map_completeness(self) -> None:
        assert DEFAULT_KEYBOARD_KEY_MAP == {
            "s": "episode_start",
            "e": "episode_success",
            "d": "episode_discard",
            "c": "clutch_toggle",
            "t": "takeover",
            "m": "mode_next",
            "f": "recover_arms",
            "g": "teach_toggle",
            "x": "reconnect",
            "q": "stop",
        }
        assert COLLEAGUE_KEYBOARD_KEY_MAP["f"] == "recover_arms"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["g"] == "teach_toggle"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["x"] == "reconnect"


@dataclass(frozen=True)
class _FakeInputEvent:
    type: int
    code: int
    value: int


class _FakeEvdevDevice:
    def __init__(self, batches: list[list[_FakeInputEvent] | BaseException]) -> None:
        self._batches = list(batches)
        self.closed = False

    def read(self) -> list[_FakeInputEvent]:
        if not self._batches:
            raise BlockingIOError(errno.EAGAIN, "no events")
        nxt = self._batches.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def close(self) -> None:
        self.closed = True


class TestUsbPedalTriggerSource:
    def test_press_release_repeat_and_blocking_io(self) -> None:
        fake_dev = _FakeEvdevDevice(
            [
                [
                    _FakeInputEvent(type=0, code=0, value=0),  # EV_SYN ignored
                    _FakeInputEvent(type=1, code=30, value=1),  # KEY_A press -> hold
                    _FakeInputEvent(type=1, code=30, value=2),  # autorepeat ignored
                    _FakeInputEvent(type=1, code=30, value=0),  # KEY_A release
                    _FakeInputEvent(type=1, code=48, value=1),  # KEY_B -> episode_start
                    _FakeInputEvent(type=1, code=48, value=0),  # release_kind is None
                    _FakeInputEvent(type=1, code=999, value=1),  # unmapped ignored
                ],
                BlockingIOError(errno.EAGAIN, "empty"),
                [
                    _FakeInputEvent(type=1, code=46, value=1),  # KEY_C -> success
                    _FakeInputEvent(type=1, code=32, value=1),  # KEY_D -> discard
                    _FakeInputEvent(type=1, code=20, value=1),  # KEY_T -> takeover
                ],
            ]
        )
        opened_paths: list[str] = []

        def factory(path: str) -> _FakeEvdevDevice:
            opened_paths.append(path)
            return fake_dev

        src = UsbPedalTriggerSource(
            device_path="/dev/input/event9",
            device_factory=factory,
        )
        assert src.name == "usb_pedal"
        src.start()
        assert opened_paths == ["/dev/input/event9"]

        ev1 = src.poll(10.0)
        assert [(e.kind, e.payload["code"], e.payload["value"]) for e in ev1] == [
            ("clutch_hold", 30, 1),
            ("clutch_release", 30, 0),
            ("episode_start", 48, 1),
        ]
        assert all(e.source == "usb_pedal" and e.stamp_s == 10.0 for e in ev1)

        assert src.poll(10.1) == []

        ev2 = src.poll(10.2)
        assert [e.kind for e in ev2] == [
            "episode_success",
            "episode_discard",
            "takeover",
        ]

        src.close()
        assert fake_dev.closed is True
        assert src.poll(10.3) == []

    def test_missing_evdev_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "evdev")
        src = UsbPedalTriggerSource(device_path="/dev/input/event0")
        with pytest.raises(RuntimeError, match="evdev"):
            src.start()

    def test_default_pedal_map_keys(self) -> None:
        assert DEFAULT_PEDAL_KEYCODE_MAP[30] == ("clutch_hold", "clutch_release")
        assert DEFAULT_PEDAL_KEYCODE_MAP[57] == ("clutch_hold", "clutch_release")
        assert DEFAULT_PEDAL_KEYCODE_MAP[272] == ("clutch_hold", "clutch_release")

    def test_multi_device_colleague_pedal_map_press_only_and_select(self) -> None:
        assert COLLEAGUE_PEDAL_KEYCODE_MAP == {
            30: ("left_clutch_toggle", None),
            48: ("hold_toggle", None),
            46: ("right_clutch_toggle", None),
            16: ("right_clutch_toggle", None),
            57: ("hand_clutch_toggle", None),
            38: ("record_toggle", None),
        }
        assert COLLEAGUE_KEYBOARD_KEY_MAP["q"] == "stop"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["1"] == "left_clutch_toggle"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["2"] == "right_clutch_toggle"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["b"] == "hold_toggle"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["h"] == "hand_clutch_toggle"
        assert COLLEAGUE_KEYBOARD_KEY_MAP["r"] == "record_toggle"

        dev_a = _FakeEvdevDevice(
            [
                [
                    _FakeInputEvent(type=1, code=30, value=1),  # KEY_A press
                    _FakeInputEvent(type=1, code=30, value=2),  # repeat ignored
                    _FakeInputEvent(type=1, code=30, value=0),  # release ignored
                    _FakeInputEvent(
                        type=1, code=46, value=1
                    ),  # KEY_C press (car right pedal)
                    _FakeInputEvent(type=1, code=46, value=0),  # release ignored
                    _FakeInputEvent(
                        type=1, code=16, value=1
                    ),  # KEY_Q press (alt right pedal)
                    _FakeInputEvent(type=1, code=16, value=0),  # release ignored
                ],
                BlockingIOError(errno.EAGAIN, "empty"),
            ]
        )
        dev_b = _FakeEvdevDevice(
            [
                [
                    _FakeInputEvent(type=1, code=57, value=1),  # KEY_SPACE press
                    _FakeInputEvent(type=1, code=57, value=0),  # release ignored
                    _FakeInputEvent(type=1, code=38, value=1),  # KEY_L press
                    _FakeInputEvent(type=1, code=38, value=2),  # repeat ignored
                    _FakeInputEvent(type=1, code=38, value=0),  # release ignored
                ],
                BlockingIOError(errno.EAGAIN, "empty"),
            ]
        )
        by_path = {
            "/dev/input/by-path/pedal-1": dev_a,
            "/dev/input/by-path/pedal-2": dev_b,
        }
        opened: list[str] = []

        def factory(path: str) -> _FakeEvdevDevice:
            opened.append(path)
            return by_path[path]

        src = UsbPedalTriggerSource(
            device_paths=("/dev/input/by-path/pedal-1", "/dev/input/by-path/pedal-2"),
            keycode_map=COLLEAGUE_PEDAL_KEYCODE_MAP,
            device_factory=factory,
        )
        src.start()
        assert opened == [
            "/dev/input/by-path/pedal-1",
            "/dev/input/by-path/pedal-2",
        ]

        ev1 = src.poll(5.0)
        assert [e.kind for e in ev1] == [
            "left_clutch_toggle",
            "right_clutch_toggle",
            "right_clutch_toggle",
            "hand_clutch_toggle",
            "record_toggle",
        ]
        assert all(e.payload["value"] == 1 for e in ev1)
        assert src.poll(5.1) == []

        src.close()
        assert dev_a.closed is True
        assert dev_b.closed is True
        assert src.poll(5.2) == []

    def test_grab_and_ungrab_lifecycle_prevents_keyboard_leak(self) -> None:
        class _GrabbableEvdevDevice(_FakeEvdevDevice):
            def __init__(self, *, fail_grab: bool = False) -> None:
                super().__init__([])
                self.fail_grab = fail_grab
                self.grab_calls = 0
                self.ungrab_calls = 0

            def grab(self) -> None:
                self.grab_calls += 1
                if self.fail_grab:
                    raise OSError(errno.EBUSY, "busy")

            def ungrab(self) -> None:
                self.ungrab_calls += 1

        d1 = _GrabbableEvdevDevice()
        d2 = _GrabbableEvdevDevice()
        devs = {"p1": d1, "p2": d2}
        src = UsbPedalTriggerSource(
            device_paths=("p1", "p2"),
            device_factory=lambda p: devs[p],
        )
        src.start()
        assert d1.grab_calls == 1 and d2.grab_calls == 1
        assert d1.ungrab_calls == 0 and d2.ungrab_calls == 0
        src.close()
        assert d1.ungrab_calls == 1 and d2.ungrab_calls == 1
        assert d1.closed and d2.closed

        # grab=False skips EVIOCGRAB
        d_nograb = _GrabbableEvdevDevice()
        src_nograb = UsbPedalTriggerSource(
            device_path="p",
            device_factory=lambda _p: d_nograb,
            grab=False,
        )
        src_nograb.start()
        assert d_nograb.grab_calls == 0
        src_nograb.close()
        assert d_nograb.ungrab_calls == 0

        # OSError during grab warns and continues without failing start()
        d_busy = _GrabbableEvdevDevice(fail_grab=True)
        src_busy = UsbPedalTriggerSource(
            device_path="busy",
            device_factory=lambda _p: d_busy,
        )
        src_busy.start()
        assert d_busy.grab_calls == 1
        src_busy.close()
        assert d_busy.ungrab_calls == 0
        assert d_busy.closed

        # Partial start failure ungrabs already-grabbed first device before closing
        d_first = _GrabbableEvdevDevice()

        def partial_fail(path: str) -> _GrabbableEvdevDevice:
            if path == "ok":
                return d_first
            raise OSError("open failed")

        src_partial = UsbPedalTriggerSource(
            device_paths=("ok", "boom"),
            device_factory=partial_fail,
        )
        with pytest.raises(OSError, match="open failed"):
            src_partial.start()
        assert d_first.grab_calls == 1
        assert d_first.ungrab_calls == 1
        assert d_first.closed

    def test_multi_device_fd_select_and_validation_errors(self) -> None:
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        os.set_blocking(r1, False)
        os.set_blocking(r2, False)

        class _PipeEvdevDevice:
            def __init__(self, r_fd: int, ev: _FakeInputEvent) -> None:
                self.fd = r_fd
                self._ev = ev
                self.closed = False

            def read(self) -> list[_FakeInputEvent]:
                data = os.read(self.fd, 16)
                if not data:
                    return []
                return [self._ev]

            def close(self) -> None:
                self.closed = True

        d1 = _PipeEvdevDevice(r1, _FakeInputEvent(type=1, code=30, value=1))
        d2 = _PipeEvdevDevice(r2, _FakeInputEvent(type=1, code=57, value=1))
        devs = {"p1": d1, "p2": d2}
        src = UsbPedalTriggerSource(
            device_paths=("p1", "p2"),
            keycode_map=COLLEAGUE_PEDAL_KEYCODE_MAP,
            device_factory=lambda p: devs[p],
        )
        try:
            src.start()
            # Nothing written to pipes -> non-blocking select returns empty immediately
            assert src.poll(1.0) == []

            # Write to pipe 2 only -> only d2 emits
            os.write(w2, b"x")
            ev_b = src.poll(1.1)
            assert [e.kind for e in ev_b] == ["hand_clutch_toggle"]

            # Write to both pipes -> both emit in one poll
            os.write(w1, b"x")
            os.write(w2, b"y")
            ev_both = src.poll(1.2)
            assert {e.kind for e in ev_both} == {
                "left_clutch_toggle",
                "hand_clutch_toggle",
            }
            src.close()
            assert d1.closed and d2.closed
        finally:
            for fd in (r1, w1, r2, w2):
                os.close(fd)

        with pytest.raises(ValueError, match="at most one"):
            UsbPedalTriggerSource(device_path="/dev/a", device_paths=("/dev/b",))
        with pytest.raises(ValueError, match="non-empty"):
            UsbPedalTriggerSource(device_paths=())

        # Partial failure during start closes already-opened devices
        opened_first = _FakeEvdevDevice([])

        def failing_factory(path: str) -> _FakeEvdevDevice:
            if path == "ok":
                return opened_first
            raise OSError("cannot open second pedal")

        bad_src = UsbPedalTriggerSource(
            device_paths=("ok", "boom"),
            device_factory=failing_factory,
        )
        with pytest.raises(OSError, match="cannot open second pedal"):
            bad_src.start()
        assert opened_first.closed is True


def test_inputs_exports_and_readonly_surface() -> None:
    assert ArmInputAdapter is not None
    assert HandInputAdapter is not None
    assert TriggerSource is not None

    for cls in (
        PicoArmInput,
        PicoTriggerSource,
        AvatarExoHandInput,
        SyntheticArmInput,
        SyntheticHandInput,
    ):
        public_attrs = [a for a in dir(cls) if not a.startswith("_")]
        for forbidden in ("haptic", "torque", "force", "publish", "write", "send"):
            assert not any(forbidden in attr.lower() for attr in public_attrs), (
                f"{cls.__name__} exposes forbidden write/haptic attribute in {public_attrs}"
            )
