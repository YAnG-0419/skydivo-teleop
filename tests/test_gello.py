from __future__ import annotations

import builtins
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
import importlib
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
import types
from typing import Any

import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.cli.cmd_calibrate import run_calibrate_gello
from stator_teleop.core import (
    FRANKA_SHARPA_PROFILE,
    UR5E_RIGHT_O30I_PROFILE,
    UR6_JOINT_PROFILE,
    ArmJointSample,
    ArmSide,
    JointArmMappingConfig,
)
from stator_teleop.inputs import (
    BackgroundPoller,
    DynamixelSdkBus,
    GelloArmConfig,
    GelloArmInput,
    GelloGripperConfig,
    SyntheticJointArmInput,
    calibrate_gello_gripper,
    calibrate_gello_offsets,
    calibrate_gello_offsets_pi2,
    create_arm_input,
    franka7_gello_config,
    load_gello_yaml,
    save_gello_yaml,
    ur6_gello_config,
)
from stator_teleop.inputs.gello import (
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    DYNAMIXEL_PROTOCOL_VERSION,
    FRANKA7_START_JOINTS_DUO_LEFT,
    FRANKA7_START_JOINTS_DUO_RIGHT,
    FRANKA7_START_JOINTS_SINGLE,
    LEN_PRESENT_POSITION,
    UR6_START_JOINTS_DEFAULT,
)
from stator_teleop.mapping import JointArmMapper

cli_main_module = importlib.import_module("stator_teleop.cli.main")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _block_import(monkeypatch: pytest.MonkeyPatch, blocked_name: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, blocked_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


def _wait_for_samples(
    adapter: GelloArmInput,
    now_s: float,
    expected_sides: Sequence[ArmSide],
    *,
    timeout_s: float = 1.0,
) -> dict[ArmSide, ArmJointSample]:
    deadline = time.monotonic() + timeout_s
    expected = set(expected_sides)
    while time.monotonic() < deadline:
        samples = adapter.poll(now_s)
        if expected.issubset(samples):
            return samples
        time.sleep(0.001)
    raise AssertionError(
        f"Timed out waiting for GELLO samples for sides {sorted(expected)}"
    )


class _StepMockBus:
    """Deterministic queue-backed DynamixelBus for race-free background polling tests."""

    def __init__(self) -> None:
        self._queue: queue.Queue[
            tuple[tuple[float, ...] | None | Exception, threading.Event]
        ] = queue.Queue()
        self.disable_torque_calls: list[tuple[int, ...]] = []
        self.closed = False

    def push(self, value: Sequence[float] | None | Exception) -> None:
        item: tuple[float, ...] | None | Exception
        if isinstance(value, Exception) or value is None:
            item = value
        else:
            item = tuple(value)
        done = threading.Event()
        self._queue.put((item, done))
        assert done.wait(timeout=1.0), "BackgroundPoller did not consume pushed reading"
        # Yield briefly so BackgroundPoller finishes storing the snapshot under lock.
        time.sleep(0.002)

    def read_raw_radians(self) -> tuple[float, ...] | None:
        try:
            item, done = self._queue.get(timeout=0.01)
        except queue.Empty:
            return None
        try:
            if isinstance(item, Exception):
                raise item
            return item
        finally:
            done.set()

    def disable_torque(self, motor_ids: Sequence[int]) -> None:
        self.disable_torque_calls.append(tuple(motor_ids))

    def close(self) -> None:
        self.closed = True


class TestGelloPresetsAndConfig:
    def test_ur6_preset_defaults_and_overrides(self) -> None:
        cfg = ur6_gello_config()
        assert cfg.side == "left"
        assert cfg.joint_ids == (1, 2, 3, 4, 5, 6)
        assert cfg.joint_names == UR6_JOINT_PROFILE.arms["left"].joint_names
        assert cfg.joint_names == (
            "left_shoulder_pan_joint",
            "left_shoulder_lift_joint",
            "left_elbow_joint",
            "left_wrist_1_joint",
            "left_wrist_2_joint",
            "left_wrist_3_joint",
        )
        # Official wuphilipp/gello_software UR 6-DOF sign vector.
        assert cfg.joint_signs == (1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert cfg.joint_offsets_rad == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert cfg.joint_offsets == cfg.joint_offsets_rad
        assert cfg.port == "/dev/ttyUSB0"
        assert cfg.baudrate == 57600
        assert cfg.stale_timeout_s == 0.25
        assert cfg.max_joint_jump_rad == 0.35
        assert cfg.disable_torque_on_start is True
        assert cfg.gripper is None
        assert cfg.start_joints == ()

        gripper = GelloGripperConfig(motor_id=7, open_deg=20.0, close_deg=-22.0)
        custom = ur6_gello_config(
            "right",
            port="/dev/ttyUSB1",
            joint_offsets_rad=(0.1, -0.2, 0.3, -0.4, 0.5, -0.6),
            joint_signs=(1, -1, 1, -1, 1, -1),
            gripper=gripper,
            start_joints=UR6_START_JOINTS_DEFAULT,
            disable_torque_on_start=False,
            max_joint_jump_rad=None,
        )
        assert custom.side == "right"
        assert custom.port == "/dev/ttyUSB1"
        assert custom.joint_names == UR6_JOINT_PROFILE.arms["right"].joint_names
        assert custom.joint_names == (
            "right_shoulder_pan_joint",
            "right_shoulder_lift_joint",
            "right_elbow_joint",
            "right_wrist_1_joint",
            "right_wrist_2_joint",
            "right_wrist_3_joint",
        )
        assert custom.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
        assert custom.joint_offsets_rad == (0.1, -0.2, 0.3, -0.4, 0.5, -0.6)
        assert custom.gripper == gripper
        assert custom.all_motor_ids == (1, 2, 3, 4, 5, 6, 7)
        assert custom.disable_torque_on_start is False
        assert custom.max_joint_jump_rad is None

        with pytest.raises(FrozenInstanceError):
            cfg.port = "/dev/ttyUSB9"  # type: ignore[misc]

    def test_franka7_preset_matches_verified_signs_and_profile(self) -> None:
        left_cfg = franka7_gello_config("left")
        right_cfg = franka7_gello_config("right", port="/dev/ttyUSB1")

        assert left_cfg.joint_ids == (1, 2, 3, 4, 5, 6, 7)
        assert left_cfg.joint_names == FRANKA_SHARPA_PROFILE.arms["left"].joint_names
        # Verified identical in liliang-team/gello-teleoperation & wuphilipp/gello_software.
        assert left_cfg.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert left_cfg.joint_offsets_rad == (0.0,) * 7
        assert left_cfg.baudrate == 57600
        assert left_cfg.stale_timeout_s == 0.25
        assert left_cfg.max_joint_jump_rad == 0.35
        assert left_cfg.disable_torque_on_start is True
        assert left_cfg.gripper is None

        assert right_cfg.side == "right"
        assert right_cfg.port == "/dev/ttyUSB1"
        assert right_cfg.joint_names == FRANKA_SHARPA_PROFILE.arms["right"].joint_names
        assert right_cfg.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)

    def test_gripper_config_normalization_and_validation(self) -> None:
        # close_deg < open_deg (official UR left: 20 -> -22)
        g_desc = GelloGripperConfig(motor_id=7, open_deg=20.0, close_deg=-22.0)
        assert g_desc.normalize_rad(math.radians(20.0)) == pytest.approx(0.0, abs=1e-12)
        assert g_desc.normalize_rad(math.radians(-22.0)) == pytest.approx(
            1.0, abs=1e-12
        )
        assert g_desc.normalize_rad(math.radians(-1.0)) == pytest.approx(0.5, abs=1e-12)
        assert g_desc.normalize_rad(math.radians(35.0)) == 0.0
        assert g_desc.normalize_rad(math.radians(-40.0)) == 1.0

        # close_deg > open_deg
        g_asc = GelloGripperConfig(motor_id=8, open_deg=10.0, close_deg=52.0)
        assert g_asc.normalize_rad(math.radians(10.0)) == pytest.approx(0.0, abs=1e-12)
        assert g_asc.normalize_rad(math.radians(52.0)) == pytest.approx(1.0, abs=1e-12)
        assert g_asc.normalize_rad(math.radians(31.0)) == pytest.approx(0.5, abs=1e-12)
        assert g_asc.normalize_rad(math.radians(-5.0)) == 0.0
        assert g_asc.normalize_rad(math.radians(90.0)) == 1.0

        with pytest.raises(ValueError, match="motor_id"):
            GelloGripperConfig(motor_id=-1, open_deg=0.0, close_deg=42.0)
        with pytest.raises(ValueError, match="motor_id"):
            GelloGripperConfig(motor_id=True, open_deg=0.0, close_deg=42.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="differ"):
            GelloGripperConfig(motor_id=7, open_deg=10.0, close_deg=10.0)
        with pytest.raises(ValueError, match="finite"):
            GelloGripperConfig(motor_id=7, open_deg=float("nan"), close_deg=42.0)

    def test_config_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            GelloArmConfig(
                side="left",
                joint_ids=(),
                joint_names=(),
                joint_signs=(),
                joint_offsets_rad=(),
            )

        with pytest.raises(ValueError, match="equal non-zero length"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1",),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
            )

        with pytest.raises(ValueError, match="-1.0 or \\+1.0"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 2.0),
                joint_offsets_rad=(0.0, 0.0),
            )

        with pytest.raises(ValueError, match="finite"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, -1.0),
                joint_offsets_rad=(0.0, float("nan")),
            )

        with pytest.raises(ValueError, match="Duplicate Dynamixel servo ID"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 1),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
            )

        with pytest.raises(ValueError, match="Unknown arm side"):
            ur6_gello_config("center")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="stale_timeout_s"):
            GelloArmConfig(
                side="left",
                joint_ids=(1,),
                joint_names=("j1",),
                joint_signs=(1.0,),
                joint_offsets_rad=(0.0,),
                stale_timeout_s=0.0,
            )

        with pytest.raises(ValueError, match="baudrate"):
            GelloArmConfig(
                side="left",
                joint_ids=(1,),
                joint_names=("j1",),
                joint_signs=(1.0,),
                joint_offsets_rad=(0.0,),
                baudrate=-57600,
            )

        with pytest.raises(ValueError, match="port"):
            GelloArmConfig(
                side="left",
                joint_ids=(1,),
                joint_names=("j1",),
                joint_signs=(1.0,),
                joint_offsets_rad=(0.0,),
                port="",
            )

        with pytest.raises(ValueError, match="conflicts with joint_ids"):
            franka7_gello_config(
                "left",
                gripper=GelloGripperConfig(motor_id=7, open_deg=20.0, close_deg=-22.0),
            )

        with pytest.raises(ValueError, match="max_joint_jump_rad"):
            franka7_gello_config("left", max_joint_jump_rad=0.0)

        with pytest.raises(ValueError, match="start_joints length"):
            franka7_gello_config("left", start_joints=(0.0, 0.0))


class TestCalibrateGelloOffsetsAndGripper:
    def test_roundtrip_exactness_franka7_and_ur6(self) -> None:
        franka_signs = franka7_gello_config().joint_signs
        raw_franka = (3.14, 1.57, 2.05, 4.71, 0.25, 3.80, 1.11)
        ref_franka = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)

        offsets = calibrate_gello_offsets(raw_franka, ref_franka, franka_signs)
        recovered = tuple(
            s * (r - o)
            for s, r, o in zip(franka_signs, raw_franka, offsets, strict=True)
        )
        assert recovered == pytest.approx(ref_franka, abs=1e-12)

        ur_signs = ur6_gello_config().joint_signs
        raw_ur = (0.5, -1.2, 2.3, -3.1, 0.8, 1.9)
        ref_ur = (0.0, -1.57, 1.57, -1.57, -1.57, 0.0)
        ur_offsets = calibrate_gello_offsets(raw_ur, ref_ur, ur_signs)
        recovered_ur = tuple(
            s * (r - o) for s, r, o in zip(ur_signs, raw_ur, ur_offsets, strict=True)
        )
        assert recovered_ur == pytest.approx(ref_ur, abs=1e-12)

    def test_calibrate_gello_offsets_pi2_returns_exact_multiples_and_low_residual(
        self,
    ) -> None:
        signs = franka7_gello_config().joint_signs
        start = FRANKA7_START_JOINTS_SINGLE
        true_k = (0, 3, 1, -2, 4, 2, -1)
        true_offsets = tuple(k * (math.pi / 2.0) for k in true_k)
        # Add small realistic operator hand-posing noise (<= 0.08 rad)
        noise = (0.02, -0.05, 0.04, -0.03, 0.06, -0.01, 0.03)
        raw = tuple(
            o + s * (q + n)
            for o, s, q, n in zip(true_offsets, signs, start, noise, strict=True)
        )

        calibrated = calibrate_gello_offsets_pi2(raw, start, signs)
        assert calibrated == pytest.approx(true_offsets, abs=1e-12)
        for off in calibrated:
            k = round(off / (math.pi / 2.0))
            assert off == pytest.approx(k * (math.pi / 2.0), abs=1e-12)

        residuals = tuple(
            s * (r - o) - q
            for s, r, o, q in zip(signs, raw, calibrated, start, strict=True)
        )
        assert residuals == pytest.approx(noise, abs=1e-12)
        assert max(abs(e) for e in residuals) <= math.pi / 4.0

    def test_calibrate_gello_gripper_explicit_and_heuristic(self) -> None:
        open_deg, close_deg = calibrate_gello_gripper(
            math.radians(20.0), math.radians(-22.0)
        )
        assert open_deg == pytest.approx(20.0, abs=1e-12)
        assert close_deg == pytest.approx(-22.0, abs=1e-12)

        open_h, close_h = calibrate_gello_gripper(math.radians(20.0))
        assert open_h == pytest.approx(20.0, abs=1e-12)
        assert close_h == pytest.approx(-22.0, abs=1e-12)

        open_c, close_c = calibrate_gello_gripper(
            math.radians(286.0), default_span_deg=38.0
        )
        assert open_c == pytest.approx(286.0, abs=1e-12)
        assert close_c == pytest.approx(248.0, abs=1e-12)

        with pytest.raises(ValueError, match="differ"):
            calibrate_gello_gripper(math.radians(20.0), math.radians(20.0))
        with pytest.raises(ValueError, match="default_span_deg"):
            calibrate_gello_gripper(math.radians(20.0), default_span_deg=0.0)

    def test_calibration_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="at least one joint"):
            calibrate_gello_offsets((), (), ())
        with pytest.raises(ValueError, match="equal length"):
            calibrate_gello_offsets((0.0, 0.1), (0.0,), (1.0, 1.0))
        with pytest.raises(ValueError, match="-1.0 or \\+1.0"):
            calibrate_gello_offsets((0.0,), (0.0,), (0.5,))
        with pytest.raises(ValueError, match="finite"):
            calibrate_gello_offsets((float("inf"),), (0.0,), (1.0,))


class TestGelloArmInput:
    def test_sign_offset_mapping_grip_gripper_and_read_only_surface(self) -> None:
        gripper = GelloGripperConfig(motor_id=8, open_deg=20.0, close_deg=-22.0)
        cfg = franka7_gello_config(
            "left",
            joint_offsets_rad=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
            gripper=gripper,
        )
        raw_values = [1.5, 2.25, 2.75, 4.5, 5.1, 5.5, 7.2, math.radians(-1.0)]
        bus = _StepMockBus()

        adapter = GelloArmInput(
            [cfg],
            bus_factory=lambda _c: bus,
            default_gripped=True,
        )
        assert adapter.name == "gello"
        assert BackgroundPoller is not None

        # Strictly read-only surface: no torque or haptic write methods.
        for forbidden_attr in (
            "write_torque",
            "set_haptic_force",
            "enable_torque",
            "write_goal_position",
            "write_goal_current",
        ):
            assert not hasattr(adapter, forbidden_attr)

        with pytest.raises(RuntimeError, match="not started"):
            adapter.poll(1.0)

        adapter.start()
        assert bus.disable_torque_calls == [(1, 2, 3, 4, 5, 6, 7, 8)]

        bus.push(raw_values)
        samples = _wait_for_samples(adapter, 10.0, ("left",))
        assert set(samples) == {"left"}
        sample = samples["left"]
        assert isinstance(sample, ArmJointSample)
        assert sample.is_valid()
        assert sample.gripped is True
        assert sample.joint_names == cfg.joint_names
        assert sample.gripper == pytest.approx(0.5, abs=1e-12)

        expected = tuple(
            s * (r - o)
            for s, r, o in zip(
                cfg.joint_signs, raw_values[:7], cfg.joint_offsets_rad, strict=True
            )
        )
        assert sample.positions == pytest.approx(expected, abs=1e-12)

        adapter.set_gripped("left", False)
        assert adapter.poll(10.05)["left"].gripped is False
        adapter.set_gripped(None, True)
        assert adapter.poll(10.10)["left"].gripped is True
        with pytest.raises(ValueError, match="not configured"):
            adapter.set_gripped("right", False)

        adapter.close()
        assert bus.closed is True

    def test_disable_torque_on_start_false_skips_disable_torque(self) -> None:
        cfg = franka7_gello_config("left", disable_torque_on_start=False)
        bus = _StepMockBus()
        adapter = GelloArmInput([cfg], bus_factory=lambda _c: bus)
        adapter.start()
        assert bus.disable_torque_calls == []
        adapter.close()

    def test_wrap_around_unwrapping_across_plus_minus_pi(self) -> None:
        cfg = ur6_gello_config(
            "left",
            joint_signs=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            max_joint_jump_rad=0.35,
        )
        bus = _StepMockBus()
        adapter = GelloArmInput([cfg], bus_factory=lambda _c: bus, poll_interval_s=0.0)
        adapter.start()
        try:
            # Start just below +pi on joint 0 and just above -pi on joint 1.
            bus.push((3.10, -3.10, 0.0, 0.0, 0.0, 0.0))
            s0 = _wait_for_samples(adapter, 1.0, ("left",))["left"]
            assert s0.positions[0] == pytest.approx(3.10, abs=1e-9)
            assert s0.positions[1] == pytest.approx(-3.10, abs=1e-9)

            # Move +0.10 across +pi -> wraps to 3.20 - 2*pi; move -0.10 across -pi -> wraps to -3.20 + 2*pi.
            wrapped_pos = 3.20 - 2.0 * math.pi
            wrapped_neg = -3.20 + 2.0 * math.pi
            bus.push((wrapped_pos, wrapped_neg, 0.0, 0.0, 0.0, 0.0))
            s1 = adapter.poll(1.01)["left"]
            assert s1.positions[0] == pytest.approx(3.20, abs=1e-9)
            assert s1.positions[1] == pytest.approx(-3.20, abs=1e-9)
        finally:
            adapter.close()

    def test_glitch_jump_rejection_preserves_state(self) -> None:
        cfg = ur6_gello_config(
            "left",
            joint_signs=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            max_joint_jump_rad=0.35,
        )
        bus = _StepMockBus()
        adapter = GelloArmInput([cfg], bus_factory=lambda _c: bus, poll_interval_s=0.0)
        adapter.start()
        try:
            bus.push((0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
            s0 = _wait_for_samples(adapter, 1.0, ("left",))["left"]
            assert s0.positions[0] == pytest.approx(0.1, abs=1e-9)

            # Single-step glitch of +1.0 rad (> 0.35) must be rejected.
            bus.push((1.1, 0.2, 0.3, 0.4, 0.5, 0.6))
            s_glitch = adapter.poll(1.01)["left"]
            assert s_glitch.positions[0] == pytest.approx(0.1, abs=1e-9)

            # Next normal step (+0.15 rad <= 0.35) is accepted cleanly.
            bus.push((0.25, 0.2, 0.3, 0.4, 0.5, 0.6))
            s_recover = adapter.poll(1.02)["left"]
            assert s_recover.positions[0] == pytest.approx(0.25, abs=1e-9)
        finally:
            adapter.close()

    def test_startup_2pi_revolution_alignment_via_start_joints(self) -> None:
        start_q = FRANKA7_START_JOINTS_DUO_LEFT
        cfg = franka7_gello_config("left", start_joints=start_q)
        # Shift raw angles by arbitrary full 2*pi revolutions (+2, -1, +1, -2, 0, +3, -1)
        revs = (2, -1, 1, -2, 0, 3, -1)
        deltas = (0.04, -0.03, 0.02, -0.05, 0.01, -0.02, 0.03)
        raw_first = tuple(
            s * (q + d) + 2.0 * math.pi * k
            for s, q, d, k in zip(cfg.joint_signs, start_q, deltas, revs, strict=True)
        )
        bus = _StepMockBus()
        adapter = GelloArmInput([cfg], bus_factory=lambda _c: bus, poll_interval_s=0.0)
        adapter.start()
        try:
            bus.push(raw_first)
            sample = _wait_for_samples(adapter, 1.0, ("left",))["left"]
            expected = tuple(q + d for q, d in zip(start_q, deltas, strict=True))
            assert sample.positions == pytest.approx(expected, abs=1e-9)
            assert sample.gripper is None
        finally:
            adapter.close()

    def test_non_finite_wrong_length_and_stale_timeout_drop(self) -> None:
        clock = [1.0]
        cfg = ur6_gello_config("left", stale_timeout_s=0.2)
        bus = _StepMockBus()
        adapter = GelloArmInput(
            [cfg],
            bus_factory=lambda _c: bus,
            poll_interval_s=0.0,
            clock_fn=lambda: clock[0],
        )
        adapter.start()
        try:
            # Invalid readings before any valid frame -> empty
            bus.push((0.2, float("nan"), 0.4, 0.5, 0.6, 0.7))
            bus.push((0.2, float("inf"), 0.4, 0.5, 0.6, 0.7))
            bus.push((0.2, 0.3))
            assert adapter.poll(1.0) == {}

            # Valid reading at t=1.0
            bus.push((0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
            s0 = adapter.poll(1.0)
            assert "left" in s0
            assert s0["left"].stamp_s == pytest.approx(1.0)
            assert s0["left"].positions == pytest.approx(
                (0.1, 0.2, -0.3, 0.4, 0.5, 0.6)
            )

            # Cached within stale_timeout_s at t=1.15
            clock[0] = 1.15
            s1 = adapter.poll(1.15)
            assert "left" in s1
            assert s1["left"].stamp_s == pytest.approx(1.0)
            assert s1["left"].positions == s0["left"].positions

            # Past stale_timeout_s at t=1.25 -> dropped
            clock[0] = 1.25
            assert adapter.poll(1.25) == {}

            # Recovers on fresh valid sample at t=1.30
            clock[0] = 1.30
            bus.push((0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
            s3 = adapter.poll(1.30)
            assert "left" in s3
            assert s3["left"].stamp_s == pytest.approx(1.30)

            # Exception from bus drops sample until recovery
            bus.push(RuntimeError("serial glitch"))
            assert adapter.poll(1.32) == {}
            assert adapter.poll(float("nan")) == {}
        finally:
            adapter.close()

    def test_nonblocking_poll_latency_with_slow_bus(self) -> None:
        cfg = franka7_gello_config("left", stale_timeout_s=1.0)
        read_started = threading.Event()
        read_finished = threading.Event()

        class _SlowBus:
            def read_raw_radians(self) -> tuple[float, ...]:
                read_started.set()
                time.sleep(0.25)
                read_finished.set()
                return (0.0,) * 7

            def disable_torque(self, motor_ids: Sequence[int]) -> None:
                pass

            def close(self) -> None:
                pass

        adapter = GelloArmInput(
            [cfg],
            bus_factory=lambda _c: _SlowBus(),
            poll_interval_s=0.005,
        )
        adapter.start()
        try:
            assert read_started.wait(timeout=1.0)

            # Poll while slow 250ms read is actively blocked in background thread.
            t0 = time.perf_counter()
            for _ in range(20):
                adapter.poll(time.monotonic())
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 5.0, f"poll() blocked: 20 calls took {elapsed_ms:.2f}ms"

            # Wait for slow read to populate snapshot, then confirm poll() stays < 5ms.
            assert read_finished.wait(timeout=1.0)
            sample = _wait_for_samples(adapter, time.monotonic(), ("left",))["left"]
            assert sample.positions == pytest.approx((0.0,) * 7)

            t1 = time.perf_counter()
            out = adapter.poll(time.monotonic())
            single_ms = (time.perf_counter() - t1) * 1000.0
            assert "left" in out
            assert single_ms < 5.0, f"poll() took {single_ms:.2f}ms"
        finally:
            adapter.close()

    def test_missing_dynamixel_sdk_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "dynamixel_sdk")
        adapter = GelloArmInput([ur6_gello_config("left")])
        with pytest.raises(RuntimeError, match="dynamixel_sdk"):
            adapter.start()

    def test_dynamixel_protocol2_sync_read_and_torque_disable_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened_ports: list[str] = []
        closed_ports: list[str] = []
        sync_read_args: list[tuple[int, int]] = []
        sync_read_ids: list[list[int]] = []
        protocol_versions: list[float] = []
        write1_calls: list[tuple[int, int, int]] = []

        # Include a negative multi-turn two's-complement 32-bit value (-1024 ticks = -pi/2)
        # and gripper servo ID 7 at 20 deg (~227.56 ticks -> 228 ticks).
        ticks_by_id: dict[int, int] = {
            1: 0,
            2: 1024,
            3: 2048,
            4: 4096,
            5: (1 << 32) - 1024,
            6: 512,
            7: round((20.0 / 360.0) * 4096.0),
        }

        class FakePortHandler:
            def __init__(self, port: str) -> None:
                self.port = port

            def openPort(self) -> bool:
                opened_ports.append(self.port)
                return True

            def setBaudRate(self, baudrate: int) -> bool:
                assert baudrate == 57600
                return True

            def closePort(self) -> None:
                closed_ports.append(self.port)

        class FakePacketHandler:
            def __init__(self, protocol_version: float) -> None:
                protocol_versions.append(protocol_version)

            def write1ByteTxRx(
                self,
                _port_handler: FakePortHandler,
                dxl_id: int,
                address: int,
                value: int,
            ) -> tuple[int, int]:
                assert address == ADDR_TORQUE_ENABLE
                assert value == 0, "GELLO must NEVER enable torque (value=1)"
                write1_calls.append((dxl_id, address, value))
                return (0, 0)

            def write4ByteTxRx(self, *args: Any, **kwargs: Any) -> None:
                raise AssertionError(
                    "GELLO must never write goal position or goal current"
                )

        class FakeGroupSyncRead:
            def __init__(
                self,
                port_handler: FakePortHandler,
                packet_handler: FakePacketHandler,
                start_address: int,
                data_length: int,
            ) -> None:
                sync_read_args.append((start_address, data_length))
                self.ids: list[int] = []
                sync_read_ids.append(self.ids)

            def addParam(self, dxl_id: int) -> bool:
                self.ids.append(dxl_id)
                return True

            def txRxPacket(self) -> int:
                return 0

            def isAvailable(self, dxl_id: int, address: int, length: int) -> bool:
                return (
                    dxl_id in ticks_by_id
                    and address == ADDR_PRESENT_POSITION
                    and length == LEN_PRESENT_POSITION
                )

            def getData(self, dxl_id: int, address: int, length: int) -> int:
                assert address == ADDR_PRESENT_POSITION
                assert length == LEN_PRESENT_POSITION
                return ticks_by_id[dxl_id]

            def clearParam(self) -> None:
                self.ids.clear()

        fake_dxl = types.ModuleType("dynamixel_sdk")
        fake_dxl.COMM_SUCCESS = 0  # type: ignore[attr-defined]
        fake_dxl.PortHandler = FakePortHandler  # type: ignore[attr-defined]
        fake_dxl.PacketHandler = FakePacketHandler  # type: ignore[attr-defined]
        fake_dxl.GroupSyncRead = FakeGroupSyncRead  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "dynamixel_sdk", fake_dxl)

        left_cfg = ur6_gello_config(
            "left",
            port="/dev/ttyUSB0",
            gripper=GelloGripperConfig(motor_id=7, open_deg=20.0, close_deg=-22.0),
            disable_torque_on_start=True,
        )
        right_cfg = ur6_gello_config(
            "right",
            port="/dev/ttyUSB0",
            disable_torque_on_start=False,
        )
        adapter = GelloArmInput([left_cfg, right_cfg])
        adapter.start()
        try:
            assert protocol_versions == [DYNAMIXEL_PROTOCOL_VERSION]
            assert opened_ports == ["/dev/ttyUSB0"]
            assert sync_read_args == [
                (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION),
                (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION),
            ]
            # Left registers joints 1..6 + gripper 7 in one GroupSyncRead batch.
            assert sync_read_ids == [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6]]
            # Only left (disable_torque_on_start=True) wrote TORQUE_ENABLE=0 once.
            assert write1_calls == [
                (dxl_id, ADDR_TORQUE_ENABLE, 0) for dxl_id in (1, 2, 3, 4, 5, 6, 7)
            ]

            samples = _wait_for_samples(adapter, 2.0, ("left", "right"))
            # Joint 3 sign is -1.0 in verified UR6 preset.
            expected_rad = (
                0.0,
                math.pi / 2.0,
                -math.pi,
                2.0 * math.pi,
                -math.pi / 2.0,
                math.pi / 4.0,
            )
            assert samples["left"].positions == pytest.approx(expected_rad, abs=1e-12)
            assert samples["left"].gripper == pytest.approx(0.0, abs=0.01)
            assert samples["right"].gripper is None
        finally:
            adapter.close()
        assert closed_ports == ["/dev/ttyUSB0"]

    def test_gello_plus_joint_arm_mapper_safety_gate(self) -> None:
        robot_home = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
        raw_encoder = (2.10, 0.90, -1.40, 1.85, 3.05, 0.45, -0.60)

        # Uncalibrated GELLO has large misalignment -> JointArmMapper rejects engage.
        uncalibrated_cfg = franka7_gello_config("left")
        uncalibrated_input = GelloArmInput(
            [uncalibrated_cfg],
            reader_factory=lambda _c: lambda: raw_encoder,
        )
        uncalibrated_input.start()
        try:
            mapper = JointArmMapper(
                JointArmMappingConfig(start_align_tol_rad=0.1, slew_rate_rad_s=0.0),
                dof=7,
            )
            mapper.begin_align()

            uncal_sample = _wait_for_samples(uncalibrated_input, 1.0, ("left",))["left"]
            assert mapper.step(uncal_sample, robot_home, now_s=1.0) is None
            assert mapper.state == "aligning"
            assert mapper.last_align_error_rad is not None
            assert mapper.last_align_error_rad > 0.1
        finally:
            uncalibrated_input.close()

        # Calibrated GELLO aligns exactly at robot_home -> JointArmMapper engages cleanly.
        offsets = calibrate_gello_offsets(
            raw_encoder, robot_home, uncalibrated_cfg.joint_signs
        )
        calibrated_cfg = franka7_gello_config("left", joint_offsets_rad=offsets)
        bus = _StepMockBus()
        calibrated_input = GelloArmInput(
            [calibrated_cfg],
            bus_factory=lambda _c: bus,
            poll_interval_s=0.0,
        )
        calibrated_input.start()
        try:
            bus.push(raw_encoder)
            cal_sample = _wait_for_samples(calibrated_input, 2.0, ("left",))["left"]
            engaged_q = mapper.step(cal_sample, robot_home, now_s=2.0)
            assert engaged_q is not None
            assert mapper.state == "engaged"
            assert mapper.last_align_error_rad == pytest.approx(0.0, abs=1e-12)
            assert engaged_q == pytest.approx(robot_home, abs=1e-12)

            # Subsequent motion tracks smoothly after engagement.
            moved_raw = list(raw_encoder)
            moved_raw[0] += 0.05
            bus.push(moved_raw)
            next_sample = calibrated_input.poll(2.02)["left"]
            tracked_q = mapper.step(next_sample, robot_home, now_s=2.02)
            assert tracked_q is not None
            assert tracked_q[0] > robot_home[0]
        finally:
            calibrated_input.close()


class TestGelloYamlAndCli:
    def test_yaml_roundtrip_and_from_yaml(self, tmp_path: Path) -> None:
        left = franka7_gello_config(
            "left",
            port="/dev/serial/by-id/left",
            joint_offsets_rad=(0.0, math.pi / 2, math.pi, 0.0, 0.0, math.pi / 2, 0.0),
            start_joints=FRANKA7_START_JOINTS_DUO_LEFT,
            gripper=GelloGripperConfig(motor_id=8, open_deg=20.0, close_deg=-22.0),
        )
        right = franka7_gello_config(
            "right",
            port="/dev/serial/by-id/right",
            joint_offsets_rad=(math.pi, 0.0, 0.0, math.pi / 2, 0.0, 0.0, math.pi),
            start_joints=FRANKA7_START_JOINTS_DUO_RIGHT,
            max_joint_jump_rad=None,
            disable_torque_on_start=False,
        )
        yaml_path = tmp_path / "gello.yaml"
        save_gello_yaml(yaml_path, (left, right))

        loaded = load_gello_yaml(yaml_path)
        assert loaded == (left, right)

        adapter = GelloArmInput.from_yaml(
            yaml_path,
            reader_factory=lambda c: lambda: (0.0,) * len(c.all_motor_ids),
        )
        adapter.start()
        try:
            samples = _wait_for_samples(adapter, 1.0, ("left", "right"))
            assert set(samples) == {"left", "right"}
            assert samples["left"].gripper is not None
            assert samples["right"].gripper is None
        finally:
            adapter.close()

        reg_adapter = create_arm_input("gello", config_path=yaml_path)
        assert isinstance(reg_adapter, GelloArmInput)
        with pytest.raises(ValueError, match="config_path"):
            create_arm_input("gello")

    def test_yaml_validation_errors(self, tmp_path: Path) -> None:
        bad_root = tmp_path / "bad_root.yaml"
        bad_root.write_text("- not-a-mapping\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            load_gello_yaml(bad_root)

        bad_key = tmp_path / "bad_key.yaml"
        bad_key.write_text(
            "arms:\n  - side: left\n    port: /dev/ttyUSB0\n    joint_ids: [1]\n"
            "    joint_signs: [1.0]\n    joint_offsets: [0.0]\n    bogus: 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unknown keys"):
            load_gello_yaml(bad_key)

        dup_side = tmp_path / "dup_side.yaml"
        dup_side.write_text(
            "arms:\n"
            "  - side: left\n    port: /dev/ttyUSB0\n    joint_ids: [1]\n"
            "    joint_signs: [1.0]\n    joint_offsets: [0.0]\n"
            "  - side: left\n    port: /dev/ttyUSB1\n    joint_ids: [1]\n"
            "    joint_signs: [1.0]\n    joint_offsets: [0.0]\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate arm side"):
            load_gello_yaml(dup_side)

    def test_reference_example_yamls_load_cleanly(self) -> None:
        franka_path = REPO_ROOT / "configs" / "gello_franka_duo.example.yaml"
        ur6_path = REPO_ROOT / "configs" / "gello_ur6.example.yaml"

        franka_arms = load_gello_yaml(franka_path)
        assert [a.side for a in franka_arms] == ["left", "right"]
        assert franka_arms[0].joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert franka_arms[0].start_joints == FRANKA7_START_JOINTS_DUO_LEFT
        assert franka_arms[1].start_joints == FRANKA7_START_JOINTS_DUO_RIGHT
        assert franka_arms[0].baudrate == 57600
        assert franka_arms[0].stale_timeout_s == 0.25
        assert franka_arms[0].max_joint_jump_rad == 0.35
        assert franka_arms[0].disable_torque_on_start is True
        assert franka_arms[0].gripper is None
        assert "4303A73A5157375037202020FF100616" in franka_arms[0].port
        assert "17E84ADC5157375037202020FF10131E" in franka_arms[1].port

        ur6_arms = load_gello_yaml(ur6_path)
        assert [a.side for a in ur6_arms] == ["left", "right"]
        assert ur6_arms[0].joint_names == UR6_JOINT_PROFILE.arms["left"].joint_names
        assert ur6_arms[1].joint_names == UR6_JOINT_PROFILE.arms["right"].joint_names
        assert ur6_arms[0].joint_signs == (1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert ur6_arms[0].joint_offsets_rad == pytest.approx(
            (0.0, 3 * math.pi / 2, math.pi / 2, math.pi / 2, 0.0, 3 * math.pi / 2)
        )
        assert ur6_arms[0].gripper == GelloGripperConfig(
            motor_id=7, open_deg=20.0, close_deg=-22.0
        )
        assert ur6_arms[1].joint_offsets_rad == pytest.approx(
            (
                math.pi,
                5 * math.pi / 2,
                5 * math.pi / 2,
                5 * math.pi / 2,
                math.pi,
                3 * math.pi / 2,
            )
        )
        assert ur6_arms[1].gripper == GelloGripperConfig(
            motor_id=7, open_deg=286.0, close_deg=248.0
        )

    def test_cli_calibrate_gello_interactive_merge_and_dry_mode(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_yaml = tmp_path / "dual_gello.yaml"
        franka_signs = franka7_gello_config().joint_signs

        # 1. Calibrate left arm interactively via mock bus + explicit closed gripper read.
        left_k = (0, 2, -1, 1, 0, 3, -2)
        left_expected_off = tuple(k * (math.pi / 2.0) for k in left_k)
        left_raw_joints = tuple(
            o + s * (q + 0.01)
            for o, s, q in zip(
                left_expected_off,
                franka_signs,
                FRANKA7_START_JOINTS_DUO_LEFT,
                strict=True,
            )
        )
        left_reads = [
            (*left_raw_joints, math.radians(20.0)),
            (*left_raw_joints, math.radians(-22.0)),
        ]
        disable_calls: list[tuple[int, ...]] = []

        class _CalMockBus:
            def __init__(self, reads: list[tuple[float, ...]]) -> None:
                self._reads = list(reads)
                self.closed = False

            def disable_torque(self, motor_ids: Sequence[int]) -> None:
                disable_calls.append(tuple(motor_ids))

            def read_raw_radians(self) -> tuple[float, ...]:
                return self._reads.pop(0)

            def close(self) -> None:
                self.closed = True

        prompts: list[str] = []
        replies = iter(["", "c"])

        def fake_input(prompt: str) -> str:
            prompts.append(prompt)
            return next(replies)

        report_left = run_calibrate_gello(
            preset="franka7",
            side="left",
            port="/dev/ttyUSB0",
            start_joints=FRANKA7_START_JOINTS_DUO_LEFT,
            gripper_id=8,
            output=out_yaml,
            input_fn=fake_input,
            bus_factory=lambda _c: _CalMockBus(left_reads),
        )
        assert disable_calls == [(1, 2, 3, 4, 5, 6, 7, 8)]
        assert len(prompts) == 2
        assert report_left["joint_offsets"] == pytest.approx(
            left_expected_off, abs=1e-12
        )
        assert report_left["max_residual_rad"] == pytest.approx(0.01, abs=1e-9)
        assert report_left["gripper"] == {
            "motor_id": 8,
            "open_deg": pytest.approx(20.0),
            "close_deg": pytest.approx(-22.0),
        }
        assert report_left["arms_in_file"] == ["left"]

        # 2. Calibrate right arm via CLI --raw-rad and verify merge preserves left side!
        right_k = (1, 0, 2, -1, 3, 0, 1)
        right_expected_off = tuple(k * (math.pi / 2.0) for k in right_k)
        right_raw_joints = tuple(
            o + s * q
            for o, s, q in zip(
                right_expected_off,
                franka_signs,
                FRANKA7_START_JOINTS_SINGLE,
                strict=True,
            )
        )
        rc = cli_main(
            [
                "calibrate-gello",
                "--preset",
                "franka7",
                "--side",
                "right",
                "--port",
                "/dev/ttyUSB1",
                "--raw-rad",
                ",".join(f"{v:.12f}" for v in right_raw_joints),
                "--output",
                str(out_yaml),
            ]
        )
        assert rc == 0
        report_right = json.loads(capsys.readouterr().out)
        assert report_right["arms_in_file"] == ["left", "right"]
        assert report_right["joint_offsets"] == pytest.approx(
            right_expected_off, abs=1e-12
        )
        assert report_right["max_residual_rad"] == pytest.approx(0.0, abs=1e-9)

        merged = load_gello_yaml(out_yaml)
        assert [c.side for c in merged] == ["left", "right"]
        assert merged[0].port == "/dev/ttyUSB0"
        assert merged[0].gripper is not None
        assert merged[1].port == "/dev/ttyUSB1"
        assert merged[1].gripper is None

    def test_cli_run_gello_config_wiring(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg_path = tmp_path / "gello_run.yaml"
        save_gello_yaml(cfg_path, (franka7_gello_config("left", port="/dev/ttyUSB9"),))

        captured_arm_inputs: list[Any] = []

        class _FakeSink:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class _FakeSession:
            def __init__(
                self, _profile: Any, _cfg: Any, _sink: Any, **kwargs: Any
            ) -> None:
                captured_arm_inputs.append(kwargs["arm_input"])

            def run(self, **_kwargs: Any) -> Any:
                from dataclasses import dataclass

                @dataclass
                class _Stats:
                    ticks: int = 0

                return _Stats()

        monkeypatch.setattr(cli_main_module, "StatorControlSink", _FakeSink)
        monkeypatch.setattr(cli_main_module, "TeleopSession", _FakeSession)

        rc = cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(cfg_path),
                "--max-ticks",
                "1",
            ]
        )
        assert rc == 0
        assert json.loads(capsys.readouterr().out) == {"ticks": 0}
        assert len(captured_arm_inputs) == 1
        arm_in = captured_arm_inputs[0]
        assert isinstance(arm_in, GelloArmInput)
        assert arm_in._arms[0].port == "/dev/ttyUSB9"

    def test_poll_interval_and_filter_min_cutoff_yaml_and_defaults(
        self, tmp_path: Path
    ) -> None:
        from stator_teleop.inputs.gello import DEFAULT_POLL_INTERVAL_S

        assert DEFAULT_POLL_INTERVAL_S == pytest.approx(0.0002)
        default_cfg = franka7_gello_config("left", port="/dev/ttyUSB0")
        assert default_cfg.poll_interval_s == pytest.approx(0.0002)
        assert default_cfg.filter_min_cutoff is None

        default_adapter = GelloArmInput((default_cfg,))
        assert default_adapter._poll_interval_s == pytest.approx(0.0002)

        yaml_path = tmp_path / "gello_latency.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "arms:",
                    "  - side: left",
                    "    port: /dev/ttyUSB0",
                    "    joint_ids: [1, 2]",
                    "    joint_signs: [1, -1]",
                    "    joint_offsets: [0.0, 0.0]",
                    "    poll_interval_s: 0.0005",
                    "    filter_min_cutoff: 4.5",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        arms = load_gello_yaml(yaml_path)
        assert arms[0].poll_interval_s == pytest.approx(0.0005)
        assert arms[0].filter_min_cutoff == pytest.approx(4.5)

        roundtrip = tmp_path / "roundtrip_latency.yaml"
        save_gello_yaml(roundtrip, arms)
        assert load_gello_yaml(roundtrip) == arms

        bus = _StepMockBus()
        adapter = GelloArmInput.from_yaml(yaml_path, bus_factory=lambda _c: bus)
        assert adapter._poll_interval_s == pytest.approx(0.0005)
        assert adapter.side_filter_min_cutoff == {"left": 4.5}
        adapter.start()
        try:
            assert adapter._pollers["left"]._interval_s == pytest.approx(0.0005)
        finally:
            adapter.close()

        with pytest.raises(ValueError, match="poll_interval_s"):
            GelloArmConfig(
                side="left",
                joint_ids=(1,),
                joint_names=("j1",),
                joint_signs=(1.0,),
                joint_offsets_rad=(0.0,),
                poll_interval_s=-0.001,
            )
        with pytest.raises(ValueError, match="filter_min_cutoff"):
            GelloArmConfig(
                side="left",
                joint_ids=(1,),
                joint_names=("j1",),
                joint_signs=(1.0,),
                joint_offsets_rad=(0.0,),
                filter_min_cutoff=-1.0,
            )

    def test_cli_run_joint_filter_cutoff_defaults_and_overrides(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from stator_teleop.core import OneEuroConfig

        cfg_path = tmp_path / "gello_filter.yaml"
        save_gello_yaml(cfg_path, (franka7_gello_config("left", port="/dev/ttyUSB9"),))

        yaml_cutoff_path = tmp_path / "gello_yaml_cutoff.yaml"
        save_gello_yaml(
            yaml_cutoff_path,
            (franka7_gello_config("left", port="/dev/ttyUSB9", filter_min_cutoff=3.5),),
        )

        captured_configs: list[Any] = []

        class _FakeSink:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class _FakeSession:
            def __init__(
                self, _profile: Any, cfg: Any, _sink: Any, **_kwargs: Any
            ) -> None:
                captured_configs.append(cfg)

            def run(self, **_kwargs: Any) -> Any:
                from dataclasses import dataclass

                @dataclass
                class _Stats:
                    ticks: int = 0

                return _Stats()

        monkeypatch.setattr(cli_main_module, "StatorControlSink", _FakeSink)
        monkeypatch.setattr(cli_main_module, "TeleopSession", _FakeSession)

        # 1. --arm-input gello defaults to One-Euro disabled (None)
        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "gello",
                    "--gello-config",
                    str(cfg_path),
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping.one_euro is None

        # 2. --arm-input gello --joint-filter-cutoff 5.0 re-enables filter at 5.0 Hz
        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "gello",
                    "--gello-config",
                    str(cfg_path),
                    "--joint-filter-cutoff",
                    "5.0",
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping.one_euro == OneEuroConfig(
            min_cutoff=5.0, beta=0.3, d_cutoff=1.0
        )

        # 3. Non-GELLO joint input keeps 2.0 Hz default unless overridden to 0.0
        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "synthetic-joint",
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping.one_euro == OneEuroConfig(
            min_cutoff=2.0, beta=0.3, d_cutoff=1.0
        )

        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "synthetic-joint",
                    "--joint-filter-cutoff",
                    "0.0",
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping.one_euro is None

        # 4. Per-arm YAML filter_min_cutoff applies when CLI flag omitted, overridden by CLI flag
        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "gello",
                    "--gello-config",
                    str(yaml_cutoff_path),
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping_overrides[
            "left"
        ].one_euro == OneEuroConfig(min_cutoff=3.5, beta=0.3, d_cutoff=1.0)

        assert (
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "gello",
                    "--gello-config",
                    str(yaml_cutoff_path),
                    "--joint-filter-cutoff",
                    "0.0",
                    "--max-ticks",
                    "1",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert captured_configs[-1].joint_arm_mapping_overrides["left"].one_euro is None

        # 5. Negative cutoff rejected
        with pytest.raises(ValueError, match="joint-filter-cutoff"):
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "gello",
                    "--gello-config",
                    str(cfg_path),
                    "--joint-filter-cutoff",
                    "-1.0",
                ]
            )


class TestSyntheticJointArmInput:
    def test_starts_at_exact_base_q_and_oscillates_within_amplitude(self) -> None:
        left_base = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
        right_base = (0.1, -0.60, -0.2, -2.10, 0.15, 1.40, 0.50)
        left_names = FRANKA_SHARPA_PROFILE.arms["left"].joint_names
        right_names = FRANKA_SHARPA_PROFILE.arms["right"].joint_names

        adapter = SyntheticJointArmInput(
            {"left": left_base, "right": right_base},
            joint_names={"left": left_names, "right": right_names},
            amplitude_rad=0.12,
            period_s=4.0,
            active_indices=(0, 3),
            gripped=True,
        )
        assert adapter.name == "synthetic_joint_arm"
        adapter.start()

        # At t=0 (relative to first poll), positions must be exact base_q.
        s0 = adapter.poll(10.0)
        assert set(s0) == {"left", "right"}
        assert s0["left"].positions == left_base
        assert s0["right"].positions == right_base
        assert s0["left"].joint_names == left_names
        assert s0["right"].joint_names == right_names
        assert s0["left"].gripped is True
        assert s0["left"].stamp_s == 10.0

        # JointArmMapper engages immediately at t=0 with zero alignment error.
        mapper = JointArmMapper(
            JointArmMappingConfig(start_align_tol_rad=1e-6, slew_rate_rad_s=0.0),
            dof=7,
        )
        mapper.begin_align()
        engaged = mapper.step(s0["left"], left_base, now_s=10.0)
        assert engaged == pytest.approx(left_base, abs=1e-12)
        assert mapper.state == "engaged"

        # Quarter period (elapsed=1.0s): active joints at base + amplitude.
        s_quarter = adapter.poll(11.0)
        for idx, (val, base) in enumerate(
            zip(s_quarter["left"].positions, left_base, strict=True)
        ):
            if idx in (0, 3):
                assert val == pytest.approx(base + 0.12, abs=1e-12)
            else:
                assert val == base

        # Three-quarter period (elapsed=3.0s): active joints at base - amplitude.
        s_three_quarter = adapter.poll(13.0)
        for idx, (val, base) in enumerate(
            zip(s_three_quarter["right"].positions, right_base, strict=True)
        ):
            if idx in (0, 3):
                assert val == pytest.approx(base - 0.12, abs=1e-12)
            else:
                assert val == base

        # Verify bounded oscillation across a dense sweep.
        for step in range(41):
            t = 10.0 + step * 0.1
            sample = adapter.poll(t)["left"]
            for idx, (val, base) in enumerate(
                zip(sample.positions, left_base, strict=True)
            ):
                if idx in (0, 3):
                    assert abs(val - base) <= 0.12 + 1e-12
                else:
                    assert val == base

        # close() + start() resets t0.
        adapter.close()
        adapter.start()
        s_reset = adapter.poll(99.0)
        assert s_reset["left"].positions == left_base
        assert adapter.poll(float("nan")) == {}

    def test_synthetic_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            SyntheticJointArmInput({})
        with pytest.raises(ValueError, match="amplitude_rad"):
            SyntheticJointArmInput({"left": (0.0,) * 6}, amplitude_rad=-0.1)
        with pytest.raises(ValueError, match="period_s"):
            SyntheticJointArmInput({"left": (0.0,) * 6}, period_s=0.0)
        with pytest.raises(ValueError, match="out of range"):
            SyntheticJointArmInput({"left": (0.0,) * 6}, active_indices=(0, 6))
        with pytest.raises(ValueError, match="must match base DOF"):
            SyntheticJointArmInput(
                {"left": (0.0,) * 6},
                joint_names={"left": ("j1", "j2")},
            )


class TestGelloRelativeMetadataAndDirectionCorrection:
    def test_direction_correction_sensitivity_delta_and_default_gripped_yaml(
        self, tmp_path: Path
    ) -> None:
        yaml_path = tmp_path / "gello_relative.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "arms:",
                    "  - side: left",
                    "    port: /dev/ttyUSB0",
                    "    baudrate: 57600",
                    "    joint_ids: [1, 2, 3]",
                    "    joint_signs: [1, -1, 1]",
                    "    direction_correction: [1, 1, -1]",
                    "    joint_sensitivity: [0.7, 0.8, 1.0]",
                    "    max_relative_delta: [1.5, 1.5, 1.2]",
                    "    default_gripped: false",
                    "    mapping_mode: relative",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        arms = load_gello_yaml(yaml_path)
        assert len(arms) == 1
        cfg = arms[0]
        assert cfg.joint_signs == (1.0, -1.0, 1.0)
        assert cfg.direction_correction == (1.0, 1.0, -1.0)
        assert cfg.effective_joint_signs == (1.0, -1.0, -1.0)
        assert cfg.joint_offsets_rad == (0.0, 0.0, 0.0)
        assert cfg.joint_sensitivity == (0.7, 0.8, 1.0)
        assert cfg.max_relative_delta == (1.5, 1.5, 1.2)
        assert cfg.default_gripped is False
        assert cfg.mapping_mode == "relative"

        # Roundtrip through save_gello_yaml -> load_gello_yaml preserves all fields
        roundtrip_path = tmp_path / "roundtrip.yaml"
        save_gello_yaml(roundtrip_path, arms)
        reloaded = load_gello_yaml(roundtrip_path)
        assert reloaded == arms

        # GelloArmInput.from_yaml applies direction_correction and YAML default_gripped=False
        bus = _StepMockBus()
        adapter = GelloArmInput.from_yaml(
            yaml_path,
            bus_factory=lambda _c: bus,
            poll_interval_s=0.001,
        )
        assert adapter.side_joint_sensitivity == {"left": (0.7, 0.8, 1.0)}
        assert adapter.side_max_relative_delta == {"left": (1.5, 1.5, 1.2)}
        assert adapter.arm_configs["left"].mapping_mode == "relative"

        adapter.start()
        try:
            bus.push((0.1, 0.2, 0.3))
            sample = _wait_for_samples(adapter, 1.0, ("left",))["left"]
            assert sample.gripped is False
            # effective_joint_signs = (1, -1, -1)
            assert sample.positions == pytest.approx((0.1, -0.2, -0.3), abs=1e-12)
        finally:
            adapter.close()

        # Explicit default_gripped=True overrides YAML default_gripped=False
        bus2 = _StepMockBus()
        adapter_override = GelloArmInput.from_yaml(
            yaml_path,
            bus_factory=lambda _c: bus2,
            default_gripped=True,
            poll_interval_s=0.001,
        )
        adapter_override.start()
        try:
            bus2.push((0.1, 0.2, 0.3))
            sample2 = _wait_for_samples(adapter_override, 1.0, ("left",))["left"]
            assert sample2.gripped is True
        finally:
            adapter_override.close()

    def test_invalid_relative_gello_config_fields_rejected(self) -> None:
        with pytest.raises(ValueError, match="direction_correction"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                direction_correction=(1.0, 2.0),
            )
        with pytest.raises(ValueError, match="joint_sensitivity"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                joint_sensitivity=(1.0, -0.5),
            )
        with pytest.raises(ValueError, match="max_relative_delta"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                max_relative_delta=(1.0,),
            )
        with pytest.raises(ValueError, match="mapping_mode"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                mapping_mode="invalid",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_target_velocity"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                max_target_velocity=(0.8,),
            )
        with pytest.raises(ValueError, match="max_target_velocity"):
            GelloArmConfig(
                side="left",
                joint_ids=(1, 2),
                joint_names=("j1", "j2"),
                joint_signs=(1.0, 1.0),
                joint_offsets_rad=(0.0, 0.0),
                max_target_velocity=(0.8, -0.1),
            )

    def test_max_target_velocity_yaml_scalar_vector_and_roundtrip(
        self, tmp_path: Path
    ) -> None:
        yaml_path = tmp_path / "gello_vel.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    "arms:",
                    "  - side: left",
                    "    port: /dev/ttyUSB0",
                    "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                    "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                    "    mapping_mode: relative",
                    "    max_target_velocity: [0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0]",
                    "  - side: right",
                    "    port: /dev/ttyUSB1",
                    "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                    "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                    "    mapping_mode: relative",
                    "    max_target_velocity: 1.25",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        arms = load_gello_yaml(yaml_path)
        assert len(arms) == 2
        assert arms[0].max_target_velocity == (0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0)
        assert arms[1].max_target_velocity == (1.25,) * 7

        roundtrip_path = tmp_path / "gello_vel_roundtrip.yaml"
        save_gello_yaml(roundtrip_path, arms)
        reloaded = load_gello_yaml(roundtrip_path)
        assert reloaded == arms

        adapter = GelloArmInput.from_yaml(
            yaml_path,
            bus_factory=lambda _c: _StepMockBus(),
            poll_interval_s=0.001,
        )
        assert adapter.side_max_target_velocity == {
            "left": (0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0),
            "right": (1.25,) * 7,
        }

        # Reject bool and wrong-length max_target_velocity in YAML
        bad_bool = tmp_path / "bad_bool.yaml"
        bad_bool.write_text(
            "\n".join(
                [
                    "arms:",
                    "  - side: left",
                    "    port: /dev/ttyUSB0",
                    "    joint_ids: [1, 2]",
                    "    joint_signs: [1, 1]",
                    "    mapping_mode: relative",
                    "    max_target_velocity: true",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="max_target_velocity"):
            load_gello_yaml(bad_bool)

        bad_len = tmp_path / "bad_len.yaml"
        bad_len.write_text(
            "\n".join(
                [
                    "arms:",
                    "  - side: left",
                    "    port: /dev/ttyUSB0",
                    "    joint_ids: [1, 2, 3]",
                    "    joint_signs: [1, 1, 1]",
                    "    mapping_mode: relative",
                    "    max_target_velocity: [0.8, 1.0]",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="max_target_velocity"):
            load_gello_yaml(bad_len)

    def test_car_gello_franka_yaml_loads_and_polls_cleanly(self) -> None:
        car_yaml = REPO_ROOT / "configs" / "gello_franka_car.yaml"
        buses: dict[ArmSide, _StepMockBus] = {
            "left": _StepMockBus(),
            "right": _StepMockBus(),
        }
        adapter = GelloArmInput.from_yaml(
            car_yaml,
            bus_factory=lambda cfg: buses[cfg.side],
            poll_interval_s=0.001,
        )
        assert set(adapter.arm_configs) == {"left", "right"}
        left_cfg = adapter.arm_configs["left"]
        right_cfg = adapter.arm_configs["right"]

        assert (
            left_cfg.port
            == "/dev/serial/by-id/usb-ROBOTIS_OpenRB-150_4303A73A5157375037202020FF100616-if00"
        )
        assert (
            right_cfg.port
            == "/dev/serial/by-id/usb-ROBOTIS_OpenRB-150_17E84ADC5157375037202020FF10131E-if00"
        )
        assert left_cfg.baudrate == 57600
        assert right_cfg.baudrate == 57600
        assert left_cfg.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert right_cfg.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0)
        assert left_cfg.direction_correction == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        assert right_cfg.direction_correction == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        assert left_cfg.joint_sensitivity == (0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0)
        assert right_cfg.joint_sensitivity == (0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0)
        assert left_cfg.max_relative_delta == (1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5)
        assert right_cfg.max_relative_delta == (
            5.80,
            3.67,
            5.80,
            2.96,
            5.75,
            4.18,
            6.10,
        )
        expected_max_vel = (0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0)
        assert left_cfg.max_target_velocity == expected_max_vel
        assert right_cfg.max_target_velocity == expected_max_vel
        assert adapter.side_max_target_velocity == {
            "left": expected_max_vel,
            "right": expected_max_vel,
        }
        assert left_cfg.default_gripped is False
        assert right_cfg.default_gripped is False
        assert left_cfg.mapping_mode == "relative"
        assert right_cfg.mapping_mode == "relative"

        adapter.start()
        try:
            buses["left"].push((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))
            buses["right"].push((-0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7))
            samples = _wait_for_samples(adapter, 1.0, ("left", "right"))
            assert samples["left"].gripped is False
            assert samples["right"].gripped is False
            assert samples["left"].positions == pytest.approx(
                (0.1, -0.2, 0.3, -0.4, 0.5, 0.6, 0.7), abs=1e-12
            )
            assert samples["right"].positions == pytest.approx(
                (-0.1, -0.2, -0.3, -0.4, -0.5, 0.6, -0.7), abs=1e-12
            )
        finally:
            adapter.close()

    def test_dynamixel_open_and_gello_start_set_serial_timeout_to_prevent_busy_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeSerial:
            def __init__(self, timeout: float = 0.0) -> None:
                self.timeout = timeout

        created_handlers: list[Any] = []

        class FakePortHandler:
            def __init__(self, port: str) -> None:
                self.port = port
                self.ser: FakeSerial | None = None
                self.closed = False
                created_handlers.append(self)

            def openPort(self) -> bool:
                self.ser = FakeSerial(timeout=0.0)
                return True

            def setBaudRate(self, baudrate: int) -> bool:
                # Mirror dynamixel_sdk PortHandler.setBaudRate() -> setupPort(),
                # which recreates self.ser with timeout=0.
                self.ser = FakeSerial(timeout=0.0)
                return True

            def closePort(self) -> None:
                self.closed = True

        class FakePacketHandler:
            def __init__(self, protocol_version: float) -> None:
                self.protocol_version = protocol_version

            def write1ByteTxRx(
                self, port_handler: Any, dxl_id: int, addr: int, val: int
            ) -> tuple[int, int]:
                return (0, 0)

        class FakeGroupSyncRead:
            def __init__(
                self, port_handler: Any, packet_handler: Any, addr: int, length: int
            ) -> None:
                self.ids: list[int] = []

            def addParam(self, dxl_id: int) -> bool:
                self.ids.append(dxl_id)
                return True

            def txRxPacket(self) -> int:
                return 0

            def isAvailable(self, dxl_id: int, addr: int, length: int) -> bool:
                return True

            def getData(self, dxl_id: int, addr: int, length: int) -> int:
                return 0

            def clearParam(self) -> None:
                self.ids.clear()

        fake_dxl = types.ModuleType("dynamixel_sdk")
        fake_dxl.COMM_SUCCESS = 0  # type: ignore[attr-defined]
        fake_dxl.PortHandler = FakePortHandler  # type: ignore[attr-defined]
        fake_dxl.PacketHandler = FakePacketHandler  # type: ignore[attr-defined]
        fake_dxl.GroupSyncRead = FakeGroupSyncRead  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "dynamixel_sdk", fake_dxl)

        cfg = ur6_gello_config("left", port="/dev/ttyUSB0")
        bus = DynamixelSdkBus.open(cfg)
        try:
            assert len(created_handlers) == 1
            assert created_handlers[0].ser is not None
            assert created_handlers[0].ser.timeout == pytest.approx(0.01)
        finally:
            bus.close()

        bus_custom = DynamixelSdkBus.open(cfg, serial_timeout_s=0.025)
        try:
            assert created_handlers[-1].ser is not None
            assert created_handlers[-1].ser.timeout == pytest.approx(0.025)
        finally:
            bus_custom.close()

        # GelloArmInput.start() also configures ser.timeout == 0.01 on opened ports.
        adapter = GelloArmInput([cfg])
        adapter.start()
        try:
            assert created_handlers[-1].ser is not None
            assert created_handlers[-1].ser.timeout == pytest.approx(0.01)
        finally:
            adapter.close()

        with pytest.raises(ValueError, match="serial_timeout_s"):
            DynamixelSdkBus.open(cfg, serial_timeout_s=-0.01)

    def test_default_gello_ur_is_side_aware_and_cli_passes_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dual = create_arm_input("gello-ur")
        assert isinstance(dual, GelloArmInput)
        assert list(dual.arm_configs) == ["left", "right"]
        assert dual.arm_configs["left"].port == "/dev/ttyUSB0"
        assert dual.arm_configs["right"].port == "/dev/ttyUSB1"
        assert (
            dual.arm_configs["left"].joint_names
            == UR6_JOINT_PROFILE.arms["left"].joint_names
        )
        assert (
            dual.arm_configs["right"].joint_names
            == UR6_JOINT_PROFILE.arms["right"].joint_names
        )

        left_only = create_arm_input("gello-ur", profile="ur5e-left-o30i")
        assert isinstance(left_only, GelloArmInput)
        assert list(left_only.arm_configs) == ["left"]
        assert left_only.arm_configs["left"].port == "/dev/ttyUSB0"

        right_only = create_arm_input("gello-ur", profile=UR5E_RIGHT_O30I_PROFILE)
        assert isinstance(right_only, GelloArmInput)
        assert list(right_only.arm_configs) == ["right"]
        assert right_only.arm_configs["right"].port == "/dev/ttyUSB0"
        assert (
            right_only.arm_configs["right"].joint_names
            == UR6_JOINT_PROFILE.arms["right"].joint_names
        )

        right_custom = create_arm_input(
            "gello-ur",
            profile="ur5e-o30i",
            sides=("right",),
            right_port="/dev/ttyUSB7",
        )
        assert isinstance(right_custom, GelloArmInput)
        assert list(right_custom.arm_configs) == ["right"]
        assert right_custom.arm_configs["right"].port == "/dev/ttyUSB7"

        captured: dict[str, Any] = {}

        class _CapturingSession:
            def __init__(
                self, profile: Any, config: Any, sink: Any, **kwargs: Any
            ) -> None:
                captured["arm_input"] = kwargs.get("arm_input")

            def run(self, **kwargs: Any) -> Any:
                from stator_teleop.session.session import SessionStats

                return SessionStats(ticks=1)

        monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)
        rc = cli_main(
            [
                "run",
                "--profile",
                "ur5e-right-o30i",
                "--arm-input",
                "gello-ur",
                "--no-tui",
                "--max-ticks",
                "1",
            ]
        )
        assert rc == 0
        cli_arm = captured["arm_input"]
        assert isinstance(cli_arm, GelloArmInput)
        assert list(cli_arm.arm_configs) == ["right"]
        assert cli_arm.arm_configs["right"].port == "/dev/ttyUSB0"
