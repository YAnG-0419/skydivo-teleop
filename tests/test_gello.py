from __future__ import annotations

import builtins
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
import math
import sys
import types
from typing import Any

import pytest

from stator_teleop.core import (
    FRANKA_SHARPA_PROFILE,
    UR6_JOINT_PROFILE,
    ArmJointSample,
    JointArmMappingConfig,
)
from stator_teleop.inputs.gello import (
    ADDR_PRESENT_POSITION,
    DYNAMIXEL_PROTOCOL_VERSION,
    LEN_PRESENT_POSITION,
    GelloArmConfig,
    GelloArmInput,
    SyntheticJointArmInput,
    calibrate_gello_offsets,
    franka7_gello_config,
    ur6_gello_config,
)
from stator_teleop.mapping import JointArmMapper


def _block_import(monkeypatch: pytest.MonkeyPatch, blocked_name: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == blocked_name or name.startswith(f"{blocked_name}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, blocked_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


class TestGelloPresetsAndConfig:
    def test_ur6_preset_defaults_and_overrides(self) -> None:
        cfg = ur6_gello_config()
        assert cfg.side == "left"
        assert cfg.joint_ids == (1, 2, 3, 4, 5, 6)
        assert cfg.joint_names == UR6_JOINT_PROFILE.arms["left"].joint_names
        assert cfg.joint_names == (
            "ur_joint1",
            "ur_joint2",
            "ur_joint3",
            "ur_joint4",
            "ur_joint5",
            "ur_joint6",
        )
        assert cfg.joint_signs == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        assert cfg.joint_offsets_rad == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert cfg.port == "/dev/ttyUSB0"
        assert cfg.baudrate == 57600
        assert cfg.stale_timeout_s == 0.2

        custom = ur6_gello_config(
            "right",
            port="/dev/ttyUSB1",
            joint_offsets_rad=(0.1, -0.2, 0.3, -0.4, 0.5, -0.6),
            joint_signs=(1, -1, 1, -1, 1, -1),
        )
        assert custom.side == "right"
        assert custom.port == "/dev/ttyUSB1"
        assert custom.joint_signs == (1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
        assert custom.joint_offsets_rad == (0.1, -0.2, 0.3, -0.4, 0.5, -0.6)

        with pytest.raises(FrozenInstanceError):
            cfg.port = "/dev/ttyUSB9"  # type: ignore[misc]

    def test_franka7_preset_matches_profile(self) -> None:
        left_cfg = franka7_gello_config("left")
        right_cfg = franka7_gello_config("right", port="/dev/ttyUSB1")

        assert left_cfg.joint_ids == (1, 2, 3, 4, 5, 6, 7)
        assert left_cfg.joint_names == FRANKA_SHARPA_PROFILE.arms["left"].joint_names
        assert left_cfg.joint_signs == (1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0)
        assert left_cfg.joint_offsets_rad == (0.0,) * 7

        assert right_cfg.side == "right"
        assert right_cfg.port == "/dev/ttyUSB1"
        assert right_cfg.joint_names == FRANKA_SHARPA_PROFILE.arms["right"].joint_names
        assert right_cfg.joint_signs == (1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0)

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


class TestCalibrateGelloOffsets:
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
    def test_sign_offset_mapping_grip_and_read_only_surface(self) -> None:
        cfg = franka7_gello_config(
            "left",
            joint_offsets_rad=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
        )
        raw_values = [1.5, 2.25, 2.75, 4.5, 5.1, 5.5, 7.2]
        closed_calls: list[str] = []

        class _ClosableReader:
            def __call__(self) -> Sequence[float]:
                return raw_values

            def close(self) -> None:
                closed_calls.append(cfg.side)

        adapter = GelloArmInput(
            [cfg],
            reader_factory=lambda _c: _ClosableReader(),
            default_gripped=True,
        )
        assert adapter.name == "gello"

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
        samples = adapter.poll(10.0)
        assert set(samples) == {"left"}
        sample = samples["left"]
        assert isinstance(sample, ArmJointSample)
        assert sample.is_valid()
        assert sample.gripped is True
        assert sample.stamp_s == 10.0
        assert sample.joint_names == cfg.joint_names

        expected = tuple(
            s * (r - o)
            for s, r, o in zip(
                cfg.joint_signs, raw_values, cfg.joint_offsets_rad, strict=True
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
        assert closed_calls == ["left"]

    def test_non_finite_wrong_length_and_stale_timeout_drop(self) -> None:
        cfg = ur6_gello_config("left", stale_timeout_s=0.2)
        readings: list[Sequence[float] | None] = [
            (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),  # t=1.0 valid
            None,  # t=1.15 within stale_timeout_s -> cached
            None,  # t=1.25 > stale_timeout_s -> dropped
            (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),  # t=1.30 recovers
            (0.2, float("nan"), 0.4, 0.5, 0.6, 0.7),  # t=1.32 non-finite -> rejected
            (0.2, float("inf"), 0.4, 0.5, 0.6, 0.7),  # t=1.34 non-finite -> rejected
            (0.2, 0.3),  # t=1.36 wrong length -> rejected
        ]
        idx = 0

        def reader() -> Sequence[float] | None:
            nonlocal idx
            val = readings[idx]
            idx += 1
            return val

        adapter = GelloArmInput([cfg], reader_factory=lambda _c: reader)
        adapter.start()

        s0 = adapter.poll(1.0)
        assert "left" in s0
        assert s0["left"].stamp_s == 1.0
        assert s0["left"].positions == pytest.approx((0.1, 0.2, 0.3, 0.4, 0.5, 0.6))

        s1 = adapter.poll(1.15)
        assert "left" in s1
        assert s1["left"].stamp_s == 1.0
        assert s1["left"].positions == s0["left"].positions

        s2 = adapter.poll(1.25)
        assert s2 == {}

        s3 = adapter.poll(1.30)
        assert "left" in s3
        assert s3["left"].stamp_s == 1.30

        assert adapter.poll(1.32) == {}
        assert adapter.poll(1.34) == {}
        assert adapter.poll(1.36) == {}
        assert adapter.poll(float("nan")) == {}
        adapter.close()

    def test_missing_dynamixel_sdk_raises_clear_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_import(monkeypatch, "dynamixel_sdk")
        adapter = GelloArmInput([ur6_gello_config("left")])
        with pytest.raises(RuntimeError, match="dynamixel_sdk"):
            adapter.start()

    def test_dynamixel_protocol2_read_only_sync_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened_ports: list[str] = []
        closed_ports: list[str] = []
        sync_read_args: list[tuple[int, int]] = []
        protocol_versions: list[float] = []

        # Include a negative multi-turn two's-complement 32-bit value (-1024 ticks = -pi/2)
        ticks_by_id: dict[int, int] = {
            1: 0,
            2: 1024,
            3: 2048,
            4: 4096,
            5: (1 << 32) - 1024,
            6: 512,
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

            def write1ByteTxRx(self, *args: Any, **kwargs: Any) -> None:
                raise AssertionError("GELLO adapter must never write to Dynamixel")

            def write4ByteTxRx(self, *args: Any, **kwargs: Any) -> None:
                raise AssertionError("GELLO adapter must never write to Dynamixel")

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

        left_cfg = ur6_gello_config("left", port="/dev/ttyUSB0")
        right_cfg = GelloArmConfig(
            side="right",
            joint_ids=(1, 2, 3, 4, 5, 6),
            joint_names=left_cfg.joint_names,
            joint_signs=left_cfg.joint_signs,
            joint_offsets_rad=left_cfg.joint_offsets_rad,
            port="/dev/ttyUSB0",
        )
        adapter = GelloArmInput([left_cfg, right_cfg])
        adapter.start()

        assert protocol_versions == [DYNAMIXEL_PROTOCOL_VERSION]
        assert opened_ports == ["/dev/ttyUSB0"]
        assert sync_read_args == [
            (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION),
            (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION),
        ]

        samples = adapter.poll(2.0)
        assert set(samples) == {"left", "right"}
        expected_rad = (
            0.0,
            math.pi / 2.0,
            math.pi,
            2.0 * math.pi,
            -math.pi / 2.0,
            math.pi / 4.0,
        )
        assert samples["left"].positions == pytest.approx(expected_rad, abs=1e-12)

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

        mapper = JointArmMapper(
            JointArmMappingConfig(start_align_tol_rad=0.1, slew_rate_rad_s=0.0),
            dof=7,
        )
        mapper.begin_align()

        uncal_sample = uncalibrated_input.poll(1.0)["left"]
        assert mapper.step(uncal_sample, robot_home, now_s=1.0) is None
        assert mapper.state == "aligning"
        assert mapper.last_align_error_rad is not None
        assert mapper.last_align_error_rad > 0.1
        uncalibrated_input.close()

        # Calibrated GELLO aligns exactly at robot_home -> JointArmMapper engages cleanly.
        offsets = calibrate_gello_offsets(
            raw_encoder, robot_home, uncalibrated_cfg.joint_signs
        )
        calibrated_cfg = franka7_gello_config("left", joint_offsets_rad=offsets)
        current_raw = list(raw_encoder)
        calibrated_input = GelloArmInput(
            [calibrated_cfg],
            reader_factory=lambda _c: lambda: tuple(current_raw),
        )
        calibrated_input.start()

        cal_sample = calibrated_input.poll(2.0)["left"]
        engaged_q = mapper.step(cal_sample, robot_home, now_s=2.0)
        assert engaged_q is not None
        assert mapper.state == "engaged"
        assert mapper.last_align_error_rad == pytest.approx(0.0, abs=1e-12)
        assert engaged_q == pytest.approx(robot_home, abs=1e-12)

        # Subsequent motion tracks smoothly after engagement.
        current_raw[0] += 0.05
        next_sample = calibrated_input.poll(2.02)["left"]
        tracked_q = mapper.step(next_sample, robot_home, now_s=2.02)
        assert tracked_q is not None
        assert tracked_q[0] > robot_home[0]
        calibrated_input.close()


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
