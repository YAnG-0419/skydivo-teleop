"""GELLO leader arm calibration CLI command and helpers."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
from typing import Any, Literal

from stator_teleop.core import ArmSide
from stator_teleop.inputs import (
    DynamixelBus,
    DynamixelSdkBus,
    GelloArmConfig,
    GelloGripperConfig,
    calibrate_gello_gripper,
    calibrate_gello_offsets_pi2,
    franka7_gello_config,
    load_gello_yaml,
    save_gello_yaml,
    ur6_gello_config,
)
from stator_teleop.inputs.gello import (
    DEFAULT_BAUDRATE,
    FRANKA7_START_JOINTS_SINGLE,
    UR6_START_JOINTS_DEFAULT,
)

GelloPreset = Literal["franka7", "ur6"]


def _parse_float_csv(text: str, label: str) -> tuple[float, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{label} must contain at least one float")
    values: list[float] = []
    for idx, token in enumerate(parts):
        try:
            val = float(token)
        except ValueError as exc:
            raise ValueError(f"{label}[{idx}] must be a float, got {token!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite, got {token!r}")
        values.append(val)
    return tuple(values)


def _preset_gello_config(
    preset: GelloPreset,
    side: ArmSide,
    *,
    port: str,
    baudrate: int,
    joint_offsets_rad: Sequence[float] | None = None,
    start_joints: Sequence[float] | None = None,
    gripper: GelloGripperConfig | None = None,
    disable_torque_on_start: bool = True,
) -> tuple[GelloArmConfig, tuple[float, ...]]:
    if preset == "franka7":
        default_start = FRANKA7_START_JOINTS_SINGLE
        cfg = franka7_gello_config(
            side,
            port=port,
            baudrate=baudrate,
            joint_offsets_rad=joint_offsets_rad,
            start_joints=start_joints,
            gripper=gripper,
            disable_torque_on_start=disable_torque_on_start,
        )
        return cfg, default_start
    if preset == "ur6":
        default_start = UR6_START_JOINTS_DEFAULT
        cfg = ur6_gello_config(
            side,
            port=port,
            baudrate=baudrate,
            joint_offsets_rad=joint_offsets_rad,
            start_joints=start_joints,
            gripper=gripper,
            disable_torque_on_start=disable_torque_on_start,
        )
        return cfg, default_start
    raise ValueError(f"Unsupported GELLO preset {preset!r}")


def _merge_gello_arm_configs(
    existing: Sequence[GelloArmConfig], updated: GelloArmConfig
) -> tuple[GelloArmConfig, ...]:
    by_side: dict[ArmSide, GelloArmConfig] = {cfg.side: cfg for cfg in existing}
    by_side[updated.side] = updated
    ordered: list[GelloArmConfig] = []
    for side in ("left", "right"):
        if side in by_side:
            ordered.append(by_side[side])
    return tuple(ordered)


def run_calibrate_gello(
    *,
    preset: GelloPreset = "franka7",
    side: ArmSide = "left",
    port: str | None = None,
    baudrate: int = DEFAULT_BAUDRATE,
    start_joints: Sequence[float] | None = None,
    raw_rad: Sequence[float] | None = None,
    gripper_id: int | None = None,
    gripper_span_deg: float = 42.0,
    output: Path | str,
    disable_torque: bool = True,
    input_fn: Callable[[str], str] = input,
    bus_factory: Callable[[GelloArmConfig], DynamixelBus] | None = None,
) -> dict[str, Any]:
    """Calibrate GELLO pi/2 joint offsets (+ optional gripper) and persist YAML."""
    effective_port = port if port else "/dev/ttyUSB0"
    if raw_rad is None and port is None and bus_factory is None:
        raise ValueError("--port is required unless --raw-rad is provided")

    base_cfg, default_start = _preset_gello_config(
        preset,
        side,
        port=effective_port,
        baudrate=baudrate,
        disable_torque_on_start=disable_torque,
    )
    dof = len(base_cfg.joint_ids)
    target_start = (
        default_start if start_joints is None else tuple(float(v) for v in start_joints)
    )
    if len(target_start) != dof:
        raise ValueError(
            f"--start-joints length {len(target_start)} must match preset {preset!r} DOF {dof}"
        )

    probe_gripper: GelloGripperConfig | None = None
    if gripper_id is not None:
        probe_gripper = GelloGripperConfig(
            motor_id=gripper_id,
            open_deg=0.0,
            close_deg=-abs(float(gripper_span_deg)),
        )

    raw_joints: tuple[float, ...]
    raw_gripper_open: float | None = None
    raw_gripper_close: float | None = None

    if raw_rad is not None:
        expected_raw_len = dof + (1 if gripper_id is not None else 0)
        if len(raw_rad) != expected_raw_len:
            raise ValueError(
                f"--raw-rad length {len(raw_rad)} must equal {expected_raw_len} "
                f"for preset {preset!r}"
                + (" with --gripper-id" if gripper_id is not None else "")
            )
        raw_joints = tuple(float(v) for v in raw_rad[:dof])
        if gripper_id is not None:
            raw_gripper_open = float(raw_rad[dof])
    else:
        probe_cfg, _ = _preset_gello_config(
            preset,
            side,
            port=effective_port,
            baudrate=baudrate,
            gripper=probe_gripper,
            disable_torque_on_start=disable_torque,
        )
        bus = (
            bus_factory(probe_cfg)
            if bus_factory is not None
            else DynamixelSdkBus.open(probe_cfg)
        )
        try:
            if disable_torque:
                bus.disable_torque(probe_cfg.all_motor_ids)
            input_fn(
                f"Move {side} GELLO ({preset}) to start pose {list(target_start)} "
                "and press Enter to sample: "
            )
            sample_raw = bus.read_raw_radians()
            expected_len = len(probe_cfg.all_motor_ids)
            if sample_raw is None or len(sample_raw) != expected_len:
                raise RuntimeError(
                    f"Failed to read {expected_len} Dynamixel angles from {effective_port!r}"
                )
            raw_joints = tuple(float(v) for v in sample_raw[:dof])
            if gripper_id is not None:
                raw_gripper_open = float(sample_raw[dof])
                reply = input_fn(
                    "Close GELLO gripper and type 'c' + Enter (or press Enter for "
                    f"default {gripper_span_deg:g} deg span): "
                )
                if reply.strip().lower() in ("c", "close", "y", "yes"):
                    closed_raw = bus.read_raw_radians()
                    if closed_raw is None or len(closed_raw) != expected_len:
                        raise RuntimeError(
                            f"Failed to read closed gripper angle from {effective_port!r}"
                        )
                    raw_gripper_close = float(closed_raw[dof])
        finally:
            bus.close()

    offsets = calibrate_gello_offsets_pi2(
        raw_joints, target_start, base_cfg.joint_signs
    )
    mapped = tuple(
        sign * (raw - offset)
        for sign, raw, offset in zip(
            base_cfg.joint_signs, raw_joints, offsets, strict=True
        )
    )
    residual_rad = tuple(
        m - target for m, target in zip(mapped, target_start, strict=True)
    )
    residual_deg = tuple(math.degrees(err) for err in residual_rad)
    max_residual_rad = max(abs(err) for err in residual_rad)
    max_residual_deg = math.degrees(max_residual_rad)

    calibrated_gripper: GelloGripperConfig | None = None
    if gripper_id is not None:
        assert raw_gripper_open is not None
        open_deg, close_deg = calibrate_gello_gripper(
            raw_gripper_open,
            raw_gripper_close,
            default_span_deg=gripper_span_deg,
        )
        calibrated_gripper = GelloGripperConfig(
            motor_id=gripper_id,
            open_deg=open_deg,
            close_deg=close_deg,
        )

    calibrated_cfg, _ = _preset_gello_config(
        preset,
        side,
        port=effective_port,
        baudrate=baudrate,
        joint_offsets_rad=offsets,
        start_joints=target_start,
        gripper=calibrated_gripper,
        disable_torque_on_start=disable_torque,
    )

    out_path = Path(output)
    existing_arms: tuple[GelloArmConfig, ...] = (
        load_gello_yaml(out_path) if out_path.exists() else ()
    )
    merged_arms = _merge_gello_arm_configs(existing_arms, calibrated_cfg)
    save_gello_yaml(out_path, merged_arms)

    return {
        "output": str(out_path),
        "preset": preset,
        "side": side,
        "port": effective_port,
        "joint_offsets": list(offsets),
        "start_joints": list(target_start),
        "residual_rad": list(residual_rad),
        "residual_deg": list(residual_deg),
        "max_residual_rad": max_residual_rad,
        "max_residual_deg": max_residual_deg,
        "gripper": (
            None
            if calibrated_gripper is None
            else {
                "motor_id": calibrated_gripper.motor_id,
                "open_deg": calibrated_gripper.open_deg,
                "close_deg": calibrated_gripper.close_deg,
            }
        ),
        "arms_in_file": [cfg.side for cfg in merged_arms],
    }


def cmd_calibrate_gello(args: argparse.Namespace) -> int:
    start_joints = (
        None
        if args.start_joints is None
        else _parse_float_csv(args.start_joints, "--start-joints")
    )
    raw_rad = (
        None if args.raw_rad is None else _parse_float_csv(args.raw_rad, "--raw-rad")
    )
    report = run_calibrate_gello(
        preset=args.preset,
        side=args.side,
        port=args.port,
        baudrate=args.baudrate,
        start_joints=start_joints,
        raw_rad=raw_rad,
        gripper_id=args.gripper_id,
        gripper_span_deg=args.gripper_span_deg,
        output=args.output,
        disable_torque=args.disable_torque,
    )
    print(json.dumps(report, indent=2))
    return 0
