"""Argument parser construction for stator-teleop CLI subcommands."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from stator_teleop.cli.cmd_inspect import add_tls_arguments
from stator_teleop.cli.cmd_run import parse_octal_mode
from stator_teleop.core import DEFAULT_CONTROL_SOCKET_MODE
from stator_teleop.inputs import (
    list_arm_inputs,
    list_hand_inputs,
    list_trigger_sources,
)
from stator_teleop.inputs.gello import DEFAULT_BAUDRATE
from stator_teleop.mapping import list_hand_retargeters
from stator_teleop.session import (
    SHARPA_V4_RETARGETER_NAME,
    WUJI_SDK_RETARGETER_NAME,
)

CommandHandler = Callable[[argparse.Namespace], int]


class _AppendTriggerAction(argparse.Action):
    """Accept repeatable and/or comma-separated --trigger values with choice validation."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str,
        *,
        valid_choices: tuple[str, ...],
        **kwargs: Any,
    ) -> None:
        self._valid_choices = valid_choices
        super().__init__(option_strings, dest, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del parser, option_string
        raw_text = str(values)
        tokens = [part.strip() for part in raw_text.split(",")]
        if not tokens or any(not tok for tok in tokens):
            choices_str = ", ".join(repr(c) for c in self._valid_choices)
            raise argparse.ArgumentError(
                self,
                f"invalid trigger value {raw_text!r} (choose from {choices_str})",
            )
        for tok in tokens:
            if tok not in self._valid_choices:
                choices_str = ", ".join(repr(c) for c in self._valid_choices)
                raise argparse.ArgumentError(
                    self,
                    f"invalid choice: {tok!r} (choose from {choices_str})",
                )
        current = getattr(namespace, self.dest, None)
        merged = list(current) if current is not None else []
        merged.extend(tokens)
        setattr(namespace, self.dest, merged)


def build_parser(*, handlers: Mapping[str, CommandHandler]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stator-teleop",
        description="Zero-ROS human teleoperation CLI over stator.api.v1.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    console = subparsers.add_parser(
        "console", help="Franka-Wuji joint + RGB browser console (offline by default)"
    )
    console.add_argument("--port", type=int, default=8787)
    console.add_argument(
        "--calibration",
        type=Path,
        help="Head camera calibration YAML (car/offline bundled)",
    )
    console.add_argument(
        "--hand-presets",
        type=Path,
        help="Persistent Wuji hand presets JSON path (default: ~/.config/stator-teleop/hand_presets.json)",
    )
    console.add_argument("--no-webrtc", action="store_true", help="Use HTTP JPEG only")
    source = console.add_mutually_exclusive_group()
    source.add_argument(
        "--image-target",
        help="Standalone Stator ImageService (RGB only, no robot connection)",
    )
    source.add_argument(
        "--target", help="Stator gRPC endpoint (monitor only by default)"
    )
    console.add_argument(
        "--control-config",
        type=Path,
        help="Explicit per-station PTP policy JSON to enable control",
    )
    console.add_argument(
        "--observation-socket",
        type=Path,
        help="Private Pi05 measured joint input, preview only",
    )
    console.add_argument(
        "--observation-max-age-s",
        type=float,
        help="Station freshness bound for measured preview records",
    )
    add_tls_arguments(console)
    console.set_defaults(handler=handlers["console"])

    list_parser = subparsers.add_parser(
        "list-profiles",
        help="List available embodiment profiles and their groups/frames.",
    )
    list_parser.set_defaults(handler=handlers["list-profiles"])

    devices_parser = subparsers.add_parser(
        "list-devices",
        help="List registered arm inputs, hand inputs, trigger sources, and hand retargeters.",
    )
    devices_parser.set_defaults(handler=handlers["list-devices"])

    check_parser = subparsers.add_parser(
        "check-station",
        help="Verify workcell capabilities against an embodiment profile.",
    )
    check_parser.add_argument(
        "--target",
        default="localhost:50051",
        help="Workcell gRPC target HOST:PORT (default: localhost:50051).",
    )
    check_parser.add_argument(
        "--profile",
        default="tianji-sharpa",
        help="Embodiment profile name or 'auto' to derive dynamically from workcell Describe() (default: tianji-sharpa).",
    )
    check_parser.add_argument(
        "--client-id",
        default="stator_teleop_check",
        help="Client identifier reported to stator_control_server.",
    )
    check_parser.add_argument(
        "--rpc-timeout-s",
        type=float,
        default=10.0,
        help="RPC timeout in seconds (default: 10.0).",
    )
    check_parser.add_argument(
        "--sidecar-dir",
        type=Path,
        default=None,
        help="Optional directory for raw operator input JSONL sidecars.",
    )
    check_parser.add_argument(
        "--sidecar-in-run-dir",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether co-located run_dir sidecar recording is enabled (default: enabled).",
    )
    add_tls_arguments(check_parser)
    check_parser.set_defaults(handler=handlers["check-station"])

    run_parser = subparsers.add_parser(
        "run",
        help="Run a live teleoperation session against a workcell.",
    )
    run_parser.add_argument(
        "--target",
        default="localhost:50051",
        help="Workcell gRPC target HOST:PORT (default: localhost:50051).",
    )
    run_parser.add_argument(
        "--profile",
        default="tianji-sharpa",
        help="Embodiment profile name or 'auto' to derive dynamically from workcell Describe() (default: tianji-sharpa).",
    )
    run_parser.add_argument(
        "--client-id",
        default="stator_teleop",
        help="Client identifier for lease ownership (default: stator_teleop).",
    )
    run_parser.add_argument(
        "--arm-input",
        choices=("none", *list_arm_inputs()),
        default="synthetic",
        help="Arm input adapter (default: synthetic).",
    )
    run_parser.add_argument(
        "--gello-config",
        type=Path,
        default=None,
        help="Path to calibrated GELLO YAML config (for --arm-input gello/gello-franka/gello-ur).",
    )
    run_parser.add_argument(
        "--pico-calibrate-heading",
        action="store_true",
        help=(
            "Require PICO headset yaw heading calibration (right A to calibrate, "
            "right B to recalibrate) when --arm-input pico."
        ),
    )
    run_parser.add_argument(
        "--pico-ignore-grip",
        action="store_true",
        help=(
            "Ignore PICO controller grip values (report 0.0 / ungripped) when "
            "--arm-input pico so wrist-strapped controllers work with heading "
            "calibration and pedal clutches."
        ),
    )
    run_parser.add_argument(
        "--arm-input-timeout-s",
        type=float,
        default=None,
        help=(
            "Arm input stale timeout in seconds before pausing arms "
            "(default: 0.35 for pico, 0.2 otherwise)."
        ),
    )
    run_parser.add_argument(
        "--arm-filter-cutoff",
        type=float,
        default=None,
        help=(
            "Cartesian SE(3) One-Euro min_cutoff in Hz (0.0 disables filtering; "
            "default: 2.5 for pico, 1.0 otherwise)."
        ),
    )
    run_parser.add_argument(
        "--arm-filter-beta",
        type=float,
        default=None,
        help=(
            "Cartesian SE(3) One-Euro speed slope beta "
            "(default: 0.7 for pico, 0.5 otherwise)."
        ),
    )
    run_parser.add_argument(
        "--hand-input",
        choices=("none", *list_hand_inputs()),
        default="none",
        help="Hand input adapter (default: none).",
    )
    run_parser.add_argument(
        "--manus-transport",
        choices=("zmq", "native"),
        default="zmq",
        help="Manus MetaGlove transport backend when --hand-input manus (default: zmq).",
    )
    run_parser.add_argument(
        "--manus-calibration-dir",
        type=Path,
        default=None,
        help="Optional Manus glove calibration directory when --hand-input manus.",
    )
    run_parser.add_argument(
        "--manus-zmq-endpoint",
        default=None,
        help="Optional Manus ZMQ endpoint URL when --hand-input manus.",
    )
    hand_retargeter_choices = (
        "auto",
        *sorted(
            {
                *list_hand_retargeters(),
                SHARPA_V4_RETARGETER_NAME,
                WUJI_SDK_RETARGETER_NAME,
            }
        ),
    )
    run_parser.add_argument(
        "--retargeter",
        "--hand-retargeter",
        dest="retargeter",
        choices=hand_retargeter_choices,
        default="auto",
        help="Default hand retargeter for both hands (default: auto).",
    )
    run_parser.add_argument(
        "--left-retargeter",
        choices=hand_retargeter_choices,
        default=None,
        help="Optional per-side hand retargeter override for the left hand.",
    )
    run_parser.add_argument(
        "--right-retargeter",
        choices=hand_retargeter_choices,
        default=None,
        help="Optional per-side hand retargeter override for the right hand.",
    )
    run_parser.add_argument(
        "--retargeter-config",
        type=Path,
        default=None,
        help="Optional YAML mapping of kwargs passed to hand retargeter factories (supports top-level default/left/right blocks).",
    )
    run_parser.add_argument(
        "--hand-lp-alpha",
        type=float,
        default=None,
        help=(
            "Optional first-order low-pass filter alpha in (0.0, 1.0] for hand "
            "retargeting outputs (1.0 disables filtering; lower values smooth more)."
        ),
    )
    run_parser.add_argument(
        "--sharpa-v4-assets-dir",
        default=None,
        help=(
            "Optional root directory containing Sharpa V4 optimizer extensions and "
            "Sharpa Wave URDFs (overrides LITCHI_RETARGET_V4_ASSETS_DIR)."
        ),
    )
    run_parser.add_argument(
        "--sharpa-v4-python",
        default=None,
        help=(
            "Optional CPython 3.10 interpreter path for the isolated Sharpa V4 "
            "retargeting worker (overrides LITCHI_RETARGET_V4_PYTHON)."
        ),
    )
    run_parser.add_argument(
        "--sharpa-v4-filter-alpha",
        type=float,
        default=1.0,
        help=(
            "Exponential filter alpha in (0.0, 1.0] for the Sharpa V4 retargeting "
            "worker (default: 1.0)."
        ),
    )
    trigger_choices = ("none", *list_trigger_sources())
    run_parser.add_argument(
        "--trigger",
        action=_AppendTriggerAction,
        valid_choices=trigger_choices,
        metavar="{" + ",".join(trigger_choices) + "}",
        default=None,
        help=(
            "Operator discrete trigger source; repeatable or comma-separated "
            "(e.g. --trigger pedal,pico or --trigger pedal --trigger keyboard; "
            "default: none)."
        ),
    )
    run_parser.add_argument(
        "--pedal-device",
        action="append",
        default=None,
        help="Linux evdev device path for --trigger pedal; repeatable for multi-pedal setups.",
    )
    run_parser.add_argument(
        "--pedal-keymap",
        choices=("default", "colleague"),
        default="default",
        help="Keycode mapping preset for --trigger pedal (default: default).",
    )
    run_parser.add_argument(
        "--rate-hz",
        type=float,
        default=60.0,
        help="Teleop control loop frequency in Hz (default: 60.0).",
    )
    run_parser.add_argument(
        "--servo-ttl-s",
        type=float,
        default=0.15,
        help="Servo setpoint TTL in seconds (default: 0.15).",
    )
    run_parser.add_argument(
        "--lease-s",
        type=float,
        default=15.0,
        help="Control lease duration in seconds (default: 15.0).",
    )
    run_parser.add_argument(
        "--reconnect-interval-s",
        type=float,
        default=2.0,
        help="Seconds between workcell connect/reconnect retries (default: 2.0).",
    )
    run_parser.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help="Optional session duration limit in seconds.",
    )
    run_parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional maximum number of control loop ticks.",
    )
    run_parser.add_argument(
        "--record",
        action="store_true",
        help="Start Bronze episode recording automatically on session start.",
    )
    run_parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit Bronze recording run ID.",
    )
    run_parser.add_argument(
        "--collection-mode",
        default="teleop",
        help="Bronze recording collection mode (default: teleop).",
    )
    run_parser.add_argument(
        "--task",
        default=None,
        help="Optional human-readable task name or instruction forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--task-description",
        default=None,
        help="Optional human-readable task prompt / SOP description forwarded as StartAcquisitionRequest.task_description.",
    )
    run_parser.add_argument(
        "--task-id",
        default=None,
        help="Optional stable task identifier forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--supervisor-url",
        default=None,
        help="Optional litchi-supervisor HTTP(S) base URL to fetch GET /v1/tasks/active before StartAcquisition.",
    )
    run_parser.add_argument(
        "--supervisor-socket",
        type=Path,
        default=None,
        help="Optional litchi-supervisor Unix Domain Socket path to fetch GET /v1/tasks/active before StartAcquisition.",
    )
    run_parser.add_argument(
        "--operator-id",
        default=None,
        help="Optional operator identifier forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--sidecar-dir",
        type=Path,
        default=None,
        help="Optional directory for raw operator input JSONL sidecars (or 'run_dir' for co-located placement).",
    )
    run_parser.add_argument(
        "--sidecar-in-run-dir",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write teleop_input.jsonl inside workcell run_dir when locally writable and --sidecar-dir is unset (default: enabled).",
    )
    run_parser.add_argument(
        "--stream-sidecar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream teleop_input.jsonl to the workcell via DataAcquisitionService.StreamSidecar (default: enabled).",
    )
    run_parser.add_argument(
        "--attach-run-id",
        default=None,
        help="Optional supervisor-owned run_id to attach teleop_input.jsonl and push via StreamSidecar without acquiring 'recording' lease.",
    )
    run_parser.add_argument(
        "--episode-kind",
        choices=("nominal", "recovery", "intervention", "calibration"),
        default=None,
        help="Optional episode kind classification forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--contains-recovery",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional flag marking whether the episode contains failure-recovery behavior.",
    )
    run_parser.add_argument(
        "--failure-mode",
        default=None,
        help="Optional failure mode tag forwarded to DataAcquisitionService.",
    )
    run_parser.add_argument(
        "--retention-policy",
        choices=("standard", "retain_recovery", "quarantine"),
        default=None,
        help="Optional retention policy forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--assignment-id",
        default=None,
        help="Optional fleet assignment identifier forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--scene-id",
        default=None,
        help="Optional environment/scene identifier forwarded to DataAcquisitionService.StartAcquisition.",
    )
    run_parser.add_argument(
        "--traceparent",
        default=None,
        help=(
            "Optional W3C traceparent ('00-<32hex>-<16hex>-01') to propagate in "
            "StartAcquisition and teleop_input.jsonl sidecar metadata (auto-generated per episode when unset)."
        ),
    )
    run_parser.add_argument(
        "--acquire-mode",
        choices=("exclusive", "handoff", "takeover"),
        default="exclusive",
        help="Lease acquisition mode (default: exclusive).",
    )
    run_parser.add_argument(
        "--no-require-grip",
        dest="require_grip",
        action="store_false",
        default=True,
        help="Engage arms without requiring arm input grip state.",
    )
    run_parser.add_argument(
        "--position-scale",
        type=float,
        default=1.0,
        help="Operator-to-robot linear displacement scale (default: 1.0).",
    )
    run_parser.add_argument(
        "--align-tol-rad",
        type=float,
        default=0.25,
        help="Max joint-space leader/follower alignment error on engage in rad (default: 0.25).",
    )
    run_parser.add_argument(
        "--slew-rate-rad-s",
        type=float,
        default=0.0,
        help="Optional joint-space slew rate in rad/s when leader exceeds align tolerance (default: 0.0 = strict gate).",
    )
    run_parser.add_argument(
        "--joint-mode",
        choices=("absolute", "relative"),
        default=None,
        help=(
            "Joint-space leader mapping mode: absolute or relative incremental "
            "(default: GELLO YAML mapping_mode if configured, else absolute)."
        ),
    )
    run_parser.add_argument(
        "--joint-filter-cutoff",
        type=float,
        default=None,
        help=(
            "Joint-space One-Euro min_cutoff in Hz (0.0 disables filtering for 0 ms lag; "
            "default: 0.0/disabled for GELLO inputs, 2.0 for other inputs)."
        ),
    )
    run_parser.add_argument(
        "--max-target-velocity",
        default=None,
        help=(
            "Optional target velocity slew clamp in rad/s when engaged: either a scalar "
            "float (e.g. '0.7') or a comma-separated per-joint vector "
            "(e.g. '0.8,0.8,1.0,1.0,2.0,2.0,3.0'). Overrides GELLO YAML "
            "max_target_velocity when specified (default: YAML value or 0.0/disabled)."
        ),
    )
    run_parser.add_argument(
        "--start-clutched",
        action="store_true",
        help="Start arms and hands in safe clutched/held state until explicitly engaged by trigger.",
    )
    run_parser.add_argument(
        "--hands-follow-arms",
        action="store_true",
        help=(
            "Couple each hand to its same-side arm clutch (A/C toggles arm + hand "
            "together) even when --start-clutched is set."
        ),
    )
    run_parser.add_argument(
        "--home-config",
        type=Path,
        default=None,
        help=(
            "Optional YAML file mapping motion group names (e.g. left_arm, right_arm) "
            "to target home joint angles (rad) for dead-man Hold-to-Home."
        ),
    )
    run_parser.add_argument(
        "--home-hold-s",
        type=float,
        default=0.8,
        help="Continuous trigger hold duration in seconds before Hold-to-Home starts (default: 0.8).",
    )
    run_parser.add_argument(
        "--home-max-speed-rad-s",
        type=float,
        default=0.35,
        help="Maximum joint interpolation speed in rad/s during Hold-to-Home (default: 0.35).",
    )
    run_parser.add_argument(
        "--control-socket",
        type=Path,
        default=None,
        help="Optional local Unix Domain Socket path for litchi-supervisor PackML hold/resume bridge (disabled when unset).",
    )
    run_parser.add_argument(
        "--control-socket-mode",
        type=parse_octal_mode,
        default=DEFAULT_CONTROL_SOCKET_MODE,
        help="Octal file permissions for --control-socket UDS (default: 0660).",
    )
    run_parser.add_argument(
        "--tui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable live Rich TUI dashboard (default: auto when stderr is a TTY).",
    )
    add_tls_arguments(run_parser)
    run_parser.set_defaults(handler=handlers["run"])

    cal_parser = subparsers.add_parser(
        "calibrate-gello",
        help="Calibrate GELLO pi/2 joint offsets (and optional gripper) to YAML.",
    )
    cal_parser.add_argument(
        "--preset",
        choices=("franka7", "ur6"),
        default="franka7",
        help="GELLO kinematic preset (default: franka7).",
    )
    cal_parser.add_argument(
        "--side",
        choices=("left", "right"),
        default="left",
        help="Leader arm side to calibrate (default: left).",
    )
    cal_parser.add_argument(
        "--port",
        default=None,
        help="Serial port path (e.g. /dev/serial/by-id/...); required unless --raw-rad is given.",
    )
    cal_parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help=f"Dynamixel baudrate (default: {DEFAULT_BAUDRATE}).",
    )
    cal_parser.add_argument(
        "--start-joints",
        default=None,
        help="Comma-separated target start pose in radians (defaults to preset's official start pose).",
    )
    cal_parser.add_argument(
        "--raw-rad",
        default=None,
        help="Optional comma-separated raw encoder radians for dry calibration without hardware.",
    )
    cal_parser.add_argument(
        "--gripper-id",
        type=int,
        default=None,
        help="Optional Dynamixel servo ID for GELLO trigger gripper (e.g. 7 for UR6, 8 for FR3).",
    )
    cal_parser.add_argument(
        "--gripper-span-deg",
        type=float,
        default=42.0,
        help="Default open-to-close gripper span in degrees if closed angle is not sampled (default: 42.0).",
    )
    cal_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output YAML file path (merges with existing other side if file exists).",
    )
    cal_parser.add_argument(
        "--no-disable-torque",
        dest="disable_torque",
        action="store_false",
        default=True,
        help="Skip writing TORQUE_ENABLE=0 before interactive calibration.",
    )
    cal_parser.set_defaults(handler=handlers["calibrate-gello"])

    return parser
