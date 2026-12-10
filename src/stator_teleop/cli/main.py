from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from stator_teleop.core import (
    PROFILES,
    ArmMappingConfig,
    JointArmMappingConfig,
    RecordingConfig,
    SessionConfig,
    get_profile,
)
from stator_teleop.inputs import (
    create_arm_input,
    create_hand_input,
    create_trigger_source,
    list_arm_inputs,
    list_hand_inputs,
    list_trigger_sources,
)
from stator_teleop.inputs.base import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.mapping import list_hand_retargeters
from stator_teleop.session import TeleopSession
from stator_teleop.sink import StatorControlSink


def _build_arm_input(kind: str) -> ArmInputAdapter | None:
    try:
        return create_arm_input(kind)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _build_hand_input(kind: str) -> HandInputAdapter | None:
    try:
        return create_hand_input(kind)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _build_triggers(kind: str) -> tuple[TriggerSource, ...]:
    try:
        src = create_trigger_source(kind)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    return () if src is None else (src,)


def _cmd_list_devices(_args: argparse.Namespace) -> int:
    payload = {
        "arm_inputs": list(list_arm_inputs()),
        "hand_inputs": list(list_hand_inputs()),
        "trigger_sources": list(list_trigger_sources()),
        "hand_retargeters": ["auto", *list_hand_retargeters()],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_list_profiles(_args: argparse.Namespace) -> int:
    payload: list[dict[str, Any]] = []
    for name in sorted(PROFILES):
        profile = PROFILES[name]
        payload.append(
            {
                "name": profile.name,
                "operator_frame": profile.operator_frame,
                "arms": {
                    side: {
                        "group": arm.group,
                        "base_frame": arm.base_frame,
                        "tip_frame": arm.tip_frame,
                        "control_space": arm.control_space,
                    }
                    for side, arm in profile.arms.items()
                },
                "hands": {
                    side: {
                        "group": hand.group,
                        "hand_model": hand.hand_model,
                        "unit": hand.unit,
                        "dof": len(hand.canonical_joints),
                    }
                    for side, hand in profile.hands.items()
                },
            }
        )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_check_station(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    arm_spaces = {arm.group: arm.control_space for arm in profile.arms.values()}
    with StatorControlSink(
        target=args.target,
        client_id=args.client_id,
        rpc_timeout_s=args.rpc_timeout_s,
    ) as sink:
        report = sink.check_capabilities(
            profile.arm_groups(),
            profile.hand_groups(),
            arm_spaces=arm_spaces,
        )
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


def _cmd_run(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    config = SessionConfig(
        target=args.target,
        client_id=args.client_id,
        rate_hz=args.rate_hz,
        servo_ttl_s=args.servo_ttl_s,
        lease_s=args.lease_s,
        acquire_mode=args.acquire_mode,
        require_grip=args.require_grip,
        arm_mapping=ArmMappingConfig(
            operator_frame=profile.operator_frame,
            position_scale=args.position_scale,
        ),
        joint_arm_mapping=JointArmMappingConfig(
            start_align_tol_rad=args.align_tol_rad,
            slew_rate_rad_s=args.slew_rate_rad_s,
        ),
        hand_retargeter=args.retargeter,
        recording=RecordingConfig(
            enabled=args.record,
            run_id=args.run_id,
            collection_mode=args.collection_mode,
            sidecar_dir=args.sidecar_dir,
        ),
    )

    arm_input = _build_arm_input(args.arm_input)
    hand_input = _build_hand_input(args.hand_input)
    triggers = _build_triggers(args.trigger)
    sink = StatorControlSink(
        target=config.target,
        client_id=config.client_id,
        lease_s=config.lease_s,
    )
    session = TeleopSession(
        profile,
        config,
        sink,
        arm_input=arm_input,
        hand_input=hand_input,
        triggers=triggers,
    )
    stats = session.run(duration_s=args.duration_s, max_ticks=args.max_ticks)
    print(json.dumps(asdict(stats), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stator-teleop",
        description="Zero-ROS human teleoperation CLI over stator.api.v1.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list-profiles",
        help="List available embodiment profiles and their groups/frames.",
    )
    list_parser.set_defaults(handler=_cmd_list_profiles)

    devices_parser = subparsers.add_parser(
        "list-devices",
        help="List registered arm inputs, hand inputs, trigger sources, and hand retargeters.",
    )
    devices_parser.set_defaults(handler=_cmd_list_devices)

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
        help="Embodiment profile name (default: tianji-sharpa).",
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
    check_parser.set_defaults(handler=_cmd_check_station)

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
        help="Embodiment profile name (default: tianji-sharpa).",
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
        "--hand-input",
        choices=("none", *list_hand_inputs()),
        default="none",
        help="Hand input adapter (default: none).",
    )
    run_parser.add_argument(
        "--retargeter",
        choices=("auto", *list_hand_retargeters()),
        default="auto",
        help="Hand retargeter (default: auto).",
    )
    run_parser.add_argument(
        "--trigger",
        choices=("none", *list_trigger_sources()),
        default="none",
        help="Operator discrete trigger source (default: none).",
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
        "--sidecar-dir",
        type=Path,
        default=None,
        help="Optional directory for raw operator input JSONL sidecars.",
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
    run_parser.set_defaults(handler=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
