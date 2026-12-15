"""Station inspection and device/profile listing CLI subcommands."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import json
from pathlib import Path
from typing import Any

from stator_teleop.core import (
    PROFILES,
    EmbodimentProfile,
    TlsSettings,
    get_profile,
)
from stator_teleop.inputs import (
    list_arm_inputs,
    list_hand_inputs,
    list_trigger_sources,
)
from stator_teleop.mapping import list_hand_retargeters
from stator_teleop.session import (
    SHARPA_V4_RETARGETER_NAME,
    WUJI_SDK_RETARGETER_NAME,
)
from stator_teleop.sink import StatorControlSink


def build_tls_settings(args: argparse.Namespace) -> TlsSettings | None:
    ca_cert = getattr(args, "tls_ca_cert", None)
    cert = getattr(args, "tls_cert", None)
    key = getattr(args, "tls_key", None)
    server_name = getattr(args, "tls_server_name", None)
    if ca_cert is None and cert is None and key is None and server_name is None:
        return None
    return TlsSettings(
        ca_cert_path=ca_cert,
        cert_path=cert,
        key_path=key,
        server_name_override=server_name,
    )


def add_tls_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tls-ca-cert",
        type=Path,
        default=None,
        help="Path to CA certificate PEM (e.g. step-ca root CA) to enable TLS.",
    )
    parser.add_argument(
        "--tls-cert",
        type=Path,
        default=None,
        help="Path to client certificate PEM for mTLS (requires --tls-key).",
    )
    parser.add_argument(
        "--tls-key",
        type=Path,
        default=None,
        help="Path to client private key PEM for mTLS (requires --tls-cert).",
    )
    parser.add_argument(
        "--tls-server-name",
        default=None,
        help="Optional TLS server name (SNI / authority) override.",
    )


def try_get_preset_profile(name: str) -> EmbodimentProfile | None:
    if name.strip().lower() == "auto":
        return None
    try:
        return get_profile(name)
    except KeyError:
        return None


def cmd_list_devices(_args: argparse.Namespace) -> int:
    payload = {
        "arm_inputs": list(list_arm_inputs()),
        "hand_inputs": list(list_hand_inputs()),
        "trigger_sources": list(list_trigger_sources()),
        "hand_retargeters": [
            "auto",
            *sorted(
                {
                    *list_hand_retargeters(),
                    SHARPA_V4_RETARGETER_NAME,
                    WUJI_SDK_RETARGETER_NAME,
                }
            ),
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_list_profiles(_args: argparse.Namespace) -> int:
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


def cmd_check_station(
    args: argparse.Namespace,
    *,
    sink_cls: Callable[..., Any] = StatorControlSink,
) -> int:
    preset_profile = try_get_preset_profile(args.profile)
    inspect_report: dict[str, Any] | None = None
    tls = build_tls_settings(args)
    sink_kwargs: dict[str, Any] = {
        "target": args.target,
        "client_id": args.client_id,
        "rpc_timeout_s": args.rpc_timeout_s,
    }
    if tls is not None:
        sink_kwargs["tls"] = tls
    with sink_cls(**sink_kwargs) as sink:
        if preset_profile is None:
            describe_fn = getattr(sink, "describe_profile", None)
            if not callable(describe_fn):
                raise KeyError(
                    f"Unknown embodiment profile {args.profile!r} and sink does not support dynamic Describe()"
                )
            profile = describe_fn()
        else:
            profile = preset_profile
        arm_spaces = {arm.group: arm.control_space for arm in profile.arms.values()}
        report = dict(
            sink.check_capabilities(
                profile.arm_groups(),
                profile.hand_groups(),
                arm_spaces=arm_spaces,
            )
        )
        inspect_fn = getattr(sink, "inspect", None)
        if callable(inspect_fn):
            try:
                raw_inspect = inspect_fn()
            except Exception:
                raw_inspect = None
            if isinstance(raw_inspect, Mapping) and raw_inspect:
                inspect_report = dict(raw_inspect)

    sidecar_enabled = bool(
        getattr(args, "sidecar_in_run_dir", True)
        or getattr(args, "sidecar_dir", None) is not None
    )
    report.setdefault("profile", profile.name)
    report["sidecar_enabled"] = sidecar_enabled
    if inspect_report is not None:
        if "active_leases" in inspect_report:
            report["active_leases"] = inspect_report["active_leases"]
        if "phase" in inspect_report:
            report["session_phase"] = inspect_report["phase"]
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1
