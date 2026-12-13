from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Literal

import yaml

from stator_teleop.cli.tui import TeleopTui, format_controls_legend
from stator_teleop.core import (
    DEFAULT_CONTROL_SOCKET_MODE,
    PROFILES,
    ArmMappingConfig,
    ArmSide,
    EmbodimentProfile,
    JointArmMappingConfig,
    OneEuroConfig,
    RecordingConfig,
    SessionConfig,
    TlsSettings,
    get_profile,
)
from stator_teleop.inputs import (
    COLLEAGUE_KEYBOARD_KEY_MAP,
    COLLEAGUE_PEDAL_KEYCODE_MAP,
    DEFAULT_PEDAL_KEYCODE_MAP,
    DynamixelBus,
    DynamixelSdkBus,
    GelloArmConfig,
    GelloArmInput,
    GelloGripperConfig,
    calibrate_gello_gripper,
    calibrate_gello_offsets_pi2,
    create_arm_input,
    create_hand_input,
    create_trigger_source,
    franka7_gello_config,
    list_arm_inputs,
    list_hand_inputs,
    list_trigger_sources,
    load_gello_yaml,
    save_gello_yaml,
    ur6_gello_config,
)
from stator_teleop.inputs.base import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.inputs.gello import (
    DEFAULT_BAUDRATE,
    FRANKA7_START_JOINTS_SINGLE,
    UR6_START_JOINTS_DEFAULT,
)
from stator_teleop.mapping import list_hand_retargeters, validate_lp_alpha
from stator_teleop.session import TeleopSession, check_cartesian_action_sources
from stator_teleop.sink import StatorControlSink

GelloPreset = Literal["franka7", "ur6"]


def _build_arm_input(
    kind: str,
    *,
    gello_config: Path | None = None,
    profile: EmbodimentProfile | None = None,
    start_clutched: bool = False,
    pico_calibrate_heading: bool = False,
    arm_input_timeout_s: float | None = None,
) -> ArmInputAdapter | None:
    is_gello = kind in ("gello", "gello-franka", "gello-ur")
    if gello_config is not None and not is_gello:
        raise ValueError(
            f"--gello-config requires a GELLO arm input, got --arm-input {kind!r}"
        )

    kwargs: dict[str, Any] = {}
    if is_gello:
        if gello_config is not None:
            kwargs["config_path"] = gello_config
        if kind in ("gello-franka", "gello-ur") and profile is not None:
            kwargs["profile"] = profile
        if start_clutched:
            kwargs["default_gripped"] = False
    elif kind == "pico":
        kwargs["calibrate_heading"] = pico_calibrate_heading
        if profile is not None:
            kwargs["operator_frame"] = profile.operator_frame
            if profile.arms:
                kwargs["sides"] = tuple(profile.arms.keys())
        if arm_input_timeout_s is not None:
            kwargs["stale_timeout_s"] = arm_input_timeout_s
    elif kind == "synthetic-joint":
        if profile is not None:
            kwargs["profile"] = profile
        if start_clutched:
            kwargs["gripped"] = False
    elif kind == "synthetic":
        if profile is not None:
            kwargs["frame_id"] = profile.operator_frame
            if profile.arms:
                kwargs["sides"] = tuple(profile.arms.keys())
        if start_clutched:
            kwargs["gripped"] = False

    try:
        return create_arm_input(kind, **kwargs)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _build_hand_input(
    kind: str,
    *,
    manus_transport: Literal["zmq", "native"] = "zmq",
    manus_calibration_dir: Path | None = None,
    manus_zmq_endpoint: str | None = None,
) -> HandInputAdapter | None:
    kwargs: dict[str, Any] = {}
    if kind == "manus":
        kwargs["transport"] = manus_transport
        if manus_calibration_dir is not None:
            kwargs["calibration_dir"] = manus_calibration_dir
        if manus_zmq_endpoint is not None:
            kwargs["zmq_endpoint"] = manus_zmq_endpoint
    try:
        return create_hand_input(kind, **kwargs)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def _build_triggers(
    kinds: str | Sequence[str] | None,
    *,
    pedal_devices: Sequence[str] | None = None,
    pedal_keymap: Literal["default", "colleague"] = "default",
    use_colleague_keyboard: bool = False,
    keyboard_echo: bool = True,
) -> tuple[TriggerSource, ...]:
    if kinds is None:
        return ()
    kind_list = (kinds,) if isinstance(kinds, str) else tuple(kinds)

    keymap = (
        COLLEAGUE_PEDAL_KEYCODE_MAP
        if pedal_keymap == "colleague"
        else DEFAULT_PEDAL_KEYCODE_MAP
    )
    sources: list[TriggerSource] = []
    for kind in kind_list:
        if kind == "none":
            continue
        kwargs: dict[str, Any] = {}
        if kind == "pedal":
            kwargs["keycode_map"] = keymap
            if pedal_devices:
                kwargs["device_paths"] = tuple(pedal_devices)
        elif kind == "keyboard":
            if pedal_keymap == "colleague" or use_colleague_keyboard:
                kwargs["key_map"] = COLLEAGUE_KEYBOARD_KEY_MAP
            kwargs["echo"] = keyboard_echo
        try:
            src = create_trigger_source(kind, **kwargs)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if src is not None:
            sources.append(src)
    return tuple(sources)


def _configure_run_logging() -> None:
    pkg_logger = logging.getLogger("stator_teleop")
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
        )
        pkg_logger.addHandler(handler)
        pkg_logger.propagate = False
    if pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.INFO)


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


def _build_tls_settings(args: argparse.Namespace) -> TlsSettings | None:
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


def _add_tls_arguments(parser: argparse.ArgumentParser) -> None:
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


def _try_get_preset_profile(name: str) -> EmbodimentProfile | None:
    if name.strip().lower() == "auto":
        return None
    try:
        return get_profile(name)
    except KeyError:
        return None


def _cmd_check_station(args: argparse.Namespace) -> int:
    preset_profile = _try_get_preset_profile(args.profile)
    action_sources: Any = None
    inspect_report: dict[str, Any] | None = None
    tls = _build_tls_settings(args)
    sink_kwargs: dict[str, Any] = {
        "target": args.target,
        "client_id": args.client_id,
        "rpc_timeout_s": args.rpc_timeout_s,
    }
    if tls is not None:
        sink_kwargs["tls"] = tls
    with StatorControlSink(**sink_kwargs) as sink:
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
        if report.get("recorder_available"):
            status_fn = getattr(sink, "status_recording", None)
            if callable(status_fn):
                try:
                    status = status_fn()
                except Exception:
                    status = None
                if isinstance(status, Mapping) and "action_sources" in status:
                    action_sources = status["action_sources"]

    sidecar_enabled = bool(
        getattr(args, "sidecar_in_run_dir", True)
        or getattr(args, "sidecar_dir", None) is not None
    )
    warnings = check_cartesian_action_sources(
        profile,
        sidecar_enabled=sidecar_enabled,
        action_sources=action_sources,
    )
    report.setdefault("profile", profile.name)
    report["warnings"] = warnings
    report["action_source_ok"] = not warnings
    if action_sources is not None:
        report["action_sources"] = action_sources
    if inspect_report is not None:
        if "active_leases" in inspect_report:
            report["active_leases"] = inspect_report["active_leases"]
        if "phase" in inspect_report:
            report["session_phase"] = inspect_report["phase"]
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


def _load_retargeter_config_yaml(
    path: Path | None,
) -> tuple[dict[str, Any], dict[ArmSide, dict[str, Any]]]:
    if path is None:
        return {}, {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}, {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Retargeter config {path} must contain a top-level YAML mapping"
        )
    if any(k in raw for k in ("default", "left", "right")) and set(raw).issubset(
        {"default", "left", "right"}
    ):
        global_cfg: dict[str, Any] = {}
        side_cfgs: dict[ArmSide, dict[str, Any]] = {}
        default_block = raw.get("default")
        if default_block is not None:
            if not isinstance(default_block, Mapping):
                raise ValueError(f"{path}: 'default' must be a mapping")
            global_cfg = dict(default_block)
        for side in ("left", "right"):
            side_block = raw.get(side)
            if side_block is not None:
                if not isinstance(side_block, Mapping):
                    raise ValueError(f"{path}: {side!r} must be a mapping")
                side_cfgs[side] = dict(side_block)
        return global_cfg, side_cfgs
    return dict(raw), {}


def _resolve_arm_one_euro(
    cutoff_hz: float | None,
    beta: float | None,
    *,
    arm_input_kind: str,
) -> OneEuroConfig:
    """Resolve Cartesian SE(3) One-Euro config (lower lag default for PICO VR)."""
    default_cutoff = 2.5 if arm_input_kind == "pico" else 1.0
    default_beta = 0.7 if arm_input_kind == "pico" else 0.5
    resolved_cutoff = default_cutoff if cutoff_hz is None else float(cutoff_hz)
    resolved_beta = default_beta if beta is None else float(beta)
    if not math.isfinite(resolved_cutoff) or resolved_cutoff < 0.0:
        raise ValueError("--arm-filter-cutoff must be finite and >= 0.0")
    if not math.isfinite(resolved_beta) or resolved_beta < 0.0:
        raise ValueError("--arm-filter-beta must be finite and >= 0.0")
    return OneEuroConfig(
        min_cutoff=resolved_cutoff,
        beta=resolved_beta,
        d_cutoff=1.0,
    )


def _resolve_joint_one_euro(
    cutoff_hz: float | None, *, arm_input_kind: str
) -> OneEuroConfig | None:
    """Resolve joint-space One-Euro config (defaults disabled for GELLO inputs)."""
    if cutoff_hz is None:
        if arm_input_kind.startswith("gello"):
            return None
        return OneEuroConfig(min_cutoff=2.0, beta=0.3, d_cutoff=1.0)
    val = float(cutoff_hz)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("--joint-filter-cutoff must be finite and >= 0.0")
    if val <= 0.0:
        return None
    return OneEuroConfig(min_cutoff=val, beta=0.3, d_cutoff=1.0)


def _parse_max_target_velocity(
    raw: str | float | int | None,
) -> tuple[float, tuple[float, ...] | None]:
    """Parse --max-target-velocity as scalar float or comma-separated per-joint vector."""
    if raw is None:
        return 0.0, None
    if isinstance(raw, bool):
        raise ValueError(f"--max-target-velocity must be a float or CSV, got {raw!r}")
    if isinstance(raw, int | float):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError("--max-target-velocity must be finite and >= 0.0")
        return val, None
    text = str(raw).strip()
    if not text:
        raise ValueError("--max-target-velocity must be non-empty")
    if "," in text:
        parts = [p.strip() for p in text.split(",")]
        values: list[float] = []
        for idx, token in enumerate(parts):
            if not token:
                raise ValueError(f"--max-target-velocity[{idx}] must be a float")
            try:
                val = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"--max-target-velocity[{idx}] must be a float, got {token!r}"
                ) from exc
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"--max-target-velocity[{idx}] must be finite and >= 0.0, got {token!r}"
                )
            values.append(val)
        return 0.0, tuple(values)
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(
            f"--max-target-velocity must be a float or comma-separated floats, got {raw!r}"
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("--max-target-velocity must be finite and >= 0.0")
    return val, None


def _parse_octal_mode(raw: str) -> int:
    text = str(raw).strip()
    if text.lower().startswith("0o"):
        text = text[2:]
    if not text or not all(ch in "01234567" for ch in text):
        raise argparse.ArgumentTypeError(
            f"invalid octal mode {raw!r}; expected e.g. 0660 or 0600"
        )
    value = int(text, 8)
    if not (0 <= value <= 0o777):
        raise argparse.ArgumentTypeError(f"octal mode {raw!r} out of range 0000..0777")
    return value


def _cmd_run(args: argparse.Namespace) -> int:
    tls = _build_tls_settings(args)
    preset_profile = _try_get_preset_profile(args.profile)
    retargeter_overrides: dict[ArmSide, str] = {}
    if getattr(args, "left_retargeter", None) is not None:
        retargeter_overrides["left"] = args.left_retargeter
    if getattr(args, "right_retargeter", None) is not None:
        retargeter_overrides["right"] = args.right_retargeter
    retargeter_config, retargeter_side_configs = _load_retargeter_config_yaml(
        getattr(args, "retargeter_config", None)
    )
    hand_lp_alpha = getattr(args, "hand_lp_alpha", None)
    if hand_lp_alpha is not None:
        retargeter_config["lp_alpha"] = validate_lp_alpha(
            hand_lp_alpha, label="--hand-lp-alpha"
        )

    start_clutched = bool(getattr(args, "start_clutched", False))
    pico_calibrate_heading = bool(getattr(args, "pico_calibrate_heading", False))
    raw_arm_timeout = getattr(args, "arm_input_timeout_s", None)
    arm_input_timeout_s = (
        float(raw_arm_timeout)
        if raw_arm_timeout is not None
        else (0.35 if args.arm_input == "pico" else 0.2)
    )
    gello_config = getattr(args, "gello_config", None)
    arm_input: ArmInputAdapter | None = None
    arm_input_factory: Callable[[EmbodimentProfile], ArmInputAdapter | None] | None = (
        None
    )
    if preset_profile is not None:
        arm_input = _build_arm_input(
            args.arm_input,
            gello_config=gello_config,
            profile=preset_profile,
            start_clutched=start_clutched,
            pico_calibrate_heading=pico_calibrate_heading,
            arm_input_timeout_s=arm_input_timeout_s,
        )
    else:
        if gello_config is not None and args.arm_input not in (
            "gello",
            "gello-franka",
            "gello-ur",
        ):
            raise ValueError(
                f"--gello-config requires a GELLO arm input, got --arm-input {args.arm_input!r}"
            )
        if args.arm_input != "none":
            arm_input_kind = args.arm_input

            def _make_deferred_arm_input(
                resolved_profile: EmbodimentProfile,
            ) -> ArmInputAdapter | None:
                return _build_arm_input(
                    arm_input_kind,
                    gello_config=gello_config,
                    profile=resolved_profile,
                    start_clutched=start_clutched,
                    pico_calibrate_heading=pico_calibrate_heading,
                    arm_input_timeout_s=arm_input_timeout_s,
                )

            arm_input_factory = _make_deferred_arm_input
    hand_input = _build_hand_input(
        args.hand_input,
        manus_transport=getattr(args, "manus_transport", "zmq"),
        manus_calibration_dir=getattr(args, "manus_calibration_dir", None),
        manus_zmq_endpoint=getattr(args, "manus_zmq_endpoint", None),
    )
    pedal_keymap: Literal["default", "colleague"] = getattr(
        args, "pedal_keymap", "default"
    )
    tui_flag = getattr(args, "tui", None)
    use_tui = bool(sys.stderr.isatty()) if tui_flag is None else bool(tui_flag)
    triggers = _build_triggers(
        args.trigger,
        pedal_devices=getattr(args, "pedal_device", None),
        pedal_keymap=pedal_keymap,
        use_colleague_keyboard=start_clutched,
        keyboard_echo=not use_tui,
    )

    cli_joint_cutoff = getattr(args, "joint_filter_cutoff", None)
    base_one_euro = _resolve_joint_one_euro(
        cli_joint_cutoff, arm_input_kind=args.arm_input
    )
    cli_max_vel_raw = getattr(args, "max_target_velocity", None)
    cli_max_vel_scalar, cli_max_vel_vec = _parse_max_target_velocity(cli_max_vel_raw)
    base_joint_cfg = JointArmMappingConfig(
        start_align_tol_rad=args.align_tol_rad,
        slew_rate_rad_s=args.slew_rate_rad_s,
        one_euro=base_one_euro,
        mode=getattr(args, "joint_mode", "absolute"),
        max_target_velocity_rad_s=cli_max_vel_scalar,
        max_target_velocities_rad_s=cli_max_vel_vec,
    )
    joint_overrides: dict[ArmSide, JointArmMappingConfig] = {}
    if isinstance(arm_input, GelloArmInput):
        for side, gello_cfg in arm_input.arm_configs.items():
            side_one_euro = base_joint_cfg.one_euro
            if cli_joint_cutoff is None and gello_cfg.filter_min_cutoff is not None:
                side_one_euro = (
                    None
                    if gello_cfg.filter_min_cutoff <= 0.0
                    else OneEuroConfig(
                        min_cutoff=gello_cfg.filter_min_cutoff,
                        beta=0.3,
                        d_cutoff=1.0,
                    )
                )
            side_max_vel_scalar = base_joint_cfg.max_target_velocity_rad_s
            side_max_vel_vec = base_joint_cfg.max_target_velocities_rad_s
            if cli_max_vel_raw is None and gello_cfg.max_target_velocity is not None:
                side_max_vel_scalar = 0.0
                side_max_vel_vec = gello_cfg.max_target_velocity
            if (
                gello_cfg.joint_sensitivity is not None
                or gello_cfg.max_relative_delta is not None
                or gello_cfg.filter_min_cutoff is not None
                or gello_cfg.max_target_velocity is not None
            ):
                joint_overrides[side] = JointArmMappingConfig(
                    start_align_tol_rad=base_joint_cfg.start_align_tol_rad,
                    slew_rate_rad_s=base_joint_cfg.slew_rate_rad_s,
                    input_timeout_s=base_joint_cfg.input_timeout_s,
                    one_euro=side_one_euro,
                    mode=base_joint_cfg.mode,
                    joint_sensitivity=gello_cfg.joint_sensitivity,
                    max_relative_delta_rad=gello_cfg.max_relative_delta,
                    max_target_velocity_rad_s=side_max_vel_scalar,
                    max_target_velocities_rad_s=side_max_vel_vec,
                )

    arm_one_euro = _resolve_arm_one_euro(
        getattr(args, "arm_filter_cutoff", None),
        getattr(args, "arm_filter_beta", None),
        arm_input_kind=args.arm_input,
    )
    operator_frame = (
        preset_profile.operator_frame if preset_profile is not None else "torso"
    )
    profile_label = preset_profile.name if preset_profile is not None else args.profile
    config = SessionConfig(
        target=args.target,
        client_id=args.client_id,
        rate_hz=args.rate_hz,
        servo_ttl_s=args.servo_ttl_s,
        lease_s=args.lease_s,
        acquire_mode=args.acquire_mode,
        require_grip=args.require_grip,
        start_clutched=start_clutched,
        wait_for_server=True,
        reconnect_interval_s=float(getattr(args, "reconnect_interval_s", 2.0)),
        arm_mapping=ArmMappingConfig(
            operator_frame=operator_frame,
            position_scale=args.position_scale,
            input_timeout_s=arm_input_timeout_s,
            one_euro=arm_one_euro,
        ),
        joint_arm_mapping=base_joint_cfg,
        joint_arm_mapping_overrides=joint_overrides,
        hand_retargeter=args.retargeter,
        hand_retargeter_overrides=retargeter_overrides,
        hand_retargeter_config=retargeter_config,
        hand_retargeter_side_configs=retargeter_side_configs,
        control_socket=getattr(args, "control_socket", None),
        control_socket_mode=getattr(
            args, "control_socket_mode", DEFAULT_CONTROL_SOCKET_MODE
        ),
        tls=tls,
        recording=RecordingConfig(
            enabled=args.record,
            run_id=args.run_id,
            collection_mode=args.collection_mode,
            task=getattr(args, "task", None),
            task_id=getattr(args, "task_id", None),
            operator_id=getattr(args, "operator_id", None),
            sidecar_dir=args.sidecar_dir,
            sidecar_in_run_dir=getattr(args, "sidecar_in_run_dir", True),
            stream_sidecar=getattr(args, "stream_sidecar", True),
            attach_run_id=getattr(args, "attach_run_id", None),
            episode_kind=getattr(args, "episode_kind", None),
            contains_recovery=getattr(args, "contains_recovery", None),
            failure_mode=getattr(args, "failure_mode", None),
            retention_policy=getattr(args, "retention_policy", None),
            assignment_id=getattr(args, "assignment_id", None),
            scene_id=getattr(args, "scene_id", None),
            traceparent=getattr(args, "traceparent", None),
        ),
    )

    _configure_run_logging()
    sink_kwargs: dict[str, Any] = {
        "target": config.target,
        "client_id": config.client_id,
        "lease_s": config.lease_s,
    }
    if config.tls is not None:
        sink_kwargs["tls"] = config.tls
    sink = StatorControlSink(**sink_kwargs)
    session_kwargs: dict[str, Any] = {
        "arm_input": arm_input,
        "hand_input": hand_input,
        "triggers": triggers,
    }
    if arm_input_factory is not None:
        session_kwargs["arm_input_factory"] = arm_input_factory
    session = TeleopSession(
        preset_profile,
        config,
        sink,
        **session_kwargs,
    )
    trigger_names = [t.name for t in triggers]
    pico_heading_active = args.arm_input == "pico" and pico_calibrate_heading
    controls_legend = format_controls_legend(
        trigger_names,
        pedal_keymap=pedal_keymap,
        use_colleague_keyboard=start_clutched,
        pico_calibrate_heading=pico_heading_active,
    )
    compact_controls_legend = format_controls_legend(
        trigger_names,
        pedal_keymap=pedal_keymap,
        use_colleague_keyboard=start_clutched,
        pico_calibrate_heading=pico_heading_active,
        compact=True,
    )
    if use_tui:
        with TeleopTui(
            session,
            controls_legend=controls_legend,
            compact_controls_legend=compact_controls_legend,
        ):
            stats = session.run(duration_s=args.duration_s, max_ticks=args.max_ticks)
    else:
        if trigger_names:
            logging.getLogger("stator_teleop.cli").info(
                "Starting teleop (profile=%s target=%s start_clutched=%s) | %s",
                profile_label,
                config.target,
                start_clutched,
                controls_legend,
            )
        stats = session.run(duration_s=args.duration_s, max_ticks=args.max_ticks)
    print(json.dumps(asdict(stats), indent=2))
    return 0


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


def _cmd_calibrate_gello(args: argparse.Namespace) -> int:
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
        help="Optional directory for raw operator input JSONL sidecars used during action-source preflight.",
    )
    check_parser.add_argument(
        "--sidecar-in-run-dir",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether co-located run_dir sidecar recording is enabled during action-source preflight (default: enabled).",
    )
    _add_tls_arguments(check_parser)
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
    run_parser.add_argument(
        "--retargeter",
        choices=("auto", *list_hand_retargeters()),
        default="auto",
        help="Default hand retargeter for both hands (default: auto).",
    )
    run_parser.add_argument(
        "--left-retargeter",
        choices=("auto", *list_hand_retargeters()),
        default=None,
        help="Optional per-side hand retargeter override for the left hand.",
    )
    run_parser.add_argument(
        "--right-retargeter",
        choices=("auto", *list_hand_retargeters()),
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
        "--trigger",
        action="append",
        choices=("none", *list_trigger_sources()),
        default=None,
        help="Operator discrete trigger source; repeatable (e.g. --trigger pedal --trigger keyboard; default: none).",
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
        "--task-id",
        default=None,
        help="Optional stable task identifier forwarded to DataAcquisitionService.StartAcquisition.",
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
        default="absolute",
        help="Joint-space leader mapping mode: absolute or relative incremental (default: absolute).",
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
        "--control-socket",
        type=Path,
        default=None,
        help="Optional local Unix Domain Socket path for litchi-supervisor PackML hold/resume bridge (disabled when unset).",
    )
    run_parser.add_argument(
        "--control-socket-mode",
        type=_parse_octal_mode,
        default=DEFAULT_CONTROL_SOCKET_MODE,
        help="Octal file permissions for --control-socket UDS (default: 0660).",
    )
    run_parser.add_argument(
        "--tui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable live Rich TUI dashboard (default: auto when stderr is a TTY).",
    )
    _add_tls_arguments(run_parser)
    run_parser.set_defaults(handler=_cmd_run)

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
    cal_parser.set_defaults(handler=_cmd_calibrate_gello)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
