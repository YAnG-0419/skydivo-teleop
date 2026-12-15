"""Live teleoperation session CLI command and adapter/filter builders."""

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

from stator_teleop.cli.cmd_inspect import build_tls_settings, try_get_preset_profile
from stator_teleop.cli.tui import TeleopTui, format_controls_legend
from stator_teleop.core import (
    DEFAULT_CONTROL_SOCKET_MODE,
    ArmMappingConfig,
    ArmSide,
    EmbodimentProfile,
    JointArmMappingConfig,
    OneEuroConfig,
    RecordingConfig,
    SessionConfig,
)
from stator_teleop.inputs import (
    COLLEAGUE_KEYBOARD_KEY_MAP,
    COLLEAGUE_PEDAL_KEYCODE_MAP,
    DEFAULT_PEDAL_KEYCODE_MAP,
    GelloArmInput,
    create_arm_input,
    create_hand_input,
    create_trigger_source,
)
from stator_teleop.inputs.base import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.mapping import validate_lp_alpha
from stator_teleop.session import TeleopSession
from stator_teleop.sink import StatorControlSink


def build_arm_input(
    kind: str,
    *,
    gello_config: Path | None = None,
    profile: EmbodimentProfile | None = None,
    start_clutched: bool = False,
    pico_calibrate_heading: bool = False,
    pico_ignore_grip: bool = False,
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
        kwargs["ignore_grip"] = pico_ignore_grip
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


def build_hand_input(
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


def build_triggers(
    kinds: str | Sequence[str] | None,
    *,
    pedal_devices: Sequence[str] | None = None,
    pedal_keymap: Literal["default", "colleague"] = "default",
    use_colleague_keyboard: bool = False,
    keyboard_echo: bool = True,
    pico_stale_timeout_s: float | None = None,
    auto_pico_home: bool = False,
) -> tuple[TriggerSource, ...]:
    raw_items: list[str] = []
    if kinds is not None:
        raw_seq = (kinds,) if isinstance(kinds, str) else tuple(kinds)
        for entry in raw_seq:
            for token in str(entry).split(","):
                cleaned = token.strip()
                if cleaned:
                    raw_items.append(cleaned)

    explicit_none = "none" in raw_items
    keymap = (
        COLLEAGUE_PEDAL_KEYCODE_MAP
        if pedal_keymap == "colleague"
        else DEFAULT_PEDAL_KEYCODE_MAP
    )
    sources: list[TriggerSource] = []
    seen: set[str] = set()
    for kind in raw_items:
        if kind == "none" or kind in seen:
            continue
        seen.add(kind)
        kwargs: dict[str, Any] = {}
        if kind == "pedal":
            kwargs["keycode_map"] = keymap
            if pedal_devices:
                kwargs["device_paths"] = tuple(pedal_devices)
        elif kind == "keyboard":
            if pedal_keymap == "colleague" or use_colleague_keyboard:
                kwargs["key_map"] = COLLEAGUE_KEYBOARD_KEY_MAP
            kwargs["echo"] = keyboard_echo
        elif kind == "pico" and pico_stale_timeout_s is not None:
            kwargs["stale_timeout_s"] = pico_stale_timeout_s
        try:
            src = create_trigger_source(kind, **kwargs)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if src is not None:
            sources.append(src)

    if auto_pico_home and "pico" not in seen and not explicit_none:
        pico_kwargs: dict[str, Any] = {"button_map": {}}
        if pico_stale_timeout_s is not None:
            pico_kwargs["stale_timeout_s"] = pico_stale_timeout_s
        src = create_trigger_source("pico", **pico_kwargs)
        if src is not None:
            sources.append(src)

    return tuple(sources)


def configure_run_logging() -> None:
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


def load_retargeter_config_yaml(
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


def load_home_config_yaml(path: Path | None) -> dict[str, tuple[float, ...]]:
    if path is None:
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Home config {path} must contain a top-level YAML mapping")
    source = raw.get("home_joints", raw) if "home_joints" in raw else raw
    if not isinstance(source, Mapping):
        raise ValueError(f"{path}: 'home_joints' must be a mapping")
    parsed: dict[str, tuple[float, ...]] = {}
    for raw_group, raw_vals in source.items():
        if not isinstance(raw_group, str) or not raw_group.strip():
            raise ValueError(
                f"{path}: home group key must be a non-empty string, got {raw_group!r}"
            )
        if isinstance(raw_vals, str | bytes) or not isinstance(raw_vals, Sequence):
            raise ValueError(
                f"{path}: home joints for {raw_group!r} must be a sequence of floats"
            )
        vals: list[float] = []
        for idx, item in enumerate(raw_vals):
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise ValueError(
                    f"{path}: {raw_group!r}[{idx}] must be a real number, got {item!r}"
                )
            val = float(item)
            if not math.isfinite(val):
                raise ValueError(
                    f"{path}: {raw_group!r}[{idx}] must be finite, got {item!r}"
                )
            vals.append(val)
        if not vals:
            raise ValueError(f"{path}: home joints for {raw_group!r} must be non-empty")
        parsed[raw_group.strip()] = tuple(vals)
    return parsed


def resolve_arm_one_euro(
    cutoff_hz: float | None,
    beta: float | None,
    *,
    arm_input_kind: str,
) -> OneEuroConfig:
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


def resolve_joint_one_euro(
    cutoff_hz: float | None, *, arm_input_kind: str
) -> OneEuroConfig | None:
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


def parse_max_target_velocity(
    raw: str | float | int | None,
) -> tuple[float, tuple[float, ...] | None]:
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


def parse_octal_mode(raw: str) -> int:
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


def cmd_run(
    args: argparse.Namespace,
    *,
    sink_cls: Callable[..., Any] = StatorControlSink,
    session_cls: Callable[..., Any] = TeleopSession,
    tui_cls: Callable[..., Any] = TeleopTui,
    build_triggers_fn: Callable[..., tuple[TriggerSource, ...]] = build_triggers,
) -> int:
    tls = build_tls_settings(args)
    preset_profile = try_get_preset_profile(args.profile)
    retargeter_overrides: dict[ArmSide, str] = {}
    if getattr(args, "left_retargeter", None) is not None:
        retargeter_overrides["left"] = args.left_retargeter
    if getattr(args, "right_retargeter", None) is not None:
        retargeter_overrides["right"] = args.right_retargeter
    retargeter_config, retargeter_side_configs = load_retargeter_config_yaml(
        getattr(args, "retargeter_config", None)
    )
    hand_lp_alpha = getattr(args, "hand_lp_alpha", None)
    if hand_lp_alpha is not None:
        retargeter_config["lp_alpha"] = validate_lp_alpha(
            hand_lp_alpha, label="--hand-lp-alpha"
        )

    start_clutched = bool(getattr(args, "start_clutched", False))
    hands_follow_arms = bool(getattr(args, "hands_follow_arms", False))
    pico_calibrate_heading = bool(getattr(args, "pico_calibrate_heading", False))
    pico_ignore_grip = bool(getattr(args, "pico_ignore_grip", False))
    home_joints = load_home_config_yaml(getattr(args, "home_config", None))
    home_hold_s = float(getattr(args, "home_hold_s", 0.8))
    home_max_speed_rad_s = float(getattr(args, "home_max_speed_rad_s", 0.35))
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
        arm_input = build_arm_input(
            args.arm_input,
            gello_config=gello_config,
            profile=preset_profile,
            start_clutched=start_clutched,
            pico_calibrate_heading=pico_calibrate_heading,
            pico_ignore_grip=pico_ignore_grip,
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
                return build_arm_input(
                    arm_input_kind,
                    gello_config=gello_config,
                    profile=resolved_profile,
                    start_clutched=start_clutched,
                    pico_calibrate_heading=pico_calibrate_heading,
                    pico_ignore_grip=pico_ignore_grip,
                    arm_input_timeout_s=arm_input_timeout_s,
                )

            arm_input_factory = _make_deferred_arm_input
    hand_input = build_hand_input(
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
    triggers = build_triggers_fn(
        args.trigger,
        pedal_devices=getattr(args, "pedal_device", None),
        pedal_keymap=pedal_keymap,
        use_colleague_keyboard=start_clutched,
        keyboard_echo=not use_tui,
        pico_stale_timeout_s=arm_input_timeout_s,
        auto_pico_home=args.arm_input == "pico" and bool(home_joints),
    )

    cli_joint_cutoff = getattr(args, "joint_filter_cutoff", None)
    base_one_euro = resolve_joint_one_euro(
        cli_joint_cutoff, arm_input_kind=args.arm_input
    )
    cli_max_vel_raw = getattr(args, "max_target_velocity", None)
    cli_max_vel_scalar, cli_max_vel_vec = parse_max_target_velocity(cli_max_vel_raw)
    cli_joint_mode = getattr(args, "joint_mode", None)
    base_joint_cfg = JointArmMappingConfig(
        start_align_tol_rad=args.align_tol_rad,
        slew_rate_rad_s=args.slew_rate_rad_s,
        input_timeout_s=arm_input_timeout_s,
        one_euro=base_one_euro,
        mode=cli_joint_mode or "absolute",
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
            side_mode = (
                cli_joint_mode
                if cli_joint_mode is not None
                else (gello_cfg.mapping_mode or base_joint_cfg.mode)
            )
            if (
                gello_cfg.joint_sensitivity is not None
                or gello_cfg.max_relative_delta is not None
                or gello_cfg.filter_min_cutoff is not None
                or gello_cfg.max_target_velocity is not None
                or gello_cfg.mapping_mode is not None
            ):
                joint_overrides[side] = JointArmMappingConfig(
                    start_align_tol_rad=base_joint_cfg.start_align_tol_rad,
                    slew_rate_rad_s=base_joint_cfg.slew_rate_rad_s,
                    input_timeout_s=base_joint_cfg.input_timeout_s,
                    one_euro=side_one_euro,
                    mode=side_mode,
                    joint_sensitivity=gello_cfg.joint_sensitivity,
                    max_relative_delta_rad=gello_cfg.max_relative_delta,
                    max_target_velocity_rad_s=side_max_vel_scalar,
                    max_target_velocities_rad_s=side_max_vel_vec,
                )

    arm_one_euro = resolve_arm_one_euro(
        getattr(args, "arm_filter_cutoff", None),
        getattr(args, "arm_filter_beta", None),
        arm_input_kind=args.arm_input,
    )
    operator_frame = (
        preset_profile.operator_frame if preset_profile is not None else "torso"
    )
    profile_label = preset_profile.name if preset_profile is not None else args.profile
    raw_sharpa_v4_alpha = getattr(args, "sharpa_v4_filter_alpha", None)
    sharpa_v4_filter_alpha = (
        1.0 if raw_sharpa_v4_alpha is None else float(raw_sharpa_v4_alpha)
    )
    config = SessionConfig(
        target=args.target,
        client_id=args.client_id,
        rate_hz=args.rate_hz,
        servo_ttl_s=args.servo_ttl_s,
        lease_s=args.lease_s,
        acquire_mode=args.acquire_mode,
        require_grip=args.require_grip,
        start_clutched=start_clutched,
        pico_ignore_grip=pico_ignore_grip,
        hands_follow_arms=hands_follow_arms,
        home_joints=home_joints,
        home_hold_s=home_hold_s,
        home_max_speed_rad_s=home_max_speed_rad_s,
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
        explicit_joint_mode=cli_joint_mode is not None,
        hand_retargeter=args.retargeter,
        hand_retargeter_overrides=retargeter_overrides,
        hand_retargeter_config=retargeter_config,
        hand_retargeter_side_configs=retargeter_side_configs,
        sharpa_v4_assets_dir=getattr(args, "sharpa_v4_assets_dir", None),
        sharpa_v4_python=getattr(args, "sharpa_v4_python", None),
        sharpa_v4_filter_alpha=sharpa_v4_filter_alpha,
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
            task_description=getattr(args, "task_description", None),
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
            supervisor_url=getattr(args, "supervisor_url", None),
            supervisor_socket=getattr(args, "supervisor_socket", None),
        ),
    )

    configure_run_logging()
    sink_kwargs: dict[str, Any] = {
        "target": config.target,
        "client_id": config.client_id,
        "lease_s": config.lease_s,
    }
    if config.tls is not None:
        sink_kwargs["tls"] = config.tls
    sink = sink_cls(**sink_kwargs)
    session_kwargs: dict[str, Any] = {
        "arm_input": arm_input,
        "hand_input": hand_input,
        "triggers": triggers,
    }
    if arm_input_factory is not None:
        session_kwargs["arm_input_factory"] = arm_input_factory
    session = session_cls(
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
        with tui_cls(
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
