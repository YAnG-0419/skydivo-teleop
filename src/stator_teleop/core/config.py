from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from .tracing import validate_traceparent
from .types import (
    AcquireMode,
    ArmSide,
    EpisodeKind,
    JointMappingMode,
    RetentionPolicy,
)


@dataclass(frozen=True, slots=True)
class OneEuroConfig:
    min_cutoff: float = 1.0
    beta: float = 0.5
    d_cutoff: float = 1.0


@dataclass(frozen=True, slots=True)
class ArmMappingConfig:
    operator_frame: str = "torso"
    position_scale: float = 1.0
    input_timeout_s: float = 0.2
    one_euro: OneEuroConfig = field(default_factory=OneEuroConfig)
    base_rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class JointArmMappingConfig:
    start_align_tol_rad: float = 0.25
    slew_rate_rad_s: float = 0.0
    input_timeout_s: float = 0.2
    one_euro: OneEuroConfig | None = field(
        default_factory=lambda: OneEuroConfig(min_cutoff=2.0, beta=0.3, d_cutoff=1.0)
    )
    mode: JointMappingMode = "absolute"
    joint_sensitivity: tuple[float, ...] | None = None
    max_relative_delta_rad: tuple[float, ...] | None = None
    max_target_velocity_rad_s: float = 0.0
    max_target_velocities_rad_s: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class TlsSettings:
    """Optional TLS / mTLS certificate paths for step-ca / gRPC transport."""

    ca_cert_path: Path | None = None
    cert_path: Path | None = None
    key_path: Path | None = None
    server_name_override: str | None = None

    def __post_init__(self) -> None:
        if bool(self.cert_path) != bool(self.key_path):
            raise ValueError(
                "TlsSettings requires both cert_path and key_path when either is set"
            )


@dataclass(frozen=True, slots=True)
class RecordingConfig:
    enabled: bool = False
    run_id: str | None = None
    collection_mode: str = "teleop"
    task: str | None = None
    task_id: str | None = None
    task_description: str | None = None
    operator_id: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sidecar_dir: Path | None = None
    sidecar_in_run_dir: bool = True
    stream_sidecar: bool = True
    attach_run_id: str | None = None
    episode_kind: EpisodeKind | None = None
    contains_recovery: bool | None = None
    failure_mode: str | None = None
    retention_policy: RetentionPolicy | None = None
    assignment_id: str | None = None
    scene_id: str | None = None
    traceparent: str | None = None
    require_action_source: bool = True
    supervisor_url: str | None = None
    supervisor_socket: Path | None = None
    supervisor_timeout_s: float = 1.5

    def __post_init__(self) -> None:
        if self.traceparent is not None:
            object.__setattr__(
                self, "traceparent", validate_traceparent(self.traceparent)
            )
        if (
            isinstance(self.supervisor_timeout_s, bool)
            or not math.isfinite(self.supervisor_timeout_s)
            or self.supervisor_timeout_s <= 0.0
        ):
            raise ValueError(
                "RecordingConfig.supervisor_timeout_s must be finite and > 0.0"
            )


DEFAULT_CONTROL_SOCKET_MODE: int = 0o660


@dataclass(frozen=True, slots=True)
class SessionConfig:
    target: str = "localhost:50051"
    client_id: str = "stator_teleop"
    rate_hz: float = 60.0
    servo_ttl_s: float = 0.15
    lease_s: float = 15.0
    acquire_mode: AcquireMode = "exclusive"
    stop_on_takeover: bool = True
    max_linear_step_m: float | None = 0.05
    max_angular_step_rad: float | None = 0.25
    max_joint_step_rad: float | None = 0.25
    require_grip: bool = True
    start_clutched: bool = False
    pico_ignore_grip: bool = False
    hands_follow_arms: bool = False
    home_joints: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    home_hold_s: float = 0.8
    home_max_speed_rad_s: float = 0.35
    wait_for_server: bool = False
    reconnect_interval_s: float = 2.0
    arm_mapping: ArmMappingConfig = field(default_factory=ArmMappingConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    joint_arm_mapping: JointArmMappingConfig = field(
        default_factory=JointArmMappingConfig
    )
    joint_arm_mapping_overrides: Mapping[ArmSide, JointArmMappingConfig] = field(
        default_factory=dict
    )
    explicit_joint_mode: bool = False
    hand_retargeter: str = "auto"
    hand_retargeter_overrides: Mapping[ArmSide, str] = field(default_factory=dict)
    hand_retargeter_config: Mapping[str, Any] = field(default_factory=dict)
    hand_retargeter_side_configs: Mapping[ArmSide, Mapping[str, Any]] = field(
        default_factory=dict
    )
    sharpa_v4_assets_dir: str | None = None
    sharpa_v4_python: str | None = None
    sharpa_v4_filter_alpha: float = 1.0
    control_socket: Path | None = None
    control_socket_mode: int = DEFAULT_CONTROL_SOCKET_MODE
    tls: TlsSettings | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.sharpa_v4_filter_alpha, bool)
            or not isinstance(self.sharpa_v4_filter_alpha, int | float)
            or not math.isfinite(self.sharpa_v4_filter_alpha)
            or not (0.0 < float(self.sharpa_v4_filter_alpha) <= 1.0)
        ):
            raise ValueError(
                "SessionConfig.sharpa_v4_filter_alpha must be finite and in (0.0, 1.0]"
            )
        if (
            isinstance(self.control_socket_mode, bool)
            or not isinstance(self.control_socket_mode, int)
            or not (0 <= self.control_socket_mode <= 0o777)
        ):
            raise ValueError(
                "SessionConfig.control_socket_mode must be an octal mode in 0o000..0o777"
            )
        if not math.isfinite(self.home_hold_s) or self.home_hold_s < 0.0:
            raise ValueError("SessionConfig.home_hold_s must be finite and >= 0.0")
        if (
            not math.isfinite(self.home_max_speed_rad_s)
            or self.home_max_speed_rad_s <= 0.0
        ):
            raise ValueError(
                "SessionConfig.home_max_speed_rad_s must be finite and > 0.0"
            )
        if self.home_joints:
            validated_home: dict[str, tuple[float, ...]] = {}
            for group, raw_vals in self.home_joints.items():
                if not isinstance(group, str) or not group.strip():
                    raise ValueError(
                        f"SessionConfig.home_joints keys must be non-empty strings, got {group!r}"
                    )
                if isinstance(raw_vals, str | bytes):
                    raise ValueError(
                        f"SessionConfig.home_joints[{group!r}] must be a sequence of floats"
                    )
                vals = tuple(float(v) for v in raw_vals)
                if not vals or not all(math.isfinite(v) for v in vals):
                    raise ValueError(
                        f"SessionConfig.home_joints[{group!r}] must be non-empty finite floats"
                    )
                validated_home[group.strip()] = vals
            object.__setattr__(self, "home_joints", validated_home)
