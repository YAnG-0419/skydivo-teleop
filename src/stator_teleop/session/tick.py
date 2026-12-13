"""Hot 60 Hz control-loop tick execution, profile-state binding, and hand retargeter cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import logging
import threading
import time
from typing import Any

from stator_teleop.core import (
    ArmInputSample,
    ArmJointSample,
    ArmSide,
    EmbodimentProfile,
    HandGroupProfile,
    HandInputFrame,
    OneEuroConfig,
    Pose,
    SessionConfig,
    TeleopCommand,
)
from stator_teleop.inputs import ArmInputAdapter
from stator_teleop.mapping import (
    HandRetargeter,
    IncrementalArmMapper,
    JointArmMapper,
    resolve_hand_retargeter,
)
from stator_teleop.sink.base import verify_stop_confirmed

logger = logging.getLogger(__name__)


def build_profile_state(
    profile: EmbodimentProfile,
    config: SessionConfig,
    arm_input: ArmInputAdapter | None,
) -> tuple[
    dict[ArmSide, IncrementalArmMapper | JointArmMapper],
    dict[ArmSide, bool],
    dict[ArmSide, bool],
    dict[ArmSide, int],
    dict[ArmSide, bool],
]:
    mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
    side_sens = getattr(arm_input, "side_joint_sensitivity", None)
    side_max_delta = getattr(arm_input, "side_max_relative_delta", None)
    side_max_vel = getattr(arm_input, "side_max_target_velocity", None)
    side_filter_cutoff = getattr(arm_input, "side_filter_min_cutoff", None)
    side_mapping_mode = getattr(arm_input, "side_mapping_mode", None)
    for side, arm_prof in profile.arms.items():
        if arm_prof.control_space == "joint":
            dof = len(arm_prof.joint_names)
            if dof <= 0:
                raise ValueError(
                    f"Joint-space arm profile {arm_prof.group!r} must declare joint_names"
                )
            side_joint_cfg = config.joint_arm_mapping_overrides.get(
                side, config.joint_arm_mapping
            )
            if side not in config.joint_arm_mapping_overrides:
                sens = (
                    side_joint_cfg.joint_sensitivity
                    if side_joint_cfg.joint_sensitivity is not None
                    else (
                        side_sens.get(side) if isinstance(side_sens, Mapping) else None
                    )
                )
                max_delta = (
                    side_joint_cfg.max_relative_delta_rad
                    if side_joint_cfg.max_relative_delta_rad is not None
                    else (
                        side_max_delta.get(side)
                        if isinstance(side_max_delta, Mapping)
                        else None
                    )
                )
                max_vels = (
                    side_joint_cfg.max_target_velocities_rad_s
                    if side_joint_cfg.max_target_velocities_rad_s is not None
                    else (
                        side_max_vel.get(side)
                        if (
                            side_joint_cfg.max_target_velocity_rad_s <= 0.0
                            and isinstance(side_max_vel, Mapping)
                        )
                        else None
                    )
                )
                one_euro = side_joint_cfg.one_euro
                if (
                    isinstance(side_filter_cutoff, Mapping)
                    and side in side_filter_cutoff
                ):
                    cutoff = float(side_filter_cutoff[side])
                    one_euro = (
                        None
                        if cutoff <= 0.0
                        else OneEuroConfig(min_cutoff=cutoff, beta=0.3, d_cutoff=1.0)
                    )
                mode = side_joint_cfg.mode
                if (
                    not config.explicit_joint_mode
                    and isinstance(side_mapping_mode, Mapping)
                    and side in side_mapping_mode
                ):
                    mode = side_mapping_mode[side]
                if (
                    sens is not side_joint_cfg.joint_sensitivity
                    or max_delta is not side_joint_cfg.max_relative_delta_rad
                    or max_vels is not side_joint_cfg.max_target_velocities_rad_s
                    or one_euro != side_joint_cfg.one_euro
                    or mode != side_joint_cfg.mode
                ):
                    side_joint_cfg = replace(
                        side_joint_cfg,
                        one_euro=one_euro,
                        mode=mode,
                        joint_sensitivity=sens,
                        max_relative_delta_rad=max_delta,
                        max_target_velocities_rad_s=max_vels,
                    )
            mappers[side] = JointArmMapper(
                side_joint_cfg,
                dof=dof,
                joint_limits=arm_prof.joint_limits,
            )
        else:
            mappers[side] = IncrementalArmMapper(
                config.arm_mapping,
                arm_prof.base_frame,
            )
    grip_released = {side: not config.start_clutched for side in profile.arms}
    clutch_override = {side: False for side in profile.arms}
    hand_retarget_drops = {side: 0 for side in profile.hands}
    hand_active = {side: False for side in profile.hands}
    return (
        mappers,
        grip_released,
        clutch_override,
        hand_retarget_drops,
        hand_active,
    )


class HandRetargeterManager:
    """Caches and resets per-side hand retargeters without leaking session state."""

    def __init__(
        self,
        *,
        explicit_retargeter: HandRetargeter | None = None,
        explicit_retargeters: Mapping[ArmSide, HandRetargeter] | None = None,
    ) -> None:
        self._explicit: HandRetargeter | None = explicit_retargeter
        self._explicit_by_side: dict[ArmSide, HandRetargeter] = {}
        if explicit_retargeters is not None:
            for side, retargeter in explicit_retargeters.items():
                if side not in ("left", "right"):
                    raise ValueError(f"Invalid hand_retargeters side: {side!r}")
                self._explicit_by_side[side] = retargeter
        self._cached: dict[tuple[ArmSide, type], HandRetargeter] = {}
        self._meta_lock = threading.Lock()
        self._resolved_names: dict[ArmSide, str] = {}

    def clear_cache(self) -> None:
        self._cached.clear()
        with self._meta_lock:
            self._resolved_names = {}

    def reset(
        self,
        sides: Sequence[ArmSide] | None,
        profile_hands: Mapping[ArmSide, HandGroupProfile],
    ) -> None:
        seen_ids: set[int] = set()
        targets: list[HandRetargeter] = []
        if sides is None:
            if self._explicit is not None:
                targets.append(self._explicit)
            targets.extend(self._explicit_by_side.values())
            targets.extend(self._cached.values())
        else:
            side_set = set(sides)
            for side in side_set:
                explicit = self._explicit_by_side.get(side)
                if explicit is not None:
                    targets.append(explicit)
            for (cached_side, _), retargeter in self._cached.items():
                if cached_side in side_set:
                    targets.append(retargeter)
            if self._explicit is not None and (
                not profile_hands or set(profile_hands).issubset(side_set)
            ):
                targets.append(self._explicit)

        for retargeter in targets:
            obj_id = id(retargeter)
            if obj_id in seen_ids:
                continue
            seen_ids.add(obj_id)
            reset_fn = getattr(retargeter, "reset", None)
            if callable(reset_fn):
                reset_fn()

    @staticmethod
    def config_for_side(side: ArmSide, config: SessionConfig) -> dict[str, Any]:
        merged = dict(config.hand_retargeter_config)
        side_cfg = config.hand_retargeter_side_configs.get(side)
        if side_cfg:
            merged.update(side_cfg)
        return merged

    def resolved_name(self, side: ArmSide, config: SessionConfig) -> str:
        explicit_side = self._explicit_by_side.get(side)
        if explicit_side is not None:
            return explicit_side.name
        if self._explicit is not None:
            return self._explicit.name
        with self._meta_lock:
            cached_name = self._resolved_names.get(side)
        if cached_name is not None:
            return cached_name
        return config.hand_retargeter_overrides.get(side, config.hand_retargeter)

    def metadata(
        self, profile: EmbodimentProfile, config: SessionConfig
    ) -> dict[str, Any]:
        sides_meta: dict[str, str] = {
            side: self.resolved_name(side, config) for side in profile.hands
        }
        meta: dict[str, Any] = {
            "default": config.hand_retargeter,
            "sides": sides_meta,
        }
        if config.hand_retargeter_config:
            meta["config"] = dict(config.hand_retargeter_config)
        if config.hand_retargeter_side_configs:
            meta["side_configs"] = {
                side: dict(cfg)
                for side, cfg in config.hand_retargeter_side_configs.items()
                if cfg
            }
        return meta

    def get(
        self,
        side: ArmSide,
        sample: HandInputFrame,
        hand_prof: HandGroupProfile,
        config: SessionConfig,
    ) -> HandRetargeter:
        explicit_side = self._explicit_by_side.get(side)
        if explicit_side is not None:
            return explicit_side
        if self._explicit is not None:
            return self._explicit
        key = (side, type(sample))
        retargeter = self._cached.get(key)
        if retargeter is None:
            retargeter_name = config.hand_retargeter_overrides.get(
                side, config.hand_retargeter
            )
            retargeter_cfg = self.config_for_side(side, config)
            retargeter = resolve_hand_retargeter(
                retargeter_name,
                sample,
                hand_prof,
                config=retargeter_cfg or None,
            )
            self._cached[key] = retargeter
            with self._meta_lock:
                self._resolved_names = {**self._resolved_names, side: retargeter.name}
        return retargeter


def execute_control_tick(
    session: Any, now_s: float | None = None
) -> TeleopCommand | None:
    """Execute one strictly non-blocking control-loop tick for *session*."""
    if session.phase not in ("connecting", "running"):
        return None

    step_t0 = time.perf_counter()
    try:
        tick_s = time.monotonic() if now_s is None else float(now_s)
        session._tick_thread_id = threading.get_ident()
        session.stats.ticks += 1

        session._drain_connect_result(tick_s)
        session._drain_tool_result(tick_s)
        session._drain_recording_errors(tick_s)
        session._drain_hand_retargeter_reset()

        if session._connection_state == "connected":
            lease_err = session._sink_lease_error()
            if lease_err is not None:
                session._handle_transport_drop(lease_err, tick_s, context="lease")

        for trigger in session._triggers:
            for event in trigger.poll(tick_s):
                if not session._handle_trigger(event, tick_s=tick_s):
                    return None

        if session._connection_state != "connected":
            if session._arm_input is not None:
                session._arm_input.poll(tick_s)
            if session._hand_input is not None:
                session._hand_input.poll(tick_s)
            if (
                not session._connection.in_flight
                and session._next_retry_at is not None
                and tick_s >= session._next_retry_at
            ):
                session._launch_connect_worker()
            return TeleopCommand()

        if session._hold.is_inhibited:
            if session._hold.needs_apply:
                session._apply_hold_in_step(tick_s)
            if session._arm_input is not None:
                session._arm_input.poll(tick_s)
            if session._hand_input is not None:
                session._hand_input.poll(tick_s)
            return TeleopCommand()

        arm_targets: dict[str, Pose] = {}
        arm_joint_targets: dict[str, tuple[float, ...]] = {}
        hand_targets: dict[str, tuple[float, ...]] = {}
        teach_locked = (
            session._free_drive_active or session._pending_action == "TEACH ON"
        )

        if session._arm_input is not None:
            arm_samples = session._arm_input.poll(tick_s)
            session._write_sidecar_arm_samples(arm_samples)

            groups_to_stop: list[str] = []
            disengaged_sides: list[ArmSide] = []
            for side, arm_prof in session.profile.arms.items():
                mapper = session._arm_mappers[side]
                sample = arm_samples.get(side)
                if sample is None:
                    continue

                if teach_locked:
                    continue
                if session._clutch_override[side]:
                    if mapper.state == "clutched":
                        mapper.begin_align()
                elif session.config.require_grip:
                    if sample.gripped:
                        if mapper.state == "clutched" and session.grip_released[side]:
                            mapper.begin_align()
                    else:
                        session.grip_released[side] = True
                        if mapper.state in ("aligning", "engaged", "paused"):
                            was_active = mapper.state in ("aligning", "engaged")
                            mapper.set_clutched()
                            if was_active:
                                groups_to_stop.append(arm_prof.group)
                                disengaged_sides.append(side)
                else:
                    if mapper.state == "clutched" and session.grip_released[side]:
                        mapper.begin_align()

            if groups_to_stop:
                try:
                    stop_res = session.sink.stop(
                        "controlled_stop", groups=groups_to_stop
                    )
                    verify_stop_confirmed(
                        stop_res,
                        level="controlled_stop",
                        requested_groups=groups_to_stop,
                        allow_none=True,
                    )
                except Exception as exc:
                    session._hold.mark_motion_unknown(groups_to_stop)
                    if session._handle_sink_error(
                        exc,
                        tick_s=tick_s,
                        context="stop",
                        sides=disengaged_sides,
                    ):
                        return TeleopCommand()
                else:
                    session._hold.mark_motion_stopped(groups_to_stop)
            if disengaged_sides and not session._hands_independent:
                session._reset_hand_retargeters(disengaged_sides)
            for side in disengaged_sides:
                session._emit_recording_marker(
                    "clutch_paused",
                    {"side": side, "target": "arm", "source": "grip"},
                )

            any_aligning = any(
                session._arm_mappers[side].state == "aligning"
                for side in session.profile.arms
            )
            snapshot = None
            if any_aligning:
                try:
                    snapshot = session.sink.observe(session.profile.arm_groups(), ())
                except Exception as exc:
                    if session._handle_sink_error(
                        exc, tick_s=tick_s, context="observe"
                    ):
                        return TeleopCommand()
                    snapshot = None

            paused_groups: list[str] = []
            paused_sides: list[ArmSide] = []
            engaged_paused_sides: list[ArmSide] = []
            for side, arm_prof in session.profile.arms.items():
                mapper = session._arm_mappers[side]
                prev_state = mapper.state
                sample = arm_samples.get(side)
                if isinstance(mapper, JointArmMapper):
                    joint_sample = (
                        sample if isinstance(sample, ArmJointSample) else None
                    )
                    robot_joints = (
                        snapshot.arm_joints.get(arm_prof.group)
                        if snapshot is not None
                        else None
                    )
                    target_q = mapper.step(joint_sample, robot_joints, tick_s)
                    if target_q is not None:
                        arm_joint_targets[arm_prof.group] = target_q
                else:
                    pose_sample = sample if isinstance(sample, ArmInputSample) else None
                    robot_pose = (
                        snapshot.arm_poses.get(arm_prof.group)
                        if snapshot is not None
                        else None
                    )
                    target_pose = mapper.step(pose_sample, robot_pose, tick_s)
                    if target_pose is not None:
                        arm_targets[arm_prof.group] = target_pose

                if prev_state != "engaged" and mapper.state == "engaged":
                    session._record_event(
                        "INFO",
                        f"arm.{side}",
                        f"Arm {side} ({arm_prof.group}) engaged",
                    )
                    logger.info("Arm %s (%s) engaged", side, arm_prof.group)
                    if prev_state == "paused":
                        session._emit_recording_marker(
                            "clutch_engaged",
                            {
                                "side": side,
                                "target": "arm",
                                "source": (
                                    "input_recovery"
                                    if session._clutch_override[side]
                                    else "grip"
                                ),
                            },
                        )
                    elif not session._clutch_override[side]:
                        session._emit_recording_marker(
                            "clutch_engaged",
                            {"side": side, "target": "arm", "source": "grip"},
                        )
                if prev_state in ("aligning", "engaged") and mapper.state == "paused":
                    session._record_event(
                        "WARN",
                        f"arm.{side}",
                        f"Arm {side} ({arm_prof.group}) paused (sample_present={sample is not None})",
                    )
                    logger.warning(
                        "Arm %s (%s) paused (sample_present=%s)",
                        side,
                        arm_prof.group,
                        sample is not None,
                    )
                    paused_groups.append(arm_prof.group)
                    paused_sides.append(side)
                    if prev_state == "engaged":
                        engaged_paused_sides.append(side)

            if paused_groups:
                try:
                    stop_res = session.sink.stop(
                        "controlled_stop", groups=paused_groups
                    )
                    verify_stop_confirmed(
                        stop_res,
                        level="controlled_stop",
                        requested_groups=paused_groups,
                        allow_none=True,
                    )
                except Exception as exc:
                    session._hold.mark_motion_unknown(paused_groups)
                    if session._handle_sink_error(
                        exc, tick_s=tick_s, context="stop", sides=paused_sides
                    ):
                        return TeleopCommand()
                else:
                    session._hold.mark_motion_stopped(paused_groups)
            if paused_sides and not session._hands_independent:
                session._reset_hand_retargeters(paused_sides)
            for side in engaged_paused_sides:
                session._emit_recording_marker(
                    "clutch_paused",
                    {"side": side, "target": "arm", "source": "input_timeout"},
                )

        if session._hand_input is not None:
            hand_samples = session._hand_input.poll(tick_s)
            session._write_sidecar_hand_samples(hand_samples)

            active_hands: dict[ArmSide, bool] = {
                side: False for side in session.profile.hands
            }
            if not session._hands_clutched:
                any_arm_engaged = any(
                    m.state == "engaged" for m in session._arm_mappers.values()
                )
                for side, sample in hand_samples.items():
                    hand_prof = session.profile.hands.get(side)
                    if hand_prof is None:
                        continue
                    if session._hands_independent:
                        side_active = True
                    elif session._arm_input is None:
                        side_active = not session._hand_only_disengaged
                    elif side in session._arm_mappers:
                        side_active = session._arm_mappers[side].state == "engaged"
                    else:
                        side_active = any_arm_engaged
                    if not side_active:
                        continue
                    active_hands[side] = True
                    retargeter = session._hand_retargeter_mgr.get(
                        side, sample, hand_prof, session.config
                    )
                    positions = retargeter.retarget(sample, hand_prof)
                    if positions is not None:
                        hand_targets[hand_prof.group] = positions
                        session._telemetry.record_hand_positions(side, positions)
                    else:
                        with session._telemetry_lock:
                            session._hand_retarget_drops[side] = (
                                session._hand_retarget_drops.get(side, 0) + 1
                            )
            with session._telemetry_lock:
                session._hand_active = active_hands

        cmd = TeleopCommand(
            arm_poses=arm_targets,
            arm_joints=arm_joint_targets,
            hand_joints=hand_targets,
            ttl_s=session.config.servo_ttl_s,
            max_linear_step_m=session.config.max_linear_step_m,
            max_angular_step_rad=session.config.max_angular_step_rad,
            max_joint_step_rad=session.config.max_joint_step_rad,
        )
        if not cmd.is_empty():
            commanded_groups = (
                *cmd.arm_poses.keys(),
                *cmd.arm_joints.keys(),
                *cmd.hand_joints.keys(),
            )
            try:
                session.sink.send_servo(cmd)
            except Exception as exc:
                session._hold.mark_motion_unknown(commanded_groups)
                affected_sides = [
                    side
                    for side, arm_prof in session.profile.arms.items()
                    if arm_prof.group in cmd.arm_poses
                    or arm_prof.group in cmd.arm_joints
                ]
                if session._handle_sink_error(
                    exc,
                    tick_s=tick_s,
                    context="send_servo",
                    sides=affected_sides or None,
                ):
                    return TeleopCommand()
                return None
            session.stats.commands_sent += 1
            session._hold.mark_motion_active(commanded_groups)
            session._record_sidecar_command(tick_s, cmd)
            return cmd

        return None
    finally:
        step_ms = (time.perf_counter() - step_t0) * 1000.0
        session._telemetry.record_step_timing(step_ms, time.monotonic())
