from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from stator_teleop.core import (
    ArmInputSample,
    ArmJointSample,
    ArmSide,
    ArmState,
    ArmTelemetry,
    EmbodimentProfile,
    EpisodeOutcome,
    EventEntry,
    EventLevel,
    HandGroupProfile,
    HandInputFrame,
    HandTelemetry,
    InputHealth,
    LoopTelemetry,
    Pose,
    ServoTelemetry,
    SessionConfig,
    SessionPhase,
    SessionSnapshot,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.inputs.base import ArmInputAdapter, HandInputAdapter, TriggerSource
from stator_teleop.mapping import (
    HandRetargeter,
    IncrementalArmMapper,
    JointArmMapper,
    resolve_hand_retargeter,
)
from stator_teleop.sink import ControlSink, JsonlInputSidecar

logger = logging.getLogger(__name__)


def _trace_scope_cm(trace_id: str) -> AbstractContextManager[str]:
    try:
        from stator.core.tracing import trace_scope
    except ImportError:
        return nullcontext(trace_id)
    return trace_scope(trace_id)


@dataclass
class SessionStats:
    """Mutable runtime counters and recording summaries for a TeleopSession."""

    ticks: int = 0
    commands_sent: int = 0
    episodes_started: int = 0
    episodes_completed: int = 0
    episodes_discarded: int = 0
    takeovers: int = 0
    lease_epoch: int = 0
    trace_id: str = ""
    recording_runs: list[dict[str, Any]] = field(default_factory=list)


class TeleopSession:
    """Layer 4 teleoperation session state machine over a ControlSink."""

    def __init__(
        self,
        profile: EmbodimentProfile,
        config: SessionConfig,
        sink: ControlSink,
        *,
        arm_input: ArmInputAdapter | None = None,
        hand_input: HandInputAdapter | None = None,
        triggers: Sequence[TriggerSource] = (),
        hand_retargeter: HandRetargeter | None = None,
        hand_retargeters: Mapping[ArmSide, HandRetargeter] | None = None,
    ) -> None:
        if config.rate_hz <= 0.0:
            raise ValueError("SessionConfig.rate_hz must be > 0")
        self.profile = profile
        self.config = config
        self.sink = sink
        self._arm_input = arm_input
        self._hand_input = hand_input
        self._triggers: tuple[TriggerSource, ...] = tuple(triggers)
        self._explicit_hand_retargeter: HandRetargeter | None = hand_retargeter
        self._explicit_hand_retargeters: dict[ArmSide, HandRetargeter] = {}
        if hand_retargeters is not None:
            for side, retargeter in hand_retargeters.items():
                if side not in ("left", "right"):
                    raise ValueError(f"Invalid hand_retargeters side: {side!r}")
                self._explicit_hand_retargeters[side] = retargeter
        self._hand_retargeters: dict[tuple[ArmSide, type], HandRetargeter] = {}

        self._arm_mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
        side_sens = getattr(arm_input, "side_joint_sensitivity", None)
        side_max_delta = getattr(arm_input, "side_max_relative_delta", None)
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
                            side_sens.get(side)
                            if isinstance(side_sens, Mapping)
                            else None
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
                    if (
                        sens is not side_joint_cfg.joint_sensitivity
                        or max_delta is not side_joint_cfg.max_relative_delta_rad
                    ):
                        side_joint_cfg = replace(
                            side_joint_cfg,
                            joint_sensitivity=sens,
                            max_relative_delta_rad=max_delta,
                        )
                self._arm_mappers[side] = JointArmMapper(
                    side_joint_cfg,
                    dof=dof,
                    joint_limits=arm_prof.joint_limits,
                )
            else:
                self._arm_mappers[side] = IncrementalArmMapper(
                    config.arm_mapping,
                    arm_prof.base_frame,
                )
        self.grip_released: dict[ArmSide, bool] = {
            side: not config.start_clutched for side in profile.arms
        }
        self._clutch_override: dict[ArmSide, bool] = {
            side: False for side in profile.arms
        }
        self._global_pedal_clutched: bool = False
        self._hands_independent: bool = bool(config.start_clutched)
        self._hands_clutched: bool = bool(config.start_clutched)
        self._hand_only_disengaged: bool = bool(config.start_clutched)

        self.phase: SessionPhase = "idle"
        self.recording_active: bool = False
        self.active_run_id: str | None = None
        self.sidecar: JsonlInputSidecar | None = None
        self.stats = SessionStats()
        self._closed: bool = False

        self._telemetry_lock = threading.Lock()
        self._events: deque[EventEntry] = deque(maxlen=50)
        self._step_ms_sum: float = 0.0
        self._step_ms_count: int = 0
        self._step_ms_max: float = 0.0
        self._overrun_count: int = 0
        self._step_stamps: deque[float] = deque(maxlen=60)
        self._recording_started_monotonic_s: float | None = None
        self._hand_last_positions: dict[ArmSide, tuple[float, ...]] = {}
        self._hand_retarget_drops: dict[ArmSide, int] = {
            side: 0 for side in profile.hands
        }
        self._hand_active: dict[ArmSide, bool] = {side: False for side in profile.hands}

    def __enter__(self) -> TeleopSession:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def pedal_clutched(self) -> bool:
        return self._global_pedal_clutched or any(self._clutch_override.values())

    @property
    def clutch_engaged(self) -> bool:
        return self.pedal_clutched or any(
            mapper.state in ("aligning", "engaged")
            for mapper in self._arm_mappers.values()
        )

    @property
    def arm_states(self) -> dict[ArmSide, ArmState]:
        return {side: mapper.state for side, mapper in self._arm_mappers.items()}

    @property
    def hands_clutched(self) -> bool:
        return self._hands_clutched

    def _active_arm_groups(self) -> tuple[str, ...]:
        if self._arm_input is None:
            return ()
        return self.profile.arm_groups()

    def _active_hand_groups(self) -> tuple[str, ...]:
        if self._hand_input is None:
            return ()
        return self.profile.hand_groups()

    def _active_groups(self) -> tuple[str, ...]:
        return (*self._active_arm_groups(), *self._active_hand_groups())

    def _groups_for_sides(
        self,
        sides: Sequence[ArmSide] | None,
        *,
        include_hands: bool = True,
    ) -> tuple[str, ...]:
        if sides is None:
            return self._active_groups() if include_hands else self._active_arm_groups()
        groups: list[str] = []
        if self._arm_input is not None:
            for side in sides:
                if side in self.profile.arms:
                    groups.append(self.profile.arms[side].group)
        if include_hands and self._hand_input is not None:
            for side in sides:
                if side in self.profile.hands:
                    groups.append(self.profile.hands[side].group)
        return tuple(groups)

    def _target_sides(self, side: ArmSide | None) -> list[ArmSide]:
        if side is not None:
            return [side] if side in self._arm_mappers else []
        return list(self._arm_mappers.keys())

    def _ensure_trace_id(self) -> str:
        if not self.stats.trace_id:
            self.stats.trace_id = f"teleop-{uuid.uuid4().hex[:12]}"
        return self.stats.trace_id

    def _record_event(self, level: EventLevel, source: str, message: str) -> None:
        entry = EventEntry(
            timestamp_s=time.time(),
            level=level,
            source=source,
            message=message,
        )
        with self._telemetry_lock:
            self._events.append(entry)

    def start(self) -> None:
        if self.phase == "running":
            return
        self._closed = False
        trace_id = self._ensure_trace_id()
        self.sink.connect()
        epoch = self.sink.acquire_lease(
            mode=self.config.acquire_mode,
            stop_on_takeover=self.config.stop_on_takeover,
        )
        self.stats.lease_epoch = epoch

        active_groups = self._active_groups()
        if active_groups:
            self.sink.start_servo(active_groups, ttl_s=self.config.servo_ttl_s)

        if self._arm_input is not None:
            self._arm_input.start()
        if self._hand_input is not None:
            self._hand_input.start()
        for trigger in self._triggers:
            trigger.start()

        self.phase = "running"
        self._record_event(
            "INFO",
            "session",
            f"Running profile={self.profile.name} lease={epoch} trace={trace_id}",
        )
        logger.info(
            "TeleopSession running (profile=%s lease_epoch=%d trace_id=%s arms=%s hands_clutched=%s triggers=%s)",
            self.profile.name,
            self.stats.lease_epoch,
            trace_id,
            self.arm_states,
            self._hands_clutched,
            [t.name for t in self._triggers],
        )

        if self.config.recording.enabled:
            self.start_episode(run_id=self.config.recording.run_id)

    def _write_sidecar_trigger(self, event: TriggerEvent) -> None:
        if self.sidecar is not None and not self.sidecar.closed:
            self.sidecar.write_trigger(event)

    def _engage_clutch(self, event: TriggerEvent) -> None:
        sides = self._target_sides(event.side)
        if event.side is None:
            self._global_pedal_clutched = True
            if not self._hands_independent:
                self._hand_only_disengaged = False
        for side in sides:
            self._clutch_override[side] = True
            mapper = self._arm_mappers[side]
            if mapper.state != "engaged":
                mapper.begin_align()
        if self.recording_active:
            self.sink.mark_recording(
                "clutch_engage",
                {"source": event.source, "side": event.side},
            )

    def _release_clutch(self, event: TriggerEvent) -> None:
        sides = self._target_sides(event.side)
        for side in sides:
            self._clutch_override[side] = False
            self.grip_released[side] = False
            self._arm_mappers[side].set_clutched()
        if event.side is None:
            self._global_pedal_clutched = False
            if not self._hands_independent:
                self._hand_only_disengaged = True
        else:
            self._global_pedal_clutched = any(self._clutch_override.values())

        include_hands = not self._hands_independent
        stop_groups = self._groups_for_sides(
            None if event.side is None else (event.side,),
            include_hands=include_hands,
        )
        if stop_groups or include_hands:
            self.sink.stop("controlled_stop", groups=stop_groups or None)
        if include_hands:
            self._reset_hand_retargeters(None if event.side is None else (event.side,))

        if self.recording_active:
            self.sink.mark_recording(
                "clutch_release",
                {"source": event.source, "side": event.side},
            )

    def _handle_trigger(self, event: TriggerEvent) -> bool:
        """Process a single TriggerEvent. Returns False if the session stopped."""
        kind = event.kind

        if kind == "episode_start" or (
            kind == "record_toggle" and not self.recording_active
        ):
            if not self.recording_active:
                payload = event.payload
                run_id = payload.get("run_id")
                extra_tags = payload.get("tags")
                extra_metadata = payload.get("metadata")
                self.start_episode(
                    run_id=str(run_id) if run_id is not None else None,
                    extra_tags=extra_tags if isinstance(extra_tags, Mapping) else None,
                    extra_metadata=(
                        extra_metadata if isinstance(extra_metadata, Mapping) else None
                    ),
                )
            self._write_sidecar_trigger(event)
            return True

        self._write_sidecar_trigger(event)

        if kind == "clutch_hold":
            self._engage_clutch(event)
        elif kind == "clutch_release":
            self._release_clutch(event)
        elif kind == "clutch_toggle":
            sides = self._target_sides(event.side)
            if sides:
                engaged = any(
                    self._clutch_override[s]
                    or self._arm_mappers[s].state in ("aligning", "engaged")
                    for s in sides
                )
            else:
                engaged = self.pedal_clutched
            if engaged:
                self._release_clutch(event)
            else:
                self._engage_clutch(event)
        elif kind in ("left_clutch_toggle", "right_clutch_toggle"):
            side: ArmSide = "left" if kind == "left_clutch_toggle" else "right"
            side_event = TriggerEvent(
                kind="clutch_toggle",
                stamp_s=event.stamp_s,
                side=side,
                source=event.source,
                payload=event.payload,
            )
            sides = self._target_sides(side)
            if sides:
                engaged = any(
                    self._clutch_override[s]
                    or self._arm_mappers[s].state in ("aligning", "engaged")
                    for s in sides
                )
                if engaged:
                    self._release_clutch(side_event)
                else:
                    self._engage_clutch(side_event)
        elif kind == "hand_clutch_toggle":
            self._hands_independent = True
            if self._hands_clutched:
                self._hands_clutched = False
                self._hand_only_disengaged = False
                if self.recording_active:
                    self.sink.mark_recording(
                        "hand_clutch_engage",
                        {"source": event.source, "side": event.side},
                    )
            else:
                self._hands_clutched = True
                self._hand_only_disengaged = True
                hand_groups = self._active_hand_groups()
                if hand_groups:
                    self.sink.stop("controlled_stop", groups=hand_groups)
                self._reset_hand_retargeters()
                if self.recording_active:
                    self.sink.mark_recording(
                        "hand_clutch_release",
                        {"source": event.source, "side": event.side},
                    )
        elif kind == "record_toggle":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                self.stop_episode(
                    outcome="success",
                    outcome_reason=str(reason) if reason is not None else None,
                )
        elif kind == "takeover":
            epoch = self.sink.acquire_lease(
                mode="takeover",
                stop_on_takeover=True,
            )
            self.stats.lease_epoch = epoch
            self.stats.takeovers += 1
            active_groups = self._active_groups()
            if active_groups:
                self.sink.start_servo(active_groups, ttl_s=self.config.servo_ttl_s)
            for mapper in self._arm_mappers.values():
                if mapper.state == "engaged":
                    mapper.begin_align()
            if self.recording_active:
                self.sink.mark_recording(
                    "takeover",
                    {"source": event.source, "lease_epoch": epoch},
                )
        elif kind == "episode_success":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                self.stop_episode(
                    outcome="success",
                    outcome_reason=str(reason) if reason is not None else None,
                )
        elif kind == "episode_discard":
            if self.recording_active:
                reason = event.payload.get("outcome_reason")
                self.stop_episode(
                    outcome="discard",
                    outcome_reason=(
                        str(reason) if reason is not None else "operator_discard"
                    ),
                )
        elif kind == "mode_next":
            if self.recording_active:
                self.sink.mark_recording(
                    "mode_next",
                    {"source": event.source, "payload": dict(event.payload)},
                )
        elif kind == "stop":
            for side, mapper in self._arm_mappers.items():
                mapper.set_clutched()
                self._clutch_override[side] = False
            self._global_pedal_clutched = False
            self._hands_clutched = True
            self._hand_only_disengaged = True
            self._reset_hand_retargeters()
            self.sink.stop("controlled_stop", groups=self._active_groups() or None)
            self.phase = "stopped"
            self._record_event(
                "INFO", event.source or "trigger", "Trigger stop: stopping session"
            )
            logger.info(
                "Trigger %s (source=%s): stopping session",
                kind,
                event.source,
            )
            return False

        side_suffix = f" side={event.side}" if event.side is not None else ""
        self._record_event(
            "INFO",
            event.source or "trigger",
            f"{kind}{side_suffix} -> arms={self.arm_states} hands={'HOLD' if self._hands_clutched else 'LIVE'}",
        )
        logger.info(
            "Trigger %s (source=%s side=%s) -> arms=%s hands_clutched=%s recording=%s",
            kind,
            event.source,
            event.side,
            self.arm_states,
            self._hands_clutched,
            self.recording_active,
        )
        return True

    def _reset_hand_retargeters(self, sides: Sequence[ArmSide] | None = None) -> None:
        seen_ids: set[int] = set()
        targets: list[HandRetargeter] = []
        if sides is None:
            if self._explicit_hand_retargeter is not None:
                targets.append(self._explicit_hand_retargeter)
            targets.extend(self._explicit_hand_retargeters.values())
            targets.extend(self._hand_retargeters.values())
        else:
            side_set = set(sides)
            for side in side_set:
                explicit = self._explicit_hand_retargeters.get(side)
                if explicit is not None:
                    targets.append(explicit)
            for (cached_side, _), retargeter in self._hand_retargeters.items():
                if cached_side in side_set:
                    targets.append(retargeter)
            if self._explicit_hand_retargeter is not None and (
                not self.profile.hands or set(self.profile.hands).issubset(side_set)
            ):
                targets.append(self._explicit_hand_retargeter)

        for retargeter in targets:
            obj_id = id(retargeter)
            if obj_id in seen_ids:
                continue
            seen_ids.add(obj_id)
            reset_fn = getattr(retargeter, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def _hand_retargeter_config_for_side(self, side: ArmSide) -> dict[str, Any]:
        merged = dict(self.config.hand_retargeter_config)
        side_cfg = self.config.hand_retargeter_side_configs.get(side)
        if side_cfg:
            merged.update(side_cfg)
        return merged

    def _resolved_hand_retargeter_name(self, side: ArmSide) -> str:
        explicit_side = self._explicit_hand_retargeters.get(side)
        if explicit_side is not None:
            return explicit_side.name
        if self._explicit_hand_retargeter is not None:
            return self._explicit_hand_retargeter.name
        cached = [
            ret.name
            for (cached_side, _), ret in self._hand_retargeters.items()
            if cached_side == side
        ]
        if cached:
            return cached[-1]
        return self.config.hand_retargeter_overrides.get(
            side, self.config.hand_retargeter
        )

    def _hand_retargeter_metadata(self) -> dict[str, Any]:
        sides_meta: dict[str, str] = {
            side: self._resolved_hand_retargeter_name(side)
            for side in self.profile.hands
        }
        meta: dict[str, Any] = {
            "default": self.config.hand_retargeter,
            "sides": sides_meta,
        }
        if self.config.hand_retargeter_config:
            meta["config"] = dict(self.config.hand_retargeter_config)
        if self.config.hand_retargeter_side_configs:
            meta["side_configs"] = {
                side: dict(cfg)
                for side, cfg in self.config.hand_retargeter_side_configs.items()
                if cfg
            }
        return meta

    def _get_hand_retargeter(
        self,
        side: ArmSide,
        sample: HandInputFrame,
        hand_prof: HandGroupProfile,
    ) -> HandRetargeter:
        explicit_side = self._explicit_hand_retargeters.get(side)
        if explicit_side is not None:
            return explicit_side
        if self._explicit_hand_retargeter is not None:
            return self._explicit_hand_retargeter
        key = (side, type(sample))
        retargeter = self._hand_retargeters.get(key)
        if retargeter is None:
            retargeter_name = self.config.hand_retargeter_overrides.get(
                side, self.config.hand_retargeter
            )
            retargeter_cfg = self._hand_retargeter_config_for_side(side)
            retargeter = resolve_hand_retargeter(
                retargeter_name,
                sample,
                hand_prof,
                config=retargeter_cfg or None,
            )
            self._hand_retargeters[key] = retargeter
        return retargeter

    def step(self, now_s: float | None = None) -> TeleopCommand | None:
        if self.phase != "running":
            return None

        step_t0 = time.perf_counter()
        try:
            tick_s = time.monotonic() if now_s is None else float(now_s)
            self.stats.ticks += 1

            for trigger in self._triggers:
                for event in trigger.poll(tick_s):
                    if not self._handle_trigger(event):
                        return None

            arm_targets: dict[str, Pose] = {}
            arm_joint_targets: dict[str, tuple[float, ...]] = {}
            hand_targets: dict[str, tuple[float, ...]] = {}

            if self._arm_input is not None:
                arm_samples = self._arm_input.poll(tick_s)
                if self.sidecar is not None and not self.sidecar.closed:
                    for sample in arm_samples.values():
                        self.sidecar.write_arm(sample)

                groups_to_stop: list[str] = []
                disengaged_sides: list[ArmSide] = []
                for side, arm_prof in self.profile.arms.items():
                    mapper = self._arm_mappers[side]
                    sample = arm_samples.get(side)
                    if sample is None:
                        continue

                    if self._clutch_override[side]:
                        if mapper.state == "clutched":
                            mapper.begin_align()
                    elif self.config.require_grip:
                        if sample.gripped:
                            if mapper.state == "clutched" and self.grip_released[side]:
                                mapper.begin_align()
                        else:
                            self.grip_released[side] = True
                            if mapper.state in ("aligning", "engaged", "paused"):
                                was_active = mapper.state in ("aligning", "engaged")
                                mapper.set_clutched()
                                if was_active:
                                    groups_to_stop.append(arm_prof.group)
                                    disengaged_sides.append(side)
                    else:
                        if mapper.state == "clutched" and self.grip_released[side]:
                            mapper.begin_align()

                if groups_to_stop:
                    self.sink.stop("controlled_stop", groups=groups_to_stop)
                if disengaged_sides and not self._hands_independent:
                    self._reset_hand_retargeters(disengaged_sides)

                any_aligning = any(
                    self._arm_mappers[side].state == "aligning"
                    for side in self.profile.arms
                )
                snapshot = (
                    self.sink.observe(self.profile.arm_groups(), ())
                    if any_aligning
                    else None
                )

                paused_groups: list[str] = []
                paused_sides: list[ArmSide] = []
                for side, arm_prof in self.profile.arms.items():
                    mapper = self._arm_mappers[side]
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
                        pose_sample = (
                            sample if isinstance(sample, ArmInputSample) else None
                        )
                        robot_pose = (
                            snapshot.arm_poses.get(arm_prof.group)
                            if snapshot is not None
                            else None
                        )
                        target_pose = mapper.step(pose_sample, robot_pose, tick_s)
                        if target_pose is not None:
                            arm_targets[arm_prof.group] = target_pose

                    if prev_state != "engaged" and mapper.state == "engaged":
                        self._record_event(
                            "INFO",
                            f"arm.{side}",
                            f"Arm {side} ({arm_prof.group}) engaged",
                        )
                        logger.info(
                            "Arm %s (%s) engaged",
                            side,
                            arm_prof.group,
                        )
                    if (
                        prev_state in ("aligning", "engaged")
                        and mapper.state == "paused"
                    ):
                        self._record_event(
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

                if paused_groups:
                    self.sink.stop("controlled_stop", groups=paused_groups)
                if paused_sides and not self._hands_independent:
                    self._reset_hand_retargeters(paused_sides)

            if self._hand_input is not None:
                hand_samples = self._hand_input.poll(tick_s)
                if self.sidecar is not None and not self.sidecar.closed:
                    for sample in hand_samples.values():
                        self.sidecar.write_hand(sample)

                active_hands: dict[ArmSide, bool] = {
                    side: False for side in self.profile.hands
                }
                if not self._hands_clutched:
                    any_arm_engaged = any(
                        m.state == "engaged" for m in self._arm_mappers.values()
                    )
                    for side, sample in hand_samples.items():
                        hand_prof = self.profile.hands.get(side)
                        if hand_prof is None:
                            continue
                        if self._hands_independent:
                            side_active = True
                        elif self._arm_input is None:
                            side_active = not self._hand_only_disengaged
                        elif side in self._arm_mappers:
                            side_active = self._arm_mappers[side].state == "engaged"
                        else:
                            side_active = any_arm_engaged
                        if not side_active:
                            continue
                        active_hands[side] = True
                        retargeter = self._get_hand_retargeter(side, sample, hand_prof)
                        positions = retargeter.retarget(sample, hand_prof)
                        if positions is not None:
                            hand_targets[hand_prof.group] = positions
                            with self._telemetry_lock:
                                self._hand_last_positions[side] = positions
                        else:
                            with self._telemetry_lock:
                                self._hand_retarget_drops[side] = (
                                    self._hand_retarget_drops.get(side, 0) + 1
                                )
                with self._telemetry_lock:
                    self._hand_active = active_hands

            cmd = TeleopCommand(
                arm_poses=arm_targets,
                arm_joints=arm_joint_targets,
                hand_joints=hand_targets,
                ttl_s=self.config.servo_ttl_s,
                max_linear_step_m=self.config.max_linear_step_m,
                max_angular_step_rad=self.config.max_angular_step_rad,
                max_joint_step_rad=self.config.max_joint_step_rad,
            )
            if not cmd.is_empty():
                self.sink.send_servo(cmd)
                self.stats.commands_sent += 1
                return cmd
            return None
        finally:
            step_ms = (time.perf_counter() - step_t0) * 1000.0
            now_mono = time.monotonic()
            with self._telemetry_lock:
                self._step_ms_sum += step_ms
                self._step_ms_count += 1
                if step_ms > self._step_ms_max:
                    self._step_ms_max = step_ms
                self._step_stamps.append(now_mono)

    def snapshot(self) -> SessionSnapshot:
        """Return an immutable thread-safe observability snapshot for dashboards/logs."""
        arm_diag_fn = getattr(self._arm_input, "diagnostics", None)
        arm_diag: Mapping[ArmSide, InputHealth] = (
            arm_diag_fn() if callable(arm_diag_fn) else {}
        )
        hand_diag_fn = getattr(self._hand_input, "diagnostics", None)
        hand_diag: Mapping[ArmSide, InputHealth] = (
            hand_diag_fn() if callable(hand_diag_fn) else {}
        )
        servo_stats_fn = getattr(self.sink, "servo_stats", None)
        servo_telemetry: ServoTelemetry | None = (
            servo_stats_fn() if callable(servo_stats_fn) else None
        )

        now_mono = time.monotonic()
        with self._telemetry_lock:
            step_count = self._step_ms_count
            step_ms_avg = self._step_ms_sum / step_count if step_count > 0 else 0.0
            step_ms_max = self._step_ms_max
            overrun_count = self._overrun_count
            stamps = tuple(self._step_stamps)
            events = tuple(self._events)
            rec_started = self._recording_started_monotonic_s
            hand_last_positions = dict(self._hand_last_positions)
            hand_retarget_drops = dict(self._hand_retarget_drops)
            hand_active = dict(self._hand_active)

        actual_hz = 0.0
        if len(stamps) >= 2:
            span = stamps[-1] - stamps[0]
            if span > 0.0:
                actual_hz = (len(stamps) - 1) / span

        loop_telemetry = LoopTelemetry(
            rate_hz=float(self.config.rate_hz),
            actual_hz=actual_hz,
            ticks=self.stats.ticks,
            commands_sent=self.stats.commands_sent,
            step_ms_avg=step_ms_avg,
            step_ms_max=step_ms_max,
            overrun_count=overrun_count,
        )

        arms: dict[ArmSide, ArmTelemetry] = {}
        for side, arm_prof in self.profile.arms.items():
            mapper = self._arm_mappers[side]
            if isinstance(mapper, JointArmMapper):
                arms[side] = ArmTelemetry(
                    side=side,
                    state=mapper.state,
                    control_space=arm_prof.control_space,
                    mapping_mode=mapper.config.mode,
                    align_error_rad=mapper.last_align_error_rad,
                    max_delta_rad=mapper.last_delta_max_rad,
                    clamped_limits=mapper.clamped_limits,
                    slew_clamped=mapper.slew_clamped,
                    delta_clamped=mapper.delta_clamped,
                    target_joints=mapper.last_target_positions,
                    input_health=arm_diag.get(side),
                )
            else:
                arms[side] = ArmTelemetry(
                    side=side,
                    state=mapper.state,
                    control_space=arm_prof.control_space,
                    mapping_mode="incremental",
                    align_error_rad=mapper.last_align_error_rad,
                    max_delta_rad=mapper.last_delta_rot_rad,
                    clamped_limits=False,
                    slew_clamped=False,
                    delta_clamped=False,
                    target_joints=(),
                    input_health=arm_diag.get(side),
                )

        hands: dict[ArmSide, HandTelemetry] = {}
        for side, hand_prof in self.profile.hands.items():
            last_q = hand_last_positions.get(side)
            min_rad = min(last_q) if last_q else None
            max_rad = max(last_q) if last_q else None
            hands[side] = HandTelemetry(
                side=side,
                clutched=self._hands_clutched,
                active=bool(hand_active.get(side, False) and not self._hands_clutched),
                retargeter=self._resolved_hand_retargeter_name(side),
                dof=len(hand_prof.canonical_joints),
                min_rad=min_rad,
                max_rad=max_rad,
                retarget_drops=hand_retarget_drops.get(side, 0),
                input_health=hand_diag.get(side),
            )

        recording_elapsed_s: float | None = None
        if self.recording_active and rec_started is not None:
            recording_elapsed_s = max(0.0, now_mono - rec_started)

        return SessionSnapshot(
            profile=self.profile.name,
            target=self.config.target,
            phase=self.phase,
            trace_id=self.stats.trace_id,
            lease_epoch=self.stats.lease_epoch,
            recording_active=self.recording_active,
            recording_run_id=self.active_run_id,
            recording_elapsed_s=recording_elapsed_s,
            episodes_started=self.stats.episodes_started,
            episodes_completed=self.stats.episodes_completed,
            episodes_discarded=self.stats.episodes_discarded,
            hands_clutched=self._hands_clutched,
            hands_independent=self._hands_independent,
            loop=loop_telemetry,
            arms=arms,
            hands=hands,
            servo=servo_telemetry,
            events=events,
        )

    def run(
        self,
        *,
        duration_s: float | None = None,
        max_ticks: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> SessionStats:
        period_s = 1.0 / self.config.rate_hz
        trace_id = self._ensure_trace_id()
        with _trace_scope_cm(trace_id):
            try:
                self.start()
                start_s = clock_fn()
                next_tick_s = start_s
                while self.phase == "running":
                    if max_ticks is not None and self.stats.ticks >= max_ticks:
                        break
                    now_s = clock_fn()
                    if duration_s is not None and (now_s - start_s) >= duration_s:
                        break

                    self.step(now_s)

                    if self.phase != "running":
                        break
                    if max_ticks is not None and self.stats.ticks >= max_ticks:
                        break

                    next_tick_s += period_s
                    after_s = clock_fn()
                    if duration_s is not None and (after_s - start_s) >= duration_s:
                        break

                    remaining = next_tick_s - after_s
                    if remaining > 0.0:
                        if duration_s is not None:
                            remaining = min(
                                remaining,
                                max(0.0, (start_s + duration_s) - after_s),
                            )
                        if remaining > 0.0:
                            sleep_fn(remaining)
                    else:
                        if remaining < 0.0:
                            with self._telemetry_lock:
                                self._overrun_count += 1
                        next_tick_s = after_s
            except KeyboardInterrupt:
                pass
            finally:
                self.close()
        return self.stats

    def start_episode(
        self,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.recording_active:
            raise RuntimeError("Recording episode is already active")

        self._reset_hand_retargeters()
        tags: dict[str, str] = {
            **self.config.recording.tags,
            **(dict(extra_tags) if extra_tags is not None else {}),
        }
        input_devices: dict[str, Any] = {
            "arm": self._arm_input.name if self._arm_input is not None else None,
            "hand": self._hand_input.name if self._hand_input is not None else None,
            "triggers": [trigger.name for trigger in self._triggers],
        }
        metadata: dict[str, Any] = {
            **self.config.recording.metadata,
            **(dict(extra_metadata) if extra_metadata is not None else {}),
            "profile": self.profile.name,
            "trace_id": self._ensure_trace_id(),
            "input_devices": input_devices,
            "hand_retargeters": self._hand_retargeter_metadata(),
        }

        res = self.sink.start_recording(
            run_id=run_id,
            collection_mode=self.config.recording.collection_mode,
            tags=tags,
            metadata=metadata,
        )
        effective_run_id = str(
            res.get("run_id") or run_id or f"episode_{self.stats.episodes_started + 1}"
        )

        self.recording_active = True
        self.active_run_id = effective_run_id
        with self._telemetry_lock:
            self._recording_started_monotonic_s = time.monotonic()
        self.stats.episodes_started += 1
        self._record_event("INFO", "recorder", f"Episode started: {effective_run_id}")

        self.sink.mark_recording(
            "episode_start",
            {
                "collection_mode": self.config.recording.collection_mode,
                "run_id": effective_run_id,
            },
        )

        if self.config.recording.sidecar_dir is not None:
            if self.sidecar is not None:
                self.sidecar.close()
            sidecar_path = (
                Path(self.config.recording.sidecar_dir) / f"{effective_run_id}.jsonl"
            )
            self.sidecar = JsonlInputSidecar(
                sidecar_path,
                run_id=effective_run_id,
                metadata=metadata,
            )

        return res

    def stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.recording_active:
            return None

        run_id = self.active_run_id
        sidecar = self.sidecar
        sidecar_path = str(sidecar.path) if sidecar is not None else None

        mark_payload: dict[str, Any] = {"outcome": outcome}
        if outcome_reason is not None:
            mark_payload["outcome_reason"] = outcome_reason
        if run_id is not None:
            mark_payload["run_id"] = run_id

        res: dict[str, Any]
        try:
            try:
                self.sink.mark_recording("episode_end", mark_payload)
            finally:
                self._reset_hand_retargeters()
                self.sidecar = None
                if sidecar is not None:
                    sidecar.close()

            res = self.sink.stop_recording(
                outcome=outcome,
                outcome_reason=outcome_reason,
                metadata_update={"hand_retargeters": self._hand_retargeter_metadata()},
            )
        finally:
            self.recording_active = False
            self.active_run_id = None
            with self._telemetry_lock:
                self._recording_started_monotonic_s = None

        summary: dict[str, Any] = dict(res)
        if run_id is not None:
            summary.setdefault("run_id", run_id)
        summary["outcome"] = outcome
        if outcome_reason is not None:
            summary["outcome_reason"] = outcome_reason
        if sidecar_path is not None:
            summary["sidecar_path"] = sidecar_path
        self.stats.recording_runs.append(summary)

        if outcome == "discard":
            self.stats.episodes_discarded += 1
        elif outcome in ("success", "fail"):
            self.stats.episodes_completed += 1

        ev_level: EventLevel = (
            "WARN" if outcome in ("discard", "fail", "aborted") else "INFO"
        )
        self._record_event(
            ev_level,
            "recorder",
            f"Episode stopped ({outcome}): {run_id or 'unknown'}",
        )

        return res

    def close(self) -> None:
        if self._closed:
            self.phase = "stopped"
            return
        self._closed = True

        if self.recording_active:
            try:
                self.stop_episode(
                    outcome="aborted",
                    outcome_reason="session_closed",
                )
            except Exception:
                self.recording_active = False
                self.active_run_id = None

        if self.sidecar is not None:
            try:
                self.sidecar.close()
            except Exception:
                pass
            self.sidecar = None

        for side, mapper in self._arm_mappers.items():
            mapper.set_clutched()
            self._clutch_override[side] = False
        self._global_pedal_clutched = False
        self._hands_clutched = True
        self._hand_only_disengaged = True

        for adapter in (self._arm_input, self._hand_input, *self._triggers):
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass

        try:
            self.sink.close()
        finally:
            self.phase = "stopped"
            with self._telemetry_lock:
                self._recording_started_monotonic_s = None
                self._hand_active = {side: False for side in self.profile.hands}
            self._record_event("INFO", "session", "Session closed")
