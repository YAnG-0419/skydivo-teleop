from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stator.core.acquisition import AcquisitionServiceInfo
from stator.core.control import (
    JointVector,
    LeaseInfo,
    ServoCommand,
    ToolCallResult,
    ToolSpec,
)
from stator.core.embodiment import (
    PROTOCOL_REVISION,
    CommandCapability,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.geometry import Stamp
from stator.core.state import JointGroupSample, StateSnapshot
from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_SHARPA_PROFILE,
    FRANKA_WUJI_PROFILE,
    LINKER_G20_UNPREFIXED_JOINTS,
    MANUS_25_KEYPOINT_NAMES,
    PROFILES,
    SHARPA_UNPREFIXED_JOINTS,
    UR6_JOINT_PROFILE,
    WUJI_UNPREFIXED_JOINTS,
    AcquireMode,
    ArmControlSpace,
    ArmGroupProfile,
    ArmJointSample,
    ArmSide,
    EmbodimentProfile,
    EpisodeOutcome,
    HandGroupProfile,
    HandInputFrame,
    HandInputSample,
    HumanHandFrame,
    JointArmMappingConfig,
    OneEuroConfig,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    get_profile,
    register_profile,
)
from stator_teleop.mapping import (
    DirectJointHandRetargeter,
    HandRetargeter,
    JointArmMapper,
    SharpaDirectRetargeter,
    get_hand_retargeter,
    list_hand_retargeters,
    register_hand_retargeter,
    resolve_hand_retargeter,
)
from stator_teleop.session import TeleopSession
from stator_teleop.sink import JsonlInputSidecar, StatorControlSink

cli_main_module = importlib.import_module("stator_teleop.cli.main")


class _FakeToolClient:
    def __init__(self, tools: Sequence[ToolSpec] = ()) -> None:
        self._tools = tuple(tools)

    def list(self) -> tuple[ToolSpec, ...]:
        return self._tools

    def call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ToolCallResult:
        return ToolCallResult(
            operation_id="op-tool",
            status="succeeded",
            result={"tool": name, **dict(arguments or {}), **kwargs},
        )


class _FakeAcquisitionClient:
    def get_service_info(self) -> AcquisitionServiceInfo:
        return AcquisitionServiceInfo(
            collection_modes=("teleop",),
            embodiment_ready=True,
        )


class _FakeServo:
    def __init__(self) -> None:
        self.sent: list[ServoCommand] = []
        self.closed = False

    def __enter__(self) -> _FakeServo:
        return self

    def send(self, command: ServoCommand) -> None:
        self.sent.append(command)

    def close(self, *, cancel: bool = False) -> None:
        del cancel
        self.closed = True


class _FakeRobotClient:
    def __init__(
        self,
        *,
        spec: EmbodimentSpec,
        tools: Sequence[ToolSpec] = (),
        snapshot: StateSnapshot | None = None,
    ) -> None:
        self.spec = spec
        self.tools = _FakeToolClient(tools)
        self.acquisition = _FakeAcquisitionClient()
        self._snapshot = snapshot
        self.servo_sessions: list[_FakeServo] = []
        self.lease: LeaseInfo | None = None

    def __call__(self, **_kwargs: Any) -> _FakeRobotClient:
        return self

    def describe(self) -> EmbodimentSpec:
        return self.spec

    def observe(
        self,
        groups: Sequence[str] | None = None,
        *,
        include_image_manifest: bool = True,
    ) -> StateSnapshot:
        assert self._snapshot is not None
        return self._snapshot

    def servo_session(
        self,
        groups: Sequence[str],
        *,
        ttl_s: float = 0.1,
        stop_on_exit: bool = True,
        reply_timeout_s: float | None = None,
    ) -> _FakeServo:
        del groups, ttl_s, stop_on_exit, reply_timeout_s
        sess = _FakeServo()
        self.servo_sessions.append(sess)
        return sess

    def release_lease(self, *, resource: str = "body") -> None:
        del resource
        self.lease = None

    def close(self) -> None:
        pass


class _JointCapableFakeSink:
    def __init__(
        self,
        arm_joints: dict[str, tuple[float, ...]] | None = None,
        capabilities_report: dict[str, Any] | None = None,
    ) -> None:
        self.arm_joints = dict(arm_joints or {})
        self._capabilities_report = dict(
            capabilities_report or {"ok": True, "issues": []}
        )
        self.observe_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.sent_commands: list[TeleopCommand] = []
        self.closed = False

    def __enter__(self) -> _JointCapableFakeSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def connect(self) -> None:
        pass

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        return {
            **self._capabilities_report,
            "checked_arm_groups": list(arm_groups),
            "checked_hand_groups": list(hand_groups),
            "checked_arm_spaces": dict(arm_spaces) if arm_spaces is not None else None,
        }

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource, mode, stop_on_takeover
        return 1

    def release_lease(self, *, resource: str = "body") -> None:
        del resource

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        self.observe_calls.append((tuple(arm_groups), tuple(hand_groups)))
        return RobotStateSnapshot(
            arm_poses={},
            hand_positions={},
            stamp_s=1.0,
            arm_joints={
                g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
            },
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        pass

    def send_servo(self, command: TeleopCommand) -> None:
        self.sent_commands.append(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        pass

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del collection_mode, tags, metadata, traceparent, _extra
        return {"run_id": run_id or "run_1", "status": "recording"}

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del kind, payload, expected_run_id
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del outcome_reason, tags_update, metadata_update, expected_run_id, _extra
        return {"status": "stopped", "outcome": outcome}

    def close(self, *, cancel: bool = False) -> None:
        del cancel
        self.closed = True


def _make_valid_human_hand(
    side: ArmSide = "left",
    *,
    stamp_s: float = 1.0,
    with_orientations: bool = True,
) -> HumanHandFrame:
    positions = np.arange(25 * 3, dtype=np.float64).reshape(25, 3) * 0.001
    orientations = (
        np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (25, 1))
        if with_orientations
        else None
    )
    return HumanHandFrame(
        side=side,
        positions=positions,
        stamp_s=stamp_s,
        orientations_xyzw=orientations,
    )


def test_manus_schema_and_human_hand_frame_validation_and_immutability() -> None:
    assert len(MANUS_25_KEYPOINT_NAMES) == 25
    assert MANUS_25_KEYPOINT_NAMES[0] == "wrist"
    assert MANUS_25_KEYPOINT_NAMES[4] == "thumb_tip"
    assert MANUS_25_KEYPOINT_NAMES[-1] == "pinky_tip"

    src_pos = np.zeros((25, 3), dtype=np.float32)
    src_ori = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (25, 1))
    frame = HumanHandFrame(
        side="right",
        positions=src_pos,
        stamp_s=10.5,
        orientations_xyzw=src_ori,
    )
    assert frame.is_valid()
    assert frame.positions.dtype == np.float64
    assert frame.positions.flags.writeable is False
    assert frame.orientations_xyzw is not None
    assert frame.orientations_xyzw.dtype == np.float64
    assert frame.orientations_xyzw.flags.writeable is False

    # Mutating caller buffer must not affect the frozen frame.
    src_pos[0, 0] = 99.0
    assert frame.positions[0, 0] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="read-only"):
        frame.positions[0, 0] = 1.0

    # Invalid shapes / NaN / mismatched names.
    bad_shape = HumanHandFrame("left", np.zeros((24, 3)), stamp_s=1.0)
    assert not bad_shape.is_valid()

    nan_pos = np.zeros((25, 3))
    nan_pos[3, 1] = float("nan")
    assert not HumanHandFrame("left", nan_pos, stamp_s=1.0).is_valid()

    bad_ori = HumanHandFrame(
        "left",
        np.zeros((25, 3)),
        stamp_s=1.0,
        orientations_xyzw=np.zeros((25, 3)),
    )
    assert not bad_ori.is_valid()

    nan_ori = np.zeros((25, 4))
    nan_ori[0, 3] = float("inf")
    assert not HumanHandFrame(
        "left", np.zeros((25, 3)), stamp_s=1.0, orientations_xyzw=nan_ori
    ).is_valid()

    # ArmJointSample validation.
    assert ArmJointSample("left", (0.1, 0.2), True, 1.0).is_valid()
    assert not ArmJointSample("left", (), True, 1.0).is_valid()
    assert not ArmJointSample("left", (0.1, float("nan")), True, 1.0).is_valid()
    assert not ArmJointSample(
        "left", (0.1, 0.2), True, 1.0, joint_names=("j1",)
    ).is_valid()


def test_v02_profiles_and_register_profile() -> None:
    assert get_profile("franka-sharpa") is FRANKA_SHARPA_PROFILE
    assert get_profile("franka-wuji") is FRANKA_WUJI_PROFILE
    assert get_profile("franka-lsharpa-rg20") is FRANKA_LSHARPA_RG20_PROFILE
    assert get_profile("ur6-joint") is UR6_JOINT_PROFILE

    assert FRANKA_SHARPA_PROFILE.arms["left"].control_space == "joint"
    assert len(FRANKA_SHARPA_PROFILE.arms["left"].joint_names) == 7
    assert FRANKA_SHARPA_PROFILE.arms["left"].joint_names[0] == "left_fr3v2_joint1"
    assert len(FRANKA_SHARPA_PROFILE.hands["right"].canonical_joints) == 22

    assert len(WUJI_UNPREFIXED_JOINTS) == 20
    assert FRANKA_WUJI_PROFILE.hands["left"].hand_model == "wuji"
    assert FRANKA_WUJI_PROFILE.hands["left"].unit == "rad"
    assert FRANKA_WUJI_PROFILE.hands["left"].canonical_joints[0] == "l_thumb_cmc_flex"
    assert FRANKA_WUJI_PROFILE.hands["right"].canonical_joints[-1] == "r_pinky_dip"

    assert len(LINKER_G20_UNPREFIXED_JOINTS) == 16
    assert FRANKA_LSHARPA_RG20_PROFILE.hands["left"].hand_model == "sharpa"
    assert FRANKA_LSHARPA_RG20_PROFILE.hands["right"].hand_model == "linker_g20"
    assert FRANKA_LSHARPA_RG20_PROFILE.hands["right"].unit == "normalized"
    assert (
        FRANKA_LSHARPA_RG20_PROFILE.hands["right"].canonical_joints[0]
        == "right_thumb_base"
    )
    assert len(FRANKA_LSHARPA_RG20_PROFILE.hands["right"].joint_limits) == 16
    assert FRANKA_LSHARPA_RG20_PROFILE.hands["right"].joint_limits[0] == (0.0, 1.0)

    assert UR6_JOINT_PROFILE.operator_frame == "robot_root"
    assert UR6_JOINT_PROFILE.arms["left"].base_frame == "robot_root"
    assert UR6_JOINT_PROFILE.arms["left"].tip_frame == "left_tool0"
    assert UR6_JOINT_PROFILE.arms["left"].control_space == "joint"
    assert UR6_JOINT_PROFILE.arms["left"].joint_names == (
        "left_shoulder_pan_joint",
        "left_shoulder_lift_joint",
        "left_elbow_joint",
        "left_wrist_1_joint",
        "left_wrist_2_joint",
        "left_wrist_3_joint",
    )
    assert UR6_JOINT_PROFILE.arms["right"].tip_frame == "right_tool0"
    assert UR6_JOINT_PROFILE.arms["right"].joint_names == (
        "right_shoulder_pan_joint",
        "right_shoulder_lift_joint",
        "right_elbow_joint",
        "right_wrist_1_joint",
        "right_wrist_2_joint",
        "right_wrist_3_joint",
    )
    assert UR6_JOINT_PROFILE.hands == {}

    custom = EmbodimentProfile(
        name="test-custom-joint",
        arms={
            "left": ArmGroupProfile(
                side="left",
                group="left_arm",
                base_frame="base",
                tip_frame="tip",
                control_space="joint",
                joint_names=("j1", "j2"),
            )
        },
        hands={},
    )
    try:
        register_profile(custom)
        assert get_profile("test-custom-joint") is custom
    finally:
        PROFILES.pop("test-custom-joint", None)


def test_joint_arm_mapper_alignment_gate_slew_limits_and_timeout() -> None:
    # 1. Strict alignment gate (slew_rate_rad_s == 0): refuses jump when misaligned.
    strict_cfg = JointArmMappingConfig(
        start_align_tol_rad=0.2,
        slew_rate_rad_s=0.0,
        input_timeout_s=0.2,
        one_euro=OneEuroConfig(min_cutoff=0.0),
    )
    mapper = JointArmMapper(
        strict_cfg,
        dof=3,
        joint_limits=((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
    )
    assert mapper.state == "clutched"
    assert mapper.last_align_error_rad is None

    mapper.begin_align()
    misaligned = ArmJointSample("left", (0.5, 0.0, 0.0), True, stamp_s=1.0)
    assert mapper.step(misaligned, (0.0, 0.0, 0.0), now_s=1.0) is None
    assert mapper.state == "aligning"
    assert mapper.last_align_error_rad == pytest.approx(0.5)

    # Once leader moves within tolerance, engages cleanly.
    aligned = ArmJointSample("left", (0.15, -0.1, 0.05), True, stamp_s=1.05)
    out = mapper.step(aligned, (0.0, 0.0, 0.0), now_s=1.05)
    assert mapper.state == "engaged"
    assert mapper.last_align_error_rad == pytest.approx(0.15)
    assert out == pytest.approx((0.15, -0.1, 0.05))

    # Joint limits clamp in engaged state.
    over_limit = ArmJointSample("left", (1.8, -1.5, 0.2), True, stamp_s=1.10)
    clamped = mapper.step(over_limit, None, now_s=1.10)
    assert clamped == pytest.approx((1.0, -1.0, 0.2))

    # Stale sample pauses mapper.
    assert mapper.step(over_limit, None, now_s=1.50) is None
    assert mapper.state == "paused"

    # 2. Bounded slew mode (slew_rate_rad_s > 0): converges safely without jumping.
    slew_cfg = JointArmMappingConfig(
        start_align_tol_rad=0.1,
        slew_rate_rad_s=2.0,
        input_timeout_s=0.2,
        one_euro=OneEuroConfig(min_cutoff=2.0, beta=0.3, d_cutoff=1.0),
    )
    slew_mapper = JointArmMapper(slew_cfg, dof=2)
    slew_mapper.begin_align()

    # Tick 1: starts at robot_joints with zero jump.
    q1 = slew_mapper.step(
        ArmJointSample("left", (0.5, -0.5), True, stamp_s=2.0),
        (0.0, 0.0),
        now_s=2.0,
    )
    assert slew_mapper.state == "aligning"
    assert q1 == pytest.approx((0.0, 0.0))

    # Tick 2 (dt=0.1): advances by at most 2.0 * 0.1 = 0.2 rad.
    q2 = slew_mapper.step(
        ArmJointSample("left", (0.5, -0.5), True, stamp_s=2.1),
        (0.0, 0.0),
        now_s=2.1,
    )
    assert slew_mapper.state == "aligning"
    assert q2 == pytest.approx((0.2, -0.2))
    assert slew_mapper.last_align_error_rad == pytest.approx(0.3)

    # Tick 3 (dt=0.1): reaches (0.4, -0.4), within 0.1 tol -> engages!
    q3 = slew_mapper.step(
        ArmJointSample("left", (0.5, -0.5), True, stamp_s=2.2),
        (0.2, -0.2),
        now_s=2.2,
    )
    assert slew_mapper.state == "engaged"
    assert q3 == pytest.approx((0.4, -0.4))

    # Tick 4: One-Euro tracks smoothly toward (0.5, -0.5).
    q4 = slew_mapper.step(
        ArmJointSample("left", (0.5, -0.5), True, stamp_s=2.25),
        None,
        now_s=2.25,
    )
    assert q4 is not None
    assert 0.4 < q4[0] <= 0.5
    assert -0.5 <= q4[1] < -0.4


def test_hand_retargeter_registry_and_direct_mappers() -> None:
    assert "sharpa-direct" in list_hand_retargeters()
    assert "direct-joint" in list_hand_retargeters()

    sharpa_prof = FRANKA_SHARPA_PROFILE.hands["left"]
    wuji_prof = FRANKA_WUJI_PROFILE.hands["left"]
    g20_prof = FRANKA_LSHARPA_RG20_PROFILE.hands["right"]

    sharpa_sample = HandInputSample(
        side="left",
        joint_names=tuple(reversed(SHARPA_UNPREFIXED_JOINTS)),
        positions=tuple(reversed([0.01 * i for i in range(22)])),
        stamp_s=1.0,
    )
    ret_sharpa = resolve_hand_retargeter("auto", sharpa_sample, sharpa_prof)
    assert isinstance(ret_sharpa, SharpaDirectRetargeter)
    assert ret_sharpa.retarget(sharpa_sample, sharpa_prof) == pytest.approx(
        tuple(0.01 * i for i in range(22))
    )
    assert ret_sharpa.retarget(_make_valid_human_hand("left"), sharpa_prof) is None

    # DirectJointHandRetargeter handles Wuji unprefixed & clamps Linker G20 [0, 1].
    wuji_sample = HandInputSample(
        side="left",
        joint_names=tuple(reversed(WUJI_UNPREFIXED_JOINTS)),
        positions=tuple(reversed([0.02 * i for i in range(20)])),
        stamp_s=1.0,
    )
    ret_wuji = resolve_hand_retargeter("auto", wuji_sample, wuji_prof)
    assert isinstance(ret_wuji, DirectJointHandRetargeter)
    assert ret_wuji.retarget(wuji_sample, wuji_prof) == pytest.approx(
        tuple(0.02 * i for i in range(20))
    )

    g20_sample = HandInputSample(
        side="right",
        joint_names=LINKER_G20_UNPREFIXED_JOINTS,
        positions=(-0.5, 1.5, *([0.5] * 14)),
        stamp_s=1.0,
    )
    g20_out = get_hand_retargeter("direct-joint").retarget(g20_sample, g20_prof)
    assert g20_out is not None
    assert g20_out[0] == pytest.approx(0.0)
    assert g20_out[1] == pytest.approx(1.0)
    assert g20_out[2] == pytest.approx(0.5)

    # HumanHandFrame auto-resolves to "<hand_model>-skeleton".
    class _FakeWujiSkeletonRetargeter:
        name = "wuji-skeleton"
        supported_models = ("wuji",)

        def retarget(
            self, sample: HandInputFrame, profile: HandGroupProfile
        ) -> tuple[float, ...] | None:
            if not isinstance(sample, HumanHandFrame):
                return None
            return (0.25,) * len(profile.canonical_joints)

        def reset(self) -> None:
            return None

    from stator_teleop.mapping import registry as retarget_registry

    prev_wuji = retarget_registry._HAND_RETARGETERS.get("wuji-skeleton")
    try:
        register_hand_retargeter("wuji-skeleton", _FakeWujiSkeletonRetargeter)
        resolved = resolve_hand_retargeter(
            "auto", _make_valid_human_hand("left"), wuji_prof
        )
        assert isinstance(resolved, HandRetargeter)
        assert resolved.name == "wuji-skeleton"
        out = resolved.retarget(_make_valid_human_hand("left"), wuji_prof)
        assert out == (0.25,) * 20
    finally:
        if prev_wuji is None:
            retarget_registry._HAND_RETARGETERS.pop("wuji-skeleton", None)
        else:
            retarget_registry._HAND_RETARGETERS["wuji-skeleton"] = prev_wuji


def _make_joint_arm_spec(
    *,
    arm_caps: tuple[CommandCapability, ...] = ("servo_joint",),
) -> EmbodimentSpec:
    def _j(prefix: str, names: Sequence[str]) -> tuple[JointSpec, ...]:
        return tuple(JointSpec(name=f"{prefix}{n}", unit="rad") for n in names)

    return EmbodimentSpec(
        station=StationIdentity(
            robot_type="franka_wuji",
            robot_id="franka-01",
        ),
        provenance=SoftwareProvenance(spec_version="3.0", use_sim_time=False),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=_j("left_fr3v2_joint", tuple(str(i) for i in range(1, 8))),
                    allowed_modes=("servo_joint",),
                    base_frame="robot_root",
                    tip_frame="left_fr3v2_link8",
                    supported_spaces=("joint",),
                    capabilities=arm_caps,
                ),
                MotionGroupSpec(
                    name="right_arm",
                    joints=_j("right_fr3v2_joint", tuple(str(i) for i in range(1, 8))),
                    allowed_modes=("servo_joint",),
                    base_frame="robot_root",
                    tip_frame="right_fr3v2_link8",
                    supported_spaces=("joint",),
                    capabilities=arm_caps,
                ),
                MotionGroupSpec(
                    name="left_hand",
                    joints=_j("l_", WUJI_UNPREFIXED_JOINTS),
                    allowed_modes=("servo_joint",),
                    supported_spaces=("joint",),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_hand",
                    joints=_j("r_", WUJI_UNPREFIXED_JOINTS),
                    allowed_modes=("servo_joint",),
                    supported_spaces=("joint",),
                    capabilities=("servo_joint",),
                ),
            ),
            sensors=(),
        ),
        protocol_revision=PROTOCOL_REVISION,
    )


def test_stator_control_sink_dual_space_capabilities_observe_and_send_servo() -> None:
    stamp = Stamp(
        source_ns=2_000_000,
        clock_domain="monotonic",
        server_monotonic_ns=42_500_000_000,
    )
    left_arm_names = FRANKA_WUJI_PROFILE.arms["left"].joint_names
    left_arm_q = {n: 0.1 * i for i, n in enumerate(left_arm_names)}
    snap = StateSnapshot(
        session_id="sess-joint",
        server_monotonic_ns=42_500_000_000,
        groups={
            "left_arm": JointGroupSample(
                group="left_arm",
                stamp=stamp,
                positions=left_arm_q,
                velocities={},
                efforts={},
                units={n: "rad" for n in left_arm_names},
                control_mode="servo_joint",
                holding=False,
                tcp_pose=None,
                joint_order=left_arm_names,
            )
        },
    )

    fake = _FakeRobotClient(
        spec=_make_joint_arm_spec(arm_caps=("servo_joint",)),
        snapshot=snap,
    )
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    # Joint-space capability check succeeds with servo_joint and fails without it.
    caps_ok = sink.check_capabilities(
        ("left_arm", "right_arm"),
        ("left_hand", "right_hand"),
        arm_spaces={"left_arm": "joint", "right_arm": "joint"},
    )
    assert caps_ok["ok"] is True
    assert caps_ok["arms"]["left_arm"]["control_space"] == "joint"
    assert caps_ok["arms"]["left_arm"]["supports_servo_joint"] is True

    # Checking same spec in default cartesian space reports missing servo_pose.
    caps_cart_fail = sink.check_capabilities(
        ("left_arm",),
        ("left_hand",),
    )
    assert caps_cart_fail["ok"] is False
    assert any("servo_pose" in issue for issue in caps_cart_fail["issues"])

    # Missing servo_joint in joint space reports servo_joint issue.
    fake_no_joint = _FakeRobotClient(
        spec=_make_joint_arm_spec(arm_caps=("move_ptp",)),
    )
    sink_no_joint = StatorControlSink(
        target="localhost:50051", client_factory=fake_no_joint
    )
    sink_no_joint.connect()
    caps_joint_fail = sink_no_joint.check_capabilities(
        ("left_arm",),
        (),
        arm_spaces={"left_arm": "joint"},
    )
    assert caps_joint_fail["ok"] is False
    assert any("servo_joint" in issue for issue in caps_joint_fail["issues"])

    # observe() populates arm_joints even when tcp_pose is None.
    obs = sink.observe(("left_arm",), ())
    assert obs.arm_poses == {}
    assert obs.arm_joints["left_arm"] == pytest.approx(tuple(0.1 * i for i in range(7)))

    # send_servo() packs arm_joints + hand_joints into one ServoCommand.
    cmd = TeleopCommand(
        arm_joints={"left_arm": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)},
        hand_joints={"left_hand": (0.05,) * 20},
        ttl_s=0.12,
        max_joint_step_rad=0.2,
    )
    assert not cmd.is_empty()
    assert not TeleopCommand(arm_joints={"left_arm": (0.0,) * 7}).is_empty()

    sink.start_servo(("left_arm", "left_hand"), ttl_s=0.12)
    sink.send_servo(cmd)
    assert len(fake.servo_sessions[0].sent) == 1
    sent: ServoCommand = fake.servo_sessions[0].sent[0]
    assert sent.setpoint is not None
    by_group = {t.group: t for t in sent.setpoint.targets}
    assert set(by_group) == {"left_arm", "left_hand"}
    assert isinstance(by_group["left_arm"].joints, JointVector)
    assert by_group["left_arm"].joints.positions == pytest.approx(
        (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    )
    assert by_group["left_arm"].max_joint_step_rad == pytest.approx(0.2)
    assert isinstance(by_group["left_hand"].joints, JointVector)
    assert len(by_group["left_hand"].joints.positions) == 20


class _FakeJointArmInput:
    name = "fake_gello"

    def __init__(self) -> None:
        self.samples: dict[ArmSide, ArmJointSample] = {}

    def start(self) -> None:
        pass

    def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
        return {
            side: ArmJointSample(
                side=s.side,
                positions=s.positions,
                gripped=s.gripped,
                stamp_s=now_s,
                joint_names=s.joint_names,
            )
            for side, s in self.samples.items()
        }

    def close(self) -> None:
        pass


class _FakeSkeletonHandInput:
    name = "fake_manus"

    def __init__(self) -> None:
        self.samples: dict[ArmSide, HumanHandFrame] = {}

    def start(self) -> None:
        pass

    def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
        return {
            side: HumanHandFrame(
                side=f.side,
                positions=f.positions,
                stamp_s=now_s,
                keypoint_names=f.keypoint_names,
                orientations_xyzw=f.orientations_xyzw,
            )
            for side, f in self.samples.items()
        }

    def close(self) -> None:
        pass


class _ConstantWujiRetargeter:
    name = "const-wuji"
    supported_models = ("wuji",)

    def __init__(self, value: float = 0.3) -> None:
        self._value = value
        self.calls = 0

    def retarget(
        self, sample: HandInputFrame, profile: HandGroupProfile
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HumanHandFrame):
            return None
        self.calls += 1
        return (self._value,) * len(profile.canonical_joints)


def test_session_joint_arm_retargeted_hand_and_sidecar_v02(tmp_path: Path) -> None:
    sidecar_dir = tmp_path / "sidecars"
    robot_q = (0.0, -0.2, 0.0, -1.5, 0.0, 1.5, 0.7)
    sink = _JointCapableFakeSink(arm_joints={"left_arm": robot_q, "right_arm": robot_q})
    arm_in = _FakeJointArmInput()
    hand_in = _FakeSkeletonHandInput()
    retargeter = _ConstantWujiRetargeter(value=0.42)

    config = SessionConfig(
        require_grip=True,
        joint_arm_mapping=JointArmMappingConfig(
            start_align_tol_rad=0.2,
            slew_rate_rad_s=0.0,
            one_euro=OneEuroConfig(min_cutoff=0.0),
        ),
        recording=RecordingConfig(
            enabled=True,
            run_id="franka_wuji_ep1",
            sidecar_dir=sidecar_dir,
        ),
    )
    session = TeleopSession(
        FRANKA_WUJI_PROFILE,
        config,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        hand_retargeter=retargeter,
    )
    session.start()

    # Tick 1: misaligned leader arm (> 0.2 rad) refuses engagement; hand stays inactive.
    arm_in.samples = {
        "left": ArmJointSample(
            "left",
            (0.6, -0.2, 0.0, -1.5, 0.0, 1.5, 0.7),
            gripped=True,
            stamp_s=1.0,
            joint_names=FRANKA_WUJI_PROFILE.arms["left"].joint_names,
        )
    }
    hand_in.samples = {"left": _make_valid_human_hand("left", stamp_s=1.0)}
    assert session.step(1.0) is None
    assert session.arm_states["left"] == "aligning"
    assert retargeter.calls == 0

    # Tick 2: aligned leader arm engages and dispatches arm_joints + retargeted Wuji hand.
    aligned_q = (0.05, -0.2, 0.0, -1.5, 0.0, 1.5, 0.7)
    arm_in.samples["left"] = ArmJointSample(
        "left",
        aligned_q,
        gripped=True,
        stamp_s=1.02,
        joint_names=FRANKA_WUJI_PROFILE.arms["left"].joint_names,
    )
    cmd = session.step(1.02)
    assert cmd is not None
    assert session.arm_states["left"] == "engaged"
    assert cmd.arm_poses == {}
    assert cmd.arm_joints["left_arm"] == pytest.approx(aligned_q)
    assert cmd.hand_joints["left_hand"] == pytest.approx((0.42,) * 20)
    assert retargeter.calls == 1

    session.stop_episode(outcome="success")
    session.close()

    # Verify JSONL sidecar recorded both arm_joint and human_hand frames cleanly.
    sidecar_path = sidecar_dir / "franka_wuji_ep1.jsonl"
    records = [
        json.loads(line)
        for line in sidecar_path.read_text(encoding="utf-8").splitlines()
    ]
    arm_recs = [r for r in records if r["kind"] == "arm_joint"]
    hand_recs = [r for r in records if r["kind"] == "human_hand"]
    assert len(arm_recs) == 2
    assert arm_recs[-1]["positions"] == pytest.approx(list(aligned_q))
    assert len(hand_recs) == 2
    assert hand_recs[0]["schema_id"] == "manus_sharpa_25_v1"
    assert len(hand_recs[0]["positions"]) == 25
    assert len(hand_recs[0]["positions"][0]) == 3
    assert len(hand_recs[0]["orientations_xyzw"]) == 25


def test_sidecar_direct_v02_frames_and_cli_check_station_passes_arm_spaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sidecar_path = tmp_path / "direct_v02.jsonl"
    with JsonlInputSidecar(sidecar_path, run_id="v02") as sc:
        sc.write_arm(
            ArmJointSample(
                "right",
                (0.1, 0.2, 0.3),
                True,
                5.0,
                joint_names=("j1", "j2", "j3"),
            )
        )
        sc.write_hand(
            _make_valid_human_hand("right", stamp_s=5.0, with_orientations=False)
        )

    lines = [
        json.loads(line)
        for line in sidecar_path.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[1]["kind"] == "arm_joint"
    assert lines[1]["joint_names"] == ["j1", "j2", "j3"]
    assert lines[2]["kind"] == "human_hand"
    assert lines[2]["orientations_xyzw"] is None

    fake_sink = _JointCapableFakeSink(capabilities_report={"ok": True, "issues": []})
    monkeypatch.setattr(cli_main_module, "StatorControlSink", lambda **_kw: fake_sink)
    rc = cli_main(
        ["check-station", "--profile", "franka-wuji", "--target", "sim:50051"]
    )
    assert rc == 0
    report: Mapping[str, Any] = json.loads(capsys.readouterr().out)
    assert report["checked_arm_spaces"] == {"left_arm": "joint", "right_arm": "joint"}


def test_v02_registries_cli_list_devices_and_synthetic_skeleton(
    capsys: Any,
) -> None:
    import json

    from stator_teleop.cli import main as cli_main
    from stator_teleop.inputs import (
        SyntheticSkeletonHandInput,
        list_arm_inputs,
        list_hand_inputs,
        list_trigger_sources,
    )
    from stator_teleop.mapping import list_hand_retargeters, resolve_hand_retargeter

    assert {"synthetic", "pico", "gello-franka", "gello-ur"}.issubset(
        set(list_arm_inputs())
    )
    assert {
        "synthetic",
        "synthetic-skeleton",
        "avatar-exo",
        "manus",
        "litchi-glove",
    }.issubset(set(list_hand_inputs()))
    assert {"keyboard", "pedal"}.issubset(set(list_trigger_sources()))
    assert {
        "sharpa-direct",
        "direct-joint",
        "sharpa-skeleton",
        "wuji-skeleton",
        "linker_g20-skeleton",
    }.issubset(set(list_hand_retargeters()))

    rc = cli_main(["list-devices"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "gello-franka" in out["arm_inputs"]
    assert "manus" in out["hand_inputs"]
    assert "wuji-skeleton" in out["hand_retargeters"]

    skel = SyntheticSkeletonHandInput(max_curl=0.8, period_s=2.0)
    skel.start()
    frames_open = skel.poll(10.0)
    frames_closed = skel.poll(11.0)
    assert frames_open["left"].is_valid()
    wuji_ret = resolve_hand_retargeter(
        "auto", frames_closed["left"], FRANKA_WUJI_PROFILE.hands["left"]
    )
    assert wuji_ret.name == "wuji-skeleton"
    q_open = wuji_ret.retarget(frames_open["left"], FRANKA_WUJI_PROFILE.hands["left"])
    q_closed = wuji_ret.retarget(
        frames_closed["left"], FRANKA_WUJI_PROFILE.hands["left"]
    )
    assert q_open is not None and q_closed is not None
    assert len(q_closed) == 20
    assert max(q_closed) > max(q_open) + 0.4


class _RecordingCaptureSink(_JointCapableFakeSink):
    def __init__(self, arm_joints: Mapping[str, tuple[float, ...]]) -> None:
        super().__init__(arm_joints=arm_joints)
        self.started_recordings: list[dict[str, Any]] = []
        self.stopped_recordings: list[dict[str, Any]] = []
        self.marks: list[tuple[str, dict[str, Any]]] = []

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del traceparent, _extra
        self.started_recordings.append(
            {
                "run_id": run_id,
                "collection_mode": collection_mode,
                "tags": dict(tags) if tags is not None else {},
                "metadata": dict(metadata) if metadata is not None else {},
            }
        )
        return {"run_id": run_id or "run_capture_1", "status": "recording"}

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del expected_run_id
        self.marks.append((kind, dict(payload) if payload is not None else {}))
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del expected_run_id, _extra
        self.stopped_recordings.append(
            {
                "outcome": outcome,
                "outcome_reason": outcome_reason,
                "tags_update": dict(tags_update) if tags_update is not None else None,
                "metadata_update": (
                    dict(metadata_update) if metadata_update is not None else None
                ),
            }
        )
        return {"status": "stopped", "outcome": outcome}


class _StatefulCustomRetargeter:
    def __init__(
        self,
        *,
        name: str = "colleague-custom-sharpa",
        scale: float = 1.0,
        bias: float = 0.0,
    ) -> None:
        self.name = name
        self.supported_models = ("sharpa",)
        self.scale = float(scale)
        self.bias = float(bias)
        self.reset_count = 0
        self.call_count = 0
        self.last_value: float | None = None

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HumanHandFrame):
            return None
        self.call_count += 1
        val = self.bias + self.scale * 0.1 * self.call_count
        self.last_value = val
        return (val,) * len(profile.canonical_joints)

    def reset(self) -> None:
        self.reset_count += 1
        self.last_value = None


def test_hand_retargeter_per_side_override_config_reset_and_episode_metadata(
    tmp_path: Path,
) -> None:
    from stator_teleop.core import TriggerEvent
    from stator_teleop.mapping import registry as retarget_registry

    created_instances: list[_StatefulCustomRetargeter] = []

    def _factory(scale: float = 1.0, bias: float = 0.0) -> _StatefulCustomRetargeter:
        inst = _StatefulCustomRetargeter(scale=scale, bias=bias)
        created_instances.append(inst)
        return inst

    class _QueueTrigger:
        name = "test-queue-trigger"

        def __init__(self) -> None:
            self.events: list[TriggerEvent] = []

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> list[TriggerEvent]:
            out = list(self.events)
            self.events.clear()
            return out

        def close(self) -> None:
            pass

    class _ToggleArmInput:
        name = "test-toggle-arm"

        def __init__(self) -> None:
            self.gripped = True

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
            return {
                "left": ArmJointSample("left", (0.0,) * 7, self.gripped, now_s),
                "right": ArmJointSample("right", (0.0,) * 7, self.gripped, now_s),
            }

        def close(self) -> None:
            pass

    class _DualHumanHandInput:
        name = "test-dual-human-hand"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
            return {
                "left": _make_valid_human_hand("left", stamp_s=now_s),
                "right": _make_valid_human_hand("right", stamp_s=now_s),
            }

        def close(self) -> None:
            pass

    prev = retarget_registry._HAND_RETARGETERS.get("colleague-custom-sharpa")
    retarget_registry.register_hand_retargeter("colleague-custom-sharpa", _factory)
    try:
        sink = _RecordingCaptureSink(
            arm_joints={"left_arm": (0.0,) * 7, "right_arm": (0.0,) * 7}
        )
        arm_in = _ToggleArmInput()
        hand_in = _DualHumanHandInput()
        trig = _QueueTrigger()
        sidecar_dir = tmp_path / "sidecars"

        cfg = SessionConfig(
            hand_retargeter="auto",
            hand_retargeter_overrides={"left": "colleague-custom-sharpa"},
            hand_retargeter_side_configs={"left": {"scale": 2.0, "bias": 0.05}},
            recording=RecordingConfig(
                enabled=True,
                run_id="ep_retarget_meta",
                sidecar_dir=sidecar_dir,
            ),
        )
        session = TeleopSession(
            FRANKA_LSHARPA_RG20_PROFILE,
            cfg,
            sink,
            arm_input=arm_in,
            hand_input=hand_in,
            triggers=(trig,),
        )
        session.start()

        # Episode started before first step: records configured overrides & configs
        assert len(sink.started_recordings) == 1
        rec_meta = sink.started_recordings[0]["metadata"]
        assert rec_meta["hand_retargeters"]["default"] == "auto"
        assert rec_meta["hand_retargeters"]["sides"] == {
            "left": "colleague-custom-sharpa",
            "right": "auto",
        }
        assert rec_meta["hand_retargeters"]["side_configs"] == {
            "left": {"scale": 2.0, "bias": 0.05}
        }

        # Step 1 engages arms and resolves left (custom) + right (auto -> linker_g20-skeleton)
        cmd1 = session.step(1.0)
        assert cmd1 is not None
        assert len(created_instances) == 1
        left_ret = created_instances[0]
        assert left_ret.scale == pytest.approx(2.0)
        assert left_ret.bias == pytest.approx(0.05)
        assert cmd1.hand_joints["left_hand"] == pytest.approx((0.25,) * 22)
        assert len(cmd1.hand_joints["right_hand"]) == 16

        # Clutch release on left resets the stateful left retargeter and stops left hand
        assert left_ret.reset_count == 0
        assert left_ret.last_value == pytest.approx(0.25)
        trig.events.append(
            TriggerEvent(
                kind="clutch_release", stamp_s=1.1, side="left", source="pedal"
            )
        )
        cmd_after_left_release = session.step(1.1)
        assert left_ret.reset_count == 1
        assert left_ret.last_value is None
        assert cmd_after_left_release is not None
        assert "left_hand" not in cmd_after_left_release.hand_joints
        assert "right_hand" in cmd_after_left_release.hand_joints

        # Re-engage via grip release -> re-grip -> grip release triggers reset again
        arm_in.gripped = False
        session.step(1.2)
        arm_in.gripped = True
        session.step(1.3)
        assert left_ret.last_value is not None
        arm_in.gripped = False
        session.step(1.4)
        assert left_ret.reset_count == 2

        # Stopping episode resets retargeters cleanly and flushes concrete resolved names
        session.stop_episode(outcome="success")
        assert left_ret.reset_count == 3
        assert sink.stopped_recordings[0]["metadata_update"] == {
            "hand_retargeters": {
                "default": "auto",
                "sides": {
                    "left": "colleague-custom-sharpa",
                    "right": "linker_g20-skeleton",
                },
                "side_configs": {"left": {"scale": 2.0, "bias": 0.05}},
            },
            "teleop_sidecar_path": str(
                (tmp_path / "sidecars" / "ep_retarget_meta.jsonl").resolve()
            ),
        }

        session.start_episode(run_id="ep_retarget_meta_2")
        assert left_ret.reset_count == 4
        rec_meta_2 = sink.started_recordings[1]["metadata"]
        assert rec_meta_2["hand_retargeters"]["sides"] == {
            "left": "colleague-custom-sharpa",
            "right": "linker_g20-skeleton",
        }

        # Sidecar header preserves hand_retargeters metadata
        sidecar_header = json.loads(
            (sidecar_dir / "ep_retarget_meta_2.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        assert sidecar_header["metadata"]["hand_retargeters"]["sides"] == {
            "left": "colleague-custom-sharpa",
            "right": "linker_g20-skeleton",
        }

        session.close()
    finally:
        if prev is None:
            retarget_registry._HAND_RETARGETERS.pop("colleague-custom-sharpa", None)
        else:
            retarget_registry._HAND_RETARGETERS["colleague-custom-sharpa"] = prev


def test_cli_run_per_side_retargeters_and_config_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_yaml = tmp_path / "retargeter.yaml"
    cfg_yaml.write_text(
        "default:\n  smoothing: 0.2\nleft:\n  scale: 1.5\nright:\n  scale: 0.8\n",
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _CapturingSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured["profile"] = profile
            captured["config"] = config
            captured["kwargs"] = kwargs

        def run(self, **kwargs: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)
    rc = cli_main(
        [
            "run",
            "--profile",
            "franka-lsharpa-rg20",
            "--arm-input",
            "none",
            "--hand-input",
            "synthetic-skeleton",
            "--left-retargeter",
            "sharpa-skeleton",
            "--right-retargeter",
            "linker_g20-skeleton",
            "--retargeter-config",
            str(cfg_yaml),
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    cfg: SessionConfig = captured["config"]
    assert cfg.hand_retargeter == "auto"
    assert cfg.hand_retargeter_overrides == {
        "left": "sharpa-skeleton",
        "right": "linker_g20-skeleton",
    }
    assert cfg.hand_retargeter_config == {"smoothing": 0.2}
    assert cfg.hand_retargeter_side_configs == {
        "left": {"scale": 1.5},
        "right": {"scale": 0.8},
    }


def test_synthetic_joint_registry_and_list_devices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from stator_teleop.inputs import (
        SyntheticJointArmInput,
        create_arm_input,
        list_arm_inputs,
    )

    assert "synthetic-joint" in list_arm_inputs()
    rc = cli_main(["list-devices"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "synthetic-joint" in out["arm_inputs"]

    # Default 7-DOF dual-arm suitable for franka-wuji
    arm_default = create_arm_input("synthetic-joint")
    assert isinstance(arm_default, SyntheticJointArmInput)
    arm_default.start()
    samples = arm_default.poll(1.0)
    assert set(samples) == {"left", "right"}
    assert len(samples["left"].positions) == 7
    assert len(samples["right"].positions) == 7
    assert samples["left"].joint_names == FRANKA_WUJI_PROFILE.arms["left"].joint_names
    assert samples["right"].joint_names == FRANKA_WUJI_PROFILE.arms["right"].joint_names
    arm_default.close()

    # Profile-driven 6-DOF UR6 and single-side num_joints override
    arm_ur = create_arm_input("synthetic-joint", profile="ur6-joint", sides=("left",))
    assert isinstance(arm_ur, SyntheticJointArmInput)
    arm_ur.start()
    ur_samples = arm_ur.poll(2.0)
    assert list(ur_samples) == ["left"]
    assert len(ur_samples["left"].positions) == 6
    arm_ur.close()

    arm_custom = create_arm_input(
        "synthetic-joint", sides=("right",), num_joints=5, gripped=False
    )
    assert isinstance(arm_custom, SyntheticJointArmInput)
    arm_custom.start()
    custom_samples = arm_custom.poll(3.0)
    assert list(custom_samples) == ["right"]
    assert len(custom_samples["right"].positions) == 5
    assert custom_samples["right"].gripped is False
    arm_custom.close()


def test_cli_run_manus_pedal_gello_relative_and_start_clutched_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stator_teleop.inputs import (
        COLLEAGUE_KEYBOARD_KEY_MAP,
        COLLEAGUE_PEDAL_KEYCODE_MAP,
        GelloArmInput,
        KeyboardTriggerSource,
        ManusHandInput,
        SyntheticJointArmInput,
        UsbPedalTriggerSource,
    )

    captured_runs: list[dict[str, Any]] = []

    class _CapturingSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured_runs.append(
                {
                    "profile": profile,
                    "config": config,
                    "kwargs": kwargs,
                }
            )

        def run(self, **kwargs: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)

    # 1. synthetic-joint + manus flags + repeatable --trigger + multi --pedal-device + colleague keymap
    cal_dir = tmp_path / "manus_cal"
    rc = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "synthetic-joint",
            "--hand-input",
            "manus",
            "--manus-transport",
            "native",
            "--manus-calibration-dir",
            str(cal_dir),
            "--manus-zmq-endpoint",
            "tcp://127.0.0.1:5555",
            "--trigger",
            "pedal",
            "--trigger",
            "keyboard",
            "--pedal-device",
            "/dev/input/by-path/pedal-1",
            "--pedal-device",
            "/dev/input/by-path/pedal-2",
            "--pedal-keymap",
            "colleague",
            "--joint-mode",
            "relative",
            "--max-target-velocity",
            "0.8",
            "--start-clutched",
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    run1 = captured_runs[-1]
    cfg1: SessionConfig = run1["config"]
    assert cfg1.start_clutched is True
    assert cfg1.joint_arm_mapping.mode == "relative"
    assert cfg1.joint_arm_mapping.max_target_velocity_rad_s == pytest.approx(0.8)

    arm_in1 = run1["kwargs"]["arm_input"]
    assert isinstance(arm_in1, SyntheticJointArmInput)
    arm_in1.start()
    assert arm_in1.poll(1.0)["left"].gripped is False

    hand_in1 = run1["kwargs"]["hand_input"]
    assert isinstance(hand_in1, ManusHandInput)
    assert hand_in1._transport == "native"
    assert hand_in1._calibration_dir == cal_dir
    assert hand_in1._zmq_endpoint == "tcp://127.0.0.1:5555"

    triggers1 = run1["kwargs"]["triggers"]
    assert len(triggers1) == 2
    assert isinstance(triggers1[0], UsbPedalTriggerSource)
    assert isinstance(triggers1[1], KeyboardTriggerSource)
    assert triggers1[0].device_paths == (
        "/dev/input/by-path/pedal-1",
        "/dev/input/by-path/pedal-2",
    )
    assert triggers1[0]._keycode_map == COLLEAGUE_PEDAL_KEYCODE_MAP
    assert triggers1[1]._key_map == COLLEAGUE_KEYBOARD_KEY_MAP

    # 2. GELLO YAML + --start-clutched propagates default_gripped=False and per-side overrides
    gello_yaml = tmp_path / "gello_car.yaml"
    gello_yaml.write_text(
        "\n".join(
            [
                "arms:",
                "  - side: left",
                "    port: /dev/ttyUSB0",
                "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                "    joint_sensitivity: [0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0]",
                "    max_relative_delta: [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]",
                "    mapping_mode: relative",
                "  - side: right",
                "    port: /dev/ttyUSB1",
                "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                "    joint_sensitivity: [0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0]",
                "    max_relative_delta: [5.8, 3.67, 5.8, 2.96, 5.75, 4.18, 6.1]",
                "    mapping_mode: relative",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc2 = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "gello",
            "--gello-config",
            str(gello_yaml),
            "--joint-mode",
            "relative",
            "--max-target-velocity",
            "0.8",
            "--start-clutched",
            "--trigger",
            "keyboard",
            "--max-ticks",
            "1",
        ]
    )
    assert rc2 == 0
    run2 = captured_runs[-1]
    arm_in2 = run2["kwargs"]["arm_input"]
    assert isinstance(arm_in2, GelloArmInput)
    assert arm_in2._gripped == {"left": False, "right": False}
    cfg2: SessionConfig = run2["config"]
    assert cfg2.joint_arm_mapping_overrides["left"].max_relative_delta_rad == (
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
    )
    assert cfg2.joint_arm_mapping_overrides["right"].max_relative_delta_rad == (
        5.8,
        3.67,
        5.8,
        2.96,
        5.75,
        4.18,
        6.1,
    )
    assert len(run2["kwargs"]["triggers"]) == 1
    assert isinstance(run2["kwargs"]["triggers"][0], KeyboardTriggerSource)
    assert run2["kwargs"]["triggers"][0]._key_map == COLLEAGUE_KEYBOARD_KEY_MAP

    # 3. Backwards compatibility: omitting --trigger yields empty tuple
    rc3 = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "none",
            "--max-ticks",
            "1",
        ]
    )
    assert rc3 == 0
    assert captured_runs[-1]["kwargs"]["triggers"] == ()


def test_cli_max_target_velocity_scalar_csv_and_yaml_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stator_teleop.inputs import GelloArmInput
    from stator_teleop.session import SessionStats

    captured_configs: list[SessionConfig] = []

    class _DummySink:
        def __init__(self, **_kwargs: Any) -> None:
            pass

    class _DummySession:
        def __init__(
            self, _profile: Any, config: SessionConfig, _sink: Any, **_kwargs: Any
        ) -> None:
            captured_configs.append(config)

        def run(self, **_kwargs: Any) -> Any:
            return SessionStats(ticks=0)

    monkeypatch.setattr(cli_main_module, "StatorControlSink", _DummySink)
    monkeypatch.setattr(cli_main_module, "TeleopSession", _DummySession)

    yaml_vec = (0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0)
    gello_vel_yaml = tmp_path / "gello_vel.yaml"
    gello_vel_yaml.write_text(
        "\n".join(
            [
                "arms:",
                "  - side: left",
                "    port: /dev/ttyUSB0",
                "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                "    mapping_mode: relative",
                "    max_target_velocity: [0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0]",
                "  - side: right",
                "    port: /dev/ttyUSB1",
                "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                "    mapping_mode: relative",
                "    max_target_velocity: 1.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    gello_plain_yaml = tmp_path / "gello_plain.yaml"
    gello_plain_yaml.write_text(
        "\n".join(
            [
                "arms:",
                "  - side: left",
                "    port: /dev/ttyUSB0",
                "    joint_ids: [1, 2, 3, 4, 5, 6, 7]",
                "    joint_signs: [1, -1, 1, -1, 1, 1, 1]",
                "    mapping_mode: relative",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. Neither CLI nor YAML specified -> disabled (0.0, None)
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(gello_plain_yaml),
                "--max-ticks",
                "1",
            ]
        )
        == 0
    )
    cfg_none = captured_configs[-1]
    assert cfg_none.joint_arm_mapping.max_target_velocity_rad_s == 0.0
    assert cfg_none.joint_arm_mapping.max_target_velocities_rad_s is None
    assert cfg_none.joint_arm_mapping_overrides["left"].mode == "relative"
    assert cfg_none.joint_arm_mapping_overrides["left"].max_target_velocity_rad_s == 0.0
    assert (
        cfg_none.joint_arm_mapping_overrides["left"].max_target_velocities_rad_s is None
    )

    # 2. CLI omitted + GELLO YAML present -> YAML per-side vectors take effect
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(gello_vel_yaml),
                "--max-ticks",
                "1",
            ]
        )
        == 0
    )
    cfg_yaml = captured_configs[-1]
    assert cfg_yaml.joint_arm_mapping.max_target_velocity_rad_s == 0.0
    assert cfg_yaml.joint_arm_mapping.max_target_velocities_rad_s is None
    assert (
        cfg_yaml.joint_arm_mapping_overrides["left"].max_target_velocities_rad_s
        == yaml_vec
    )
    assert (
        cfg_yaml.joint_arm_mapping_overrides["right"].max_target_velocities_rad_s
        == (1.5,) * 7
    )

    # 3. CLI scalar overrides GELLO YAML
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(gello_vel_yaml),
                "--max-target-velocity",
                "0.7",
                "--max-ticks",
                "1",
            ]
        )
        == 0
    )
    cfg_cli_scalar = captured_configs[-1]
    assert cfg_cli_scalar.joint_arm_mapping.max_target_velocity_rad_s == pytest.approx(
        0.7
    )
    assert cfg_cli_scalar.joint_arm_mapping.max_target_velocities_rad_s is None
    assert cfg_cli_scalar.joint_arm_mapping_overrides[
        "left"
    ].max_target_velocity_rad_s == pytest.approx(0.7)
    assert (
        cfg_cli_scalar.joint_arm_mapping_overrides["left"].max_target_velocities_rad_s
        is None
    )

    # 4. CLI 0.0 explicitly disables GELLO YAML velocity limits
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(gello_vel_yaml),
                "--max-target-velocity",
                "0.0",
                "--max-ticks",
                "1",
            ]
        )
        == 0
    )
    cfg_cli_zero = captured_configs[-1]
    assert (
        cfg_cli_zero.joint_arm_mapping_overrides["left"].max_target_velocity_rad_s
        == 0.0
    )
    assert (
        cfg_cli_zero.joint_arm_mapping_overrides["left"].max_target_velocities_rad_s
        is None
    )

    # 5. CLI CSV vector overrides GELLO YAML
    cli_csv = "0.5,0.6,0.9,1.1,2.2,2.4,3.5"
    expected_csv = (0.5, 0.6, 0.9, 1.1, 2.2, 2.4, 3.5)
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "gello",
                "--gello-config",
                str(gello_vel_yaml),
                "--max-target-velocity",
                cli_csv,
                "--max-ticks",
                "1",
            ]
        )
        == 0
    )
    cfg_cli_vec = captured_configs[-1]
    assert cfg_cli_vec.joint_arm_mapping.max_target_velocity_rad_s == 0.0
    assert cfg_cli_vec.joint_arm_mapping.max_target_velocities_rad_s == expected_csv
    assert (
        cfg_cli_vec.joint_arm_mapping_overrides["left"].max_target_velocities_rad_s
        == expected_csv
    )
    assert (
        cfg_cli_vec.joint_arm_mapping_overrides["right"].max_target_velocities_rad_s
        == expected_csv
    )

    # 6. Invalid CLI values rejected
    for bad in ("-0.5", "0.8,-0.2", "0.8,,1.0", "abc"):
        with pytest.raises(ValueError, match="max-target-velocity"):
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "none",
                    "--max-target-velocity",
                    bad,
                    "--max-ticks",
                    "1",
                ]
            )

    # 7. Direct TeleopSession fallback uses GelloArmInput.side_max_target_velocity when overrides omitted
    gello_input = GelloArmInput.from_yaml(gello_vel_yaml)
    sink = StatorControlSink(
        target="localhost:50051",
        client_factory=lambda **_k: _FakeRobotClient(spec=_make_joint_arm_spec()),
    )
    direct_session = TeleopSession(
        get_profile("franka-wuji"),
        SessionConfig(joint_arm_mapping=JointArmMappingConfig(mode="relative")),
        sink,
        arm_input=gello_input,
    )
    assert (
        direct_session._arm_mappers["left"].config.max_target_velocities_rad_s
        == yaml_vec
    )
    assert (
        direct_session._arm_mappers["right"].config.max_target_velocities_rad_s
        == (1.5,) * 7
    )


def test_sink_tool_discovery_call_tool_disconnect_and_transport_error_classification() -> (
    None
):
    from types import SimpleNamespace

    from stator.core.errors import (
        StatorLeaseError,
        StatorMotionError,
        StatorTimeoutUnknownError,
        StatorTransportError,
    )
    from stator_teleop.sink import is_transport_error

    # Transport vs robot/controller error classification
    assert is_transport_error(StatorTransportError("Channel unavailable")) is True
    assert is_transport_error(ConnectionRefusedError("refused")) is True
    assert (
        is_transport_error(
            StatorMotionError(
                "Observe timed out",
                status_code=SimpleNamespace(name="DEADLINE_EXCEEDED"),  # type: ignore[arg-type]
            )
        )
        is True
    )
    assert (
        is_transport_error(
            StatorMotionError(
                "Channel down",
                status_code=SimpleNamespace(name="UNAVAILABLE"),  # type: ignore[arg-type]
            )
        )
        is True
    )
    assert is_transport_error(StatorMotionError("Franka reflex")) is False
    assert (
        is_transport_error(StatorTimeoutUnknownError("Stop confirmation timed out"))
        is False
    )
    assert is_transport_error(StatorLeaseError("Lease expired")) is False

    # StatorControlSink list_tools, call_tool (SetBool {"data": True} + Trigger {}), disconnect, lease_error
    arm_tools = (
        ToolSpec(
            name="arm.left.recover",
            description="Recover left arm",
            input_schema={},
            output_schema={},
        ),
        ToolSpec(
            name="arm.left.free_drive",
            description="Toggle left arm free drive",
            input_schema={},
            output_schema={},
        ),
    )

    clients_created: list[_FakeRobotClient] = []

    def _factory(**_kwargs: Any) -> _FakeRobotClient:
        cli = _FakeRobotClient(spec=_make_joint_arm_spec(), tools=arm_tools)
        cli.lease_error = None  # type: ignore[attr-defined]
        clients_created.append(cli)
        return cli

    sink = StatorControlSink(target="localhost:50051", client_factory=_factory)
    assert sink.list_tools() == ()
    assert sink.lease_error is None

    sink.connect()
    assert len(clients_created) == 1
    assert sink.list_tools() == ("arm.left.recover", "arm.left.free_drive")

    rec_res = sink.call_tool("arm.left.recover", {})
    assert rec_res["tool"] == "arm.left.recover"
    fd_res = sink.call_tool("arm.left.free_drive", {"data": True})
    assert fd_res == {"tool": "arm.left.free_drive", "data": True}

    lease_exc = RuntimeError("lease lost")
    clients_created[0].lease_error = lease_exc  # type: ignore[attr-defined]
    assert sink.lease_error is lease_exc

    # disconnect() + connect() resets client cleanly
    sink.disconnect()
    assert sink.list_tools() == ()
    assert sink.lease_error is None

    sink.connect()
    assert len(clients_created) == 2
    assert sink.list_tools() == ("arm.left.recover", "arm.left.free_drive")
    sink.close()


def test_cli_gello_mapping_mode_and_arm_input_timeout_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D13 + D14 + M08: YAML mapping_mode precedence, deferred auto profile, and --arm-input-timeout-s."""
    from stator_teleop.core import FRANKA_WUJI_PROFILE
    from stator_teleop.session import SessionStats

    repo_root = Path(__file__).resolve().parents[1]
    car_yaml = repo_root / "configs" / "gello_franka_car.yaml"
    assert car_yaml.is_file()

    captured: list[dict[str, Any]] = []

    class _DummySink:
        def __init__(self, **_kwargs: Any) -> None:
            pass

    class _CaptureSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured.append(
                {
                    "profile": profile,
                    "config": config,
                    "sink": sink,
                    "kwargs": kwargs,
                }
            )

        def run(self, **_kwargs: Any) -> Any:
            return SessionStats(ticks=0)

    monkeypatch.setattr(cli_main_module, "StatorControlSink", _DummySink)
    monkeypatch.setattr(cli_main_module, "TeleopSession", _CaptureSession)

    # 1. Omitting --joint-mode honors YAML mapping_mode: relative from configs/gello_franka_car.yaml,
    #    and --arm-input-timeout-s propagates to both base_joint_cfg and per-side overrides.
    rc1 = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "gello",
            "--gello-config",
            str(car_yaml),
            "--arm-input-timeout-s",
            "0.75",
            "--start-clutched",
            "--max-ticks",
            "1",
        ]
    )
    assert rc1 == 0
    cfg1: SessionConfig = captured[-1]["config"]
    assert cfg1.explicit_joint_mode is False
    assert cfg1.joint_arm_mapping.mode == "absolute"
    assert cfg1.joint_arm_mapping.input_timeout_s == pytest.approx(0.75)
    assert cfg1.joint_arm_mapping_overrides["left"].mode == "relative"
    assert cfg1.joint_arm_mapping_overrides["right"].mode == "relative"
    assert cfg1.joint_arm_mapping_overrides["left"].input_timeout_s == pytest.approx(
        0.75
    )
    assert cfg1.joint_arm_mapping_overrides["right"].input_timeout_s == pytest.approx(
        0.75
    )

    # 2. Explicit --joint-mode absolute overrides YAML mapping_mode: relative.
    rc2 = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "gello",
            "--gello-config",
            str(car_yaml),
            "--joint-mode",
            "absolute",
            "--max-ticks",
            "1",
        ]
    )
    assert rc2 == 0
    cfg2: SessionConfig = captured[-1]["config"]
    assert cfg2.explicit_joint_mode is True
    assert cfg2.joint_arm_mapping.mode == "absolute"
    assert cfg2.joint_arm_mapping_overrides["left"].mode == "absolute"
    assert cfg2.joint_arm_mapping_overrides["right"].mode == "absolute"

    # 3. Deferred --profile auto honors YAML mapping_mode via GelloArmInput.side_mapping_mode
    #    when --joint-mode is omitted, and respects explicit --joint-mode absolute when set.
    rc3 = cli_main(
        [
            "run",
            "--profile",
            "auto",
            "--arm-input",
            "gello",
            "--gello-config",
            str(car_yaml),
            "--arm-input-timeout-s",
            "0.6",
            "--max-ticks",
            "1",
        ]
    )
    assert rc3 == 0
    run3 = captured[-1]
    cfg3: SessionConfig = run3["config"]
    factory3 = run3["kwargs"]["arm_input_factory"]
    assert factory3 is not None
    arm_input3 = factory3(FRANKA_WUJI_PROFILE)
    assert arm_input3.side_mapping_mode == {"left": "relative", "right": "relative"}
    session3 = TeleopSession(
        None,
        cfg3,
        _DummySink(),
        arm_input_factory=factory3,  # type: ignore[arg-type]
    )
    session3._bind_profile(FRANKA_WUJI_PROFILE, arm_input=arm_input3)
    assert session3._arm_mappers["left"].config.mode == "relative"
    assert session3._arm_mappers["right"].config.mode == "relative"
    assert session3._arm_mappers["left"].config.input_timeout_s == pytest.approx(0.6)

    rc4 = cli_main(
        [
            "run",
            "--profile",
            "auto",
            "--arm-input",
            "gello",
            "--gello-config",
            str(car_yaml),
            "--joint-mode",
            "absolute",
            "--max-ticks",
            "1",
        ]
    )
    assert rc4 == 0
    run4 = captured[-1]
    cfg4: SessionConfig = run4["config"]
    factory4 = run4["kwargs"]["arm_input_factory"]
    arm_input4 = factory4(FRANKA_WUJI_PROFILE)
    session4 = TeleopSession(
        None,
        cfg4,
        _DummySink(),
        arm_input_factory=factory4,  # type: ignore[arg-type]
    )
    session4._bind_profile(FRANKA_WUJI_PROFILE, arm_input=arm_input4)
    assert session4._arm_mappers["left"].config.mode == "absolute"
    assert session4._arm_mappers["right"].config.mode == "absolute"
