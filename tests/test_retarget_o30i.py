from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from stator_teleop.core import (
    LINKER_O30I_UNPREFIXED_JOINTS,
    PROFILES,
    UR5E_LEFT_O30I_PROFILE,
    UR5E_O30I_PROFILE,
    UR5E_RIGHT_O30I_PROFILE,
    UR6_JOINT_PROFILE,
    UR6_UNPREFIXED_JOINTS,
    UR7E_O30I_PROFILE,
    AcquireMode,
    ArmControlSpace,
    ArmSide,
    EpisodeOutcome,
    HandGroupProfile,
    HandInputSample,
    HumanHandFrame,
    JointArmMappingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    get_profile,
)
from stator_teleop.core.types import MANUS_25_KEYPOINT_NAMES
from stator_teleop.inputs import SyntheticSkeletonHandInput, create_arm_input
from stator_teleop.inputs.gello import UR6_START_JOINTS_DEFAULT
from stator_teleop.mapping import (
    HandRetargeter,
    LinkerO30iRetargeter,
    LowPassHandRetargeter,
    get_hand_retargeter,
    list_hand_retargeters,
    make_synthetic_human_hand_frame,
    resolve_hand_retargeter,
)
from stator_teleop.session import TeleopSession

_EXPECTED_O30I_JOINTS: tuple[str, ...] = (
    "thumb_cmc_roll",
    "thumb_cmc_yaw",
    "index_mcp_roll",
    "middle_mcp_roll",
    "ring_mcp_roll",
    "pinky_mcp_roll",
    "thumb_mcp",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
    "index_pip",
    "middle_pip",
    "ring_pip",
    "pinky_pip",
    "thumb_ip",
    "index_dip",
    "middle_dip",
    "ring_dip",
    "pinky_dip",
)
_SPREAD_INDICES = (0, 2, 3, 4, 5)
_FLEX_INDICES = (1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)


class _FakeUrO30iSink:
    def __init__(self, arm_positions: Mapping[str, tuple[float, ...]]) -> None:
        self._arm_positions = dict(arm_positions)
        self.servo_starts: list[tuple[str, ...]] = []
        self.sent_commands: list[TeleopCommand] = []
        self.closed = False

    def connect(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "robot_type": "ur5e_o30i",
            "robot_id": "sim_ur5e_o30i",
            "arms": {g: {"ok": True} for g in arm_groups},
            "hands": {g: {"ok": True} for g in hand_groups},
            "recorder_available": False,
            "issues": [],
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
        return None

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={},
            arm_joints={
                g: self._arm_positions[g]
                for g in arm_groups
                if g in self._arm_positions
            },
            hand_positions={},
            stamp_s=1.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        self.servo_starts.append(tuple(groups))

    def send_servo(self, command: TeleopCommand) -> None:
        self.sent_commands.append(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        return None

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
        return {"run_id": run_id or "run_001", "status": "recording"}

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

    def close(self) -> None:
        self.closed = True


def test_ur_and_o30i_profiles_match_workcell_canonical_contracts() -> None:
    assert LINKER_O30I_UNPREFIXED_JOINTS == _EXPECTED_O30I_JOINTS
    assert len(LINKER_O30I_UNPREFIXED_JOINTS) == 20
    assert UR6_UNPREFIXED_JOINTS == (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )

    for name, expected, sides, has_hands in (
        ("ur6-joint", UR6_JOINT_PROFILE, ("left", "right"), False),
        ("ur5e-o30i", UR5E_O30I_PROFILE, ("left", "right"), True),
        ("ur7e-o30i", UR7E_O30I_PROFILE, ("left", "right"), True),
        ("ur5e-left-o30i", UR5E_LEFT_O30I_PROFILE, ("left",), True),
        ("ur5e-right-o30i", UR5E_RIGHT_O30I_PROFILE, ("right",), True),
    ):
        profile = get_profile(name)
        assert profile is expected
        assert name in PROFILES
        assert profile.operator_frame == "robot_root"
        assert tuple(profile.arms) == sides
        for side in sides:
            arm = profile.arms[side]
            assert arm.group == f"{side}_arm"
            assert arm.base_frame == "robot_root"
            assert arm.tip_frame == f"{side}_tool0"
            assert arm.control_space == "joint"
            assert arm.joint_names == tuple(
                f"{side}_{j}" for j in UR6_UNPREFIXED_JOINTS
            )
        if has_hands:
            assert tuple(profile.hands) == sides
            for side in sides:
                hand = profile.hands[side]
                assert hand.group == f"{side}_hand"
                assert hand.hand_model == "linker_o30i"
                assert hand.unit == "normalized"
                assert hand.canonical_joints == tuple(
                    f"{side}_{j}" for j in _EXPECTED_O30I_JOINTS
                )
                assert hand.home_positions == (0.0,) * 20
                assert hand.joint_limits == ((0.0, 1.0),) * 20
        else:
            assert dict(profile.hands) == {}


@pytest.mark.parametrize("side", ["left", "right"])
def test_linker_o30i_retargeter_open_fist_pinch_and_spread(side: ArmSide) -> None:
    retargeter = LinkerO30iRetargeter()
    assert isinstance(retargeter, HandRetargeter)
    assert retargeter.name == "linker_o30i-skeleton"
    assert retargeter.supported_models == ("linker_o30i",)

    profile = UR5E_O30I_PROFILE.hands[side]

    open_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=0.0), profile
    )
    assert open_q is not None
    assert len(open_q) == 20
    assert all(0.0 <= v <= 1.0 for v in open_q)
    for idx in _SPREAD_INDICES:
        assert open_q[idx] == pytest.approx(0.5, abs=1e-5)
    for idx in _FLEX_INDICES:
        assert open_q[idx] == pytest.approx(0.0, abs=1e-5)

    fist_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0, spread=0.0), profile
    )
    assert fist_q is not None
    assert all(0.0 <= v <= 1.0 for v in fist_q)
    for idx in _FLEX_INDICES:
        assert fist_q[idx] > 0.8

    pinch_q = retargeter.retarget(
        make_synthetic_human_hand_frame(
            side,
            curl={"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        ),
        profile,
    )
    assert pinch_q is not None
    # Thumb (1, 6, 15) and index (7, 11, 16) flexed; middle/ring/pinky flexion open.
    for idx in (1, 6, 7, 11, 15, 16):
        assert pinch_q[idx] > 0.8
    for idx in (8, 9, 10, 12, 13, 14, 17, 18, 19):
        assert pinch_q[idx] == pytest.approx(0.0, abs=1e-5)

    spread_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=1.0), profile
    )
    assert spread_q is not None
    assert all(0.0 <= v <= 1.0 for v in spread_q)
    assert spread_q[0] > 0.7  # thumb_cmc_roll radial
    assert spread_q[2] > 0.7  # index_mcp_roll radial
    assert spread_q[3] == pytest.approx(0.5, abs=1e-5)  # middle_mcp_roll neutral
    assert spread_q[4] < 0.35  # ring_mcp_roll ulnar
    assert spread_q[5] < 0.25  # pinky_mcp_roll ulnar

    # Narrower profile.joint_limits are respected.
    narrow_profile = HandGroupProfile(
        side=profile.side,
        group=profile.group,
        canonical_joints=profile.canonical_joints,
        home_positions=profile.home_positions,
        hand_model=profile.hand_model,
        unit=profile.unit,
        joint_limits=((0.1, 0.6),) * 20,
    )
    clamped = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), narrow_profile
    )
    assert clamped is not None
    assert all(0.1 <= v <= 0.6 for v in clamped)


def test_linker_o30i_freeze_spread_holds_5_rolls_at_neutral_and_flexes_15_dofs() -> (
    None
):
    retargeter = LinkerO30iRetargeter(freeze_spread=True)
    assert retargeter.freeze_spread is True
    profile = UR5E_O30I_PROFILE.hands["right"]

    spread_open = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=0.0, spread=1.0), profile
    )
    spread_fist = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=1.0, spread=-1.0), profile
    )
    assert spread_open is not None and spread_fist is not None

    for idx in _SPREAD_INDICES:
        assert spread_open[idx] == pytest.approx(0.5, abs=1e-12)
        assert spread_fist[idx] == pytest.approx(0.5, abs=1e-12)
    for idx in _FLEX_INDICES:
        assert spread_open[idx] == pytest.approx(0.0, abs=1e-5)
        assert spread_fist[idx] > 0.8


def test_linker_o30i_deadband_endpoint_bypass_and_reset() -> None:
    retargeter = LinkerO30iRetargeter(deadband=0.05, freeze_spread=True)
    assert retargeter.deadband == pytest.approx(0.05)
    profile = UR5E_O30I_PROFILE.hands["left"]

    # Seed at mid-range (~0.45..0.52).
    q0 = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.50), profile
    )
    assert q0 is not None
    idx_pip = LINKER_O30I_UNPREFIXED_JOINTS.index("index_pip")
    assert 0.45 < q0[idx_pip] < 0.60

    # Small perturbation (< 0.05) in mid-range is suppressed (held at q0).
    q_small = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.52), profile
    )
    assert q_small == q0

    # Larger movement (>= 0.05) updates output.
    q_moved = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.60), profile
    )
    assert q_moved is not None
    assert q_moved[idx_pip] > q0[idx_pip] + 0.05

    # Invalid frame returns None without disturbing deadband hold state.
    nan_pts = np.zeros((25, 3), dtype=np.float64)
    nan_pts[7, 0] = float("nan")
    assert (
        retargeter.retarget(
            HumanHandFrame(side="left", positions=nan_pts, stamp_s=1.0), profile
        )
        is None
    )
    assert (
        retargeter.retarget(make_synthetic_human_hand_frame("left", curl=0.61), profile)
        == q_moved
    )

    # Full-open endpoint (<= 0.02) bypasses deadband even from a nearby 0.035 value.
    retargeter.reset()
    q_near_open = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.035), profile
    )
    assert q_near_open is not None
    assert 0.025 < q_near_open[idx_pip] < 0.05
    q_full_open = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.0), profile
    )
    assert q_full_open is not None
    assert q_full_open[idx_pip] == pytest.approx(0.0, abs=1e-6)

    # Full-close endpoint (>= 0.98) bypasses deadband even from a nearby 0.96 value.
    retargeter.reset()
    # index_pip at curl=c has angle 1.45*c -> norm = 1.45*c / 1.40.
    # At c=0.925 -> norm ~ 0.958; at c=0.96 -> norm ~ 0.994 (delta ~ 0.036 < 0.05).
    q_near_close = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.925), profile
    )
    assert q_near_close is not None
    assert 0.94 < q_near_close[idx_pip] < 0.975
    q_full_close = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.96), profile
    )
    assert q_full_close is not None
    assert q_full_close[idx_pip] >= 0.98

    # reset() clears hold state so a small delta from previous held state seeds fresh.
    retargeter.reset()
    q_after_reset = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.50), profile
    )
    assert q_after_reset is not None
    assert q_after_reset[idx_pip] == pytest.approx(q0[idx_pip], abs=1e-9)
    retargeter.reset()
    q_reseeded = retargeter.retarget(
        make_synthetic_human_hand_frame("left", curl=0.52), profile
    )
    assert q_reseeded is not None
    assert q_reseeded[idx_pip] != pytest.approx(q_after_reset[idx_pip], abs=1e-4)


def test_linker_o30i_calibration_bounds_and_validation() -> None:
    profile = UR5E_O30I_PROFILE.hands["left"]

    # Per-finger calibration with per-joint override precedence.
    cal = LinkerO30iRetargeter(
        open_angles={"index": 0.2, "index_dip": 0.0},
        closed_angles={"index": 0.8, "index_dip": 1.2},
    )
    frame = make_synthetic_human_hand_frame("left", curl=0.5)
    # Synthetic index at curl=0.5: mcp=0.65, pip=0.725, dip=0.60 rad.
    q = cal.retarget(frame, profile)
    assert q is not None
    assert q[LINKER_O30I_UNPREFIXED_JOINTS.index("index_mcp_pitch")] == pytest.approx(
        (0.65 - 0.2) / (0.8 - 0.2), abs=1e-5
    )
    assert q[LINKER_O30I_UNPREFIXED_JOINTS.index("index_pip")] == pytest.approx(
        (0.725 - 0.2) / (0.8 - 0.2), abs=1e-5
    )
    assert q[LINKER_O30I_UNPREFIXED_JOINTS.index("index_dip")] == pytest.approx(
        0.60 / 1.2, abs=1e-5
    )
    # Spread joint was untouched by finger-level mapping.
    assert q[LINKER_O30I_UNPREFIXED_JOINTS.index("index_mcp_roll")] == pytest.approx(
        0.5, abs=1e-5
    )

    # Full 20-element sequence calibration.
    seq_ret = LinkerO30iRetargeter(
        open_angles=[0.0] * 20,
        closed_angles=[1.0] * 20,
    )
    assert seq_ret.open_angles == (0.0,) * 20
    assert seq_ret.closed_angles == (1.0,) * 20

    # Validation errors.
    with pytest.raises(ValueError, match="Unknown open_angles key"):
        LinkerO30iRetargeter(open_angles={"not_a_joint": 0.1})
    with pytest.raises(ValueError, match="length 20"):
        LinkerO30iRetargeter(open_angles=[0.0] * 5)
    with pytest.raises(ValueError, match="must differ"):
        LinkerO30iRetargeter(
            open_angles={"index_pip": 0.5}, closed_angles={"index_pip": 0.5}
        )
    with pytest.raises(ValueError, match="deadband"):
        LinkerO30iRetargeter(deadband=-0.01)
    with pytest.raises(ValueError, match="deadband"):
        LinkerO30iRetargeter(deadband=1.5)
    with pytest.raises(ValueError, match="deadband"):
        LinkerO30iRetargeter(deadband=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="freeze_spread"):
        LinkerO30iRetargeter(freeze_spread="yes")  # type: ignore[arg-type]

    # Invalid / wrong frame types return None cleanly.
    joint_sample = HandInputSample(
        side="left",
        joint_names=profile.canonical_joints,
        positions=profile.home_positions,
        stamp_s=1.0,
    )
    assert cal.retarget(joint_sample, profile) is None
    short_frame = HumanHandFrame(
        side="left",
        positions=np.zeros((5, 3), dtype=np.float64),
        stamp_s=1.0,
        keypoint_names=MANUS_25_KEYPOINT_NAMES[:5],
    )
    assert cal.retarget(short_frame, profile) is None


def test_linker_o30i_registry_auto_selection_and_low_pass_composition() -> None:
    assert "linker_o30i-skeleton" in list_hand_retargeters()

    profile = UR5E_O30I_PROFILE.hands["left"]
    open_frame = make_synthetic_human_hand_frame("left", curl=0.0, stamp_s=1.0)
    fist_frame = make_synthetic_human_hand_frame("left", curl=1.0, stamp_s=1.02)

    auto_plain = resolve_hand_retargeter("auto", open_frame, profile)
    assert isinstance(auto_plain, LinkerO30iRetargeter)
    assert auto_plain.name == "linker_o30i-skeleton"

    # Config kwargs (compatible with --retargeter-config YAML) compose with LowPassHandRetargeter.
    auto_lpf = resolve_hand_retargeter(
        "auto",
        open_frame,
        profile,
        config={"lp_alpha": 0.5, "freeze_spread": True, "deadband": 0.02},
    )
    assert isinstance(auto_lpf, LowPassHandRetargeter)
    assert isinstance(auto_lpf.inner, LinkerO30iRetargeter)
    assert auto_lpf.name == "linker_o30i-skeleton"
    assert auto_lpf.alpha == pytest.approx(0.5)
    assert auto_lpf.inner.freeze_spread is True
    assert auto_lpf.inner.deadband == pytest.approx(0.02)

    raw_open = get_hand_retargeter(
        "linker_o30i-skeleton", config={"freeze_spread": True}
    ).retarget(open_frame, profile)
    raw_fist = get_hand_retargeter(
        "linker_o30i-skeleton", config={"freeze_spread": True}
    ).retarget(fist_frame, profile)
    assert raw_open is not None and raw_fist is not None

    s0 = auto_lpf.retarget(open_frame, profile)
    s1 = auto_lpf.retarget(fist_frame, profile)
    assert s0 == pytest.approx(raw_open)
    expected_s1 = tuple(
        a + 0.5 * (b - a) for a, b in zip(raw_open, raw_fist, strict=True)
    )
    assert s1 == pytest.approx(expected_s1)


@pytest.mark.parametrize(
    ("profile_name", "expected_sides"),
    [
        ("ur5e-o30i", ("left", "right")),
        ("ur7e-o30i", ("left", "right")),
        ("ur5e-left-o30i", ("left",)),
        ("ur5e-right-o30i", ("right",)),
    ],
)
def test_teleop_session_ur_o30i_end_to_end(
    profile_name: str,
    expected_sides: tuple[ArmSide, ...],
) -> None:
    profile = get_profile(profile_name)
    arm_input = create_arm_input("synthetic-joint", profile=profile)
    assert arm_input is not None
    hand_input = SyntheticSkeletonHandInput(sides=expected_sides)
    sink = _FakeUrO30iSink(
        arm_positions={
            f"{side}_arm": UR6_START_JOINTS_DEFAULT for side in expected_sides
        }
    )

    config = SessionConfig(
        rate_hz=50.0,
        joint_arm_mapping=JointArmMappingConfig(
            start_align_tol_rad=0.5,
            one_euro=None,
        ),
        hand_retargeter_config={
            "lp_alpha": 0.5,
            "freeze_spread": True,
            "deadband": 0.01,
        },
    )

    session = TeleopSession(
        profile,
        config,
        sink,
        arm_input=arm_input,
        hand_input=hand_input,
    )
    try:
        session.start()
        assert sink.servo_starts == [profile.all_groups()]
        for idx in range(5):
            session.step(now_s=1.0 + idx * 0.02)
        snap = session.snapshot()
        for side in expected_sides:
            assert snap.hands[side].retargeter == "linker_o30i-skeleton"
            assert snap.hands[side].dof == 20
    finally:
        session.close()

    assert sink.sent_commands
    expected_arm_groups = {f"{side}_arm" for side in expected_sides}
    expected_hand_groups = {f"{side}_hand" for side in expected_sides}
    for cmd in sink.sent_commands:
        assert set(cmd.arm_joints) == expected_arm_groups
        for group in expected_arm_groups:
            assert len(cmd.arm_joints[group]) == 6
        assert set(cmd.hand_joints) == expected_hand_groups
        for group in expected_hand_groups:
            vals = cmd.hand_joints[group]
            assert len(vals) == 20
            assert all(0.0 <= v <= 1.0 for v in vals)
            for idx in _SPREAD_INDICES:
                assert vals[idx] == pytest.approx(0.5, abs=1e-6)
