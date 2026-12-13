from __future__ import annotations

from dataclasses import astuple
import math

import numpy as np
import pytest

from stator_teleop.core.profiles import (
    FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_WUJI_PROFILE,
    LINKER_G20_UNPREFIXED_JOINTS,
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    TIANJI_WUJI_PROFILE,
    WUJI_HAND2_JOINT_LIMITS,
    WUJI_UNPREFIXED_JOINTS,
    HandGroupProfile,
)
from stator_teleop.core.types import (
    MANUS_25_KEYPOINT_NAMES,
    ArmSide,
    HandInputSample,
    HumanHandFrame,
)
from stator_teleop.mapping.retarget import HandRetargeter
from stator_teleop.mapping.retarget_hands import (
    HumanFingerAngles,
    LinkerG20Retargeter,
    SharpaSkeletonRetargeter,
    WujiHandRetargeter,
    extract_human_finger_angles,
    make_synthetic_human_hand_frame,
)


def _rotation_matrix_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


@pytest.mark.parametrize("side", ["left", "right"])
def test_synthetic_open_hand_extracts_near_zero_angles(side: ArmSide) -> None:
    frame = make_synthetic_human_hand_frame(side, curl=0.0, spread=0.0, stamp_s=1.25)
    assert frame.is_valid()
    assert frame.side == side
    assert frame.positions.shape == (25, 3)

    angles = extract_human_finger_angles(frame)
    assert isinstance(angles, HumanFingerAngles)
    assert angles.side == side

    assert angles.thumb.cmc_flex == pytest.approx(0.0, abs=1e-6)
    assert angles.thumb.cmc_abd == pytest.approx(0.0, abs=1e-6)
    assert angles.thumb.mcp_flex == pytest.approx(0.0, abs=1e-6)
    assert angles.thumb.ip_flex == pytest.approx(0.0, abs=1e-6)

    for finger in (angles.index, angles.middle, angles.ring, angles.pinky):
        assert finger.mcp_flex == pytest.approx(0.0, abs=1e-6)
        assert finger.mcp_abd == pytest.approx(0.0, abs=1e-6)
        assert finger.pip_flex == pytest.approx(0.0, abs=1e-6)
        assert finger.dip_flex == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_synthetic_closed_fist_extracts_flexed_angles(side: ArmSide) -> None:
    frame = make_synthetic_human_hand_frame(side, curl=1.0, spread=0.0)
    angles = extract_human_finger_angles(frame)

    assert 1.1 <= angles.thumb.cmc_flex <= 1.5
    assert 1.1 <= angles.thumb.mcp_flex <= 1.5
    assert 1.1 <= angles.thumb.ip_flex <= 1.5
    assert angles.thumb.cmc_abd == pytest.approx(0.0, abs=1e-6)

    for finger in (angles.index, angles.middle, angles.ring, angles.pinky):
        assert 1.15 <= finger.mcp_flex <= 1.5
        assert 1.25 <= finger.pip_flex <= 1.55
        assert 1.1 <= finger.dip_flex <= 1.4
        assert finger.mcp_abd == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_synthetic_pinch_isolates_thumb_and_index(side: ArmSide) -> None:
    frame = make_synthetic_human_hand_frame(
        side,
        curl={"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
    )
    angles = extract_human_finger_angles(frame)

    assert angles.thumb.cmc_flex > 1.0
    assert angles.thumb.mcp_flex > 1.0
    assert angles.thumb.ip_flex > 1.0
    assert angles.index.mcp_flex > 1.0
    assert angles.index.pip_flex > 1.0
    assert angles.index.dip_flex > 1.0

    for finger in (angles.middle, angles.ring, angles.pinky):
        assert finger.mcp_flex == pytest.approx(0.0, abs=1e-6)
        assert finger.pip_flex == pytest.approx(0.0, abs=1e-6)
        assert finger.dip_flex == pytest.approx(0.0, abs=1e-6)


def test_left_right_abduction_sign_consistency_and_rotation_invariance() -> None:
    left_frame = make_synthetic_human_hand_frame("left", curl=0.3, spread=1.0)
    right_frame = make_synthetic_human_hand_frame("right", curl=0.3, spread=1.0)

    left_angles = extract_human_finger_angles(left_frame)
    right_angles = extract_human_finger_angles(right_frame)

    assert left_angles.thumb.cmc_abd > 0.15
    assert left_angles.index.mcp_abd > 0.15
    assert left_angles.middle.mcp_abd == pytest.approx(0.0, abs=1e-6)
    assert left_angles.ring.mcp_abd < -0.10
    assert left_angles.pinky.mcp_abd < -0.20

    assert astuple(left_angles.thumb) == pytest.approx(
        astuple(right_angles.thumb), abs=1e-6
    )
    assert astuple(left_angles.index) == pytest.approx(
        astuple(right_angles.index), abs=1e-6
    )
    assert astuple(left_angles.middle) == pytest.approx(
        astuple(right_angles.middle), abs=1e-6
    )
    assert astuple(left_angles.ring) == pytest.approx(
        astuple(right_angles.ring), abs=1e-6
    )
    assert astuple(left_angles.pinky) == pytest.approx(
        astuple(right_angles.pinky), abs=1e-6
    )

    # Arbitrary 3D rigid rotation + translation must leave extracted angles invariant.
    rot = _rotation_matrix_zyx(0.7, -0.45, 1.1)
    offset = np.array([0.3, -0.2, 0.5], dtype=np.float64)
    transformed = HumanHandFrame(
        side="right",
        positions=(right_frame.positions @ rot.T) + offset,
        stamp_s=2.0,
    )
    transformed_angles = extract_human_finger_angles(transformed)
    assert astuple(transformed_angles.thumb) == pytest.approx(
        astuple(right_angles.thumb), abs=1e-6
    )
    assert astuple(transformed_angles.index) == pytest.approx(
        astuple(right_angles.index), abs=1e-6
    )
    assert astuple(transformed_angles.pinky) == pytest.approx(
        astuple(right_angles.pinky), abs=1e-6
    )


def test_extract_handles_reordered_keypoints_and_collinear_degenerate_palm() -> None:
    frame = make_synthetic_human_hand_frame("right", curl=0.6, spread=0.5)
    expected = extract_human_finger_angles(frame)

    perm = list(reversed(range(len(MANUS_25_KEYPOINT_NAMES))))
    reordered = HumanHandFrame(
        side="right",
        positions=frame.positions[perm],
        stamp_s=frame.stamp_s,
        keypoint_names=tuple(MANUS_25_KEYPOINT_NAMES[i] for i in perm),
    )
    actual = extract_human_finger_angles(reordered)
    assert actual == expected

    # Completely degenerate (all-zero) and collinear points must produce finite angles.
    zeros = HumanHandFrame(
        side="left",
        positions=np.zeros((25, 3), dtype=np.float64),
        stamp_s=0.0,
    )
    zero_angles = extract_human_finger_angles(zeros)
    assert zero_angles.index.mcp_flex == 0.0
    assert zero_angles.thumb.cmc_flex == 0.0

    collinear_pts = np.zeros((25, 3), dtype=np.float64)
    collinear_pts[:, 0] = np.linspace(0.0, 0.2, 25)
    collinear = HumanHandFrame(side="right", positions=collinear_pts, stamp_s=0.0)
    collinear_angles = extract_human_finger_angles(collinear)
    assert math.isfinite(collinear_angles.index.mcp_flex)
    assert math.isfinite(collinear_angles.index.mcp_abd)
    assert math.isfinite(collinear_angles.thumb.cmc_flex)


@pytest.mark.parametrize("side", ["left", "right"])
def test_wuji_hand_retargeter(side: ArmSide) -> None:
    retargeter = WujiHandRetargeter()
    assert isinstance(retargeter, HandRetargeter)
    assert retargeter.name == "wuji-skeleton"
    assert retargeter.supported_models == ("wuji",)

    profile = FRANKA_WUJI_PROFILE.hands[side]

    open_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0), profile
    )
    assert open_q is not None
    assert len(open_q) == len(WUJI_UNPREFIXED_JOINTS) == 20
    assert all(abs(v) < 1e-5 for v in open_q)

    fist_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), profile
    )
    assert fist_q is not None
    assert len(fist_q) == 20
    abd_indices = {1, 5, 9, 13, 17}
    for idx, val in enumerate(fist_q):
        if idx in abd_indices:
            assert -0.35 <= val <= 0.35
        else:
            assert 0.8 < val <= 1.5

    pinch_q = retargeter.retarget(
        make_synthetic_human_hand_frame(
            side,
            curl={"thumb": 1.0, "index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
        ),
        profile,
    )
    assert pinch_q is not None
    # Thumb (0, 2, 3) and index (4, 6, 7) flexed; middle/ring/pinky (8..19) open.
    for idx in (0, 2, 3, 4, 6, 7):
        assert pinch_q[idx] > 0.8
    for idx in range(8, 20):
        assert abs(pinch_q[idx]) < 1e-5

    # Respects profile.joint_limits clamping.
    tight_profile = HandGroupProfile(
        side=profile.side,
        group=profile.group,
        canonical_joints=profile.canonical_joints,
        home_positions=profile.home_positions,
        hand_model=profile.hand_model,
        unit=profile.unit,
        joint_limits=((0.0, 0.5),) * 20,
    )
    clamped_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), tight_profile
    )
    assert clamped_q is not None
    assert all(0.0 <= v <= 0.5 for v in clamped_q)
    assert clamped_q[4] == pytest.approx(0.5)

    # Wuji Hand 2 thumb_cmc_flex safe upper bound (1.291 rad) clamps excessive flexion
    # both with TIANJI_WUJI_PROFILE (URDF limits) and even without profile.joint_limits.
    base_frame = make_synthetic_human_hand_frame(side, curl=1.0)
    extreme_pts = np.array(base_frame.positions, copy=True)
    # Point thumb proximal bone straight into palmar (-Z) direction (~pi/2 = 1.57 rad > 1.291).
    extreme_pts[2] = extreme_pts[1] + np.array([0.0, 0.0, -0.042], dtype=np.float64)
    extreme_frame = HumanHandFrame(side=side, positions=extreme_pts, stamp_s=1.0)

    for test_prof in (
        TIANJI_WUJI_PROFILE.hands[side],
        HandGroupProfile(
            side=profile.side,
            group=profile.group,
            canonical_joints=profile.canonical_joints,
            home_positions=profile.home_positions,
            hand_model=profile.hand_model,
            unit=profile.unit,
            joint_limits=(),
        ),
    ):
        extreme_q = retargeter.retarget(extreme_frame, test_prof)
        assert extreme_q is not None
        assert extreme_q[0] == pytest.approx(1.291, abs=1e-6)
        for val, (lo, hi) in zip(extreme_q, WUJI_HAND2_JOINT_LIMITS, strict=True):
            assert lo <= val <= hi


def test_linker_g20_retargeter() -> None:
    retargeter = LinkerG20Retargeter()
    assert isinstance(retargeter, HandRetargeter)
    assert retargeter.name == "linker_g20-skeleton"
    assert retargeter.supported_models == ("linker_g20",)

    profile = FRANKA_LSHARPA_RG20_PROFILE.hands["right"]

    open_q = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=0.0, spread=0.0), profile
    )
    assert open_q is not None
    assert len(open_q) == len(LINKER_G20_UNPREFIXED_JOINTS) == 16
    assert all(0.0 <= v <= 1.0 for v in open_q)
    # Base (0..4) ~0.0, abd (5..9) ~0.5, thumb_horiz_abd (10) ~0.0, tip (11..15) ~0.0.
    for idx in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15):
        assert open_q[idx] == pytest.approx(0.0, abs=1e-5)
    for idx in range(5, 10):
        assert open_q[idx] == pytest.approx(0.5, abs=1e-5)

    fist_q = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=1.0, spread=0.0), profile
    )
    assert fist_q is not None
    assert all(0.0 <= v <= 1.0 for v in fist_q)
    for idx in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15):
        assert fist_q[idx] > 0.7

    # Abduction shifts above/below 0.5 with spread while remaining in [0, 1].
    spread_q = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=0.0, spread=1.0), profile
    )
    assert spread_q is not None
    assert all(0.0 <= v <= 1.0 for v in spread_q)
    assert spread_q[5] > 0.7  # thumb abd radial
    assert spread_q[6] > 0.7  # index abd radial
    assert spread_q[7] == pytest.approx(0.5, abs=1e-5)  # middle neutral
    assert spread_q[9] < 0.3  # pinky abd ulnar

    # Respects narrower profile.joint_limits.
    narrow_profile = HandGroupProfile(
        side=profile.side,
        group=profile.group,
        canonical_joints=profile.canonical_joints,
        home_positions=profile.home_positions,
        hand_model=profile.hand_model,
        unit=profile.unit,
        joint_limits=((0.1, 0.6),) * 16,
    )
    clamped_q = retargeter.retarget(
        make_synthetic_human_hand_frame("right", curl=1.0), narrow_profile
    )
    assert clamped_q is not None
    assert all(0.1 <= v <= 0.6 for v in clamped_q)


@pytest.mark.parametrize("side", ["left", "right"])
def test_sharpa_skeleton_retargeter(side: ArmSide) -> None:
    retargeter = SharpaSkeletonRetargeter()
    assert isinstance(retargeter, HandRetargeter)
    assert retargeter.name == "sharpa-skeleton"
    assert retargeter.supported_models == ("sharpa",)

    profile = TIANJI_SHARPA_PROFILE.hands[side]

    open_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0), profile
    )
    assert open_q is not None
    assert len(open_q) == len(SHARPA_UNPREFIXED_JOINTS) == 22
    assert all(abs(v) < 1e-5 for v in open_q)

    fist_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), profile
    )
    assert fist_q is not None
    assert len(fist_q) == 22
    # Thumb MCP_AA is fixed at 0.0; pinky_CMC is 0.25 * pinky_MCP_FE.
    assert fist_q[3] == pytest.approx(0.0, abs=1e-6)
    assert fist_q[17] == pytest.approx(0.25 * fist_q[18], abs=1e-6)
    flex_indices = {0, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18, 20, 21}
    for idx in flex_indices:
        assert 0.8 < fist_q[idx] <= 1.5

    # Respects profile.joint_limits clamping.
    tight_profile = HandGroupProfile(
        side=profile.side,
        group=profile.group,
        canonical_joints=profile.canonical_joints,
        home_positions=profile.home_positions,
        hand_model=profile.hand_model,
        unit=profile.unit,
        joint_limits=((0.0, 0.4),) * 22,
    )
    clamped_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), tight_profile
    )
    assert clamped_q is not None
    assert all(0.0 <= v <= 0.4 for v in clamped_q)
    assert clamped_q[5] == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("retargeter", "profile"),
    [
        (WujiHandRetargeter(), FRANKA_WUJI_PROFILE.hands["left"]),
        (LinkerG20Retargeter(), FRANKA_LSHARPA_RG20_PROFILE.hands["right"]),
        (SharpaSkeletonRetargeter(), TIANJI_SHARPA_PROFILE.hands["left"]),
    ],
)
def test_retargeters_return_none_on_invalid_or_wrong_frame_types(
    retargeter: HandRetargeter,
    profile: HandGroupProfile,
) -> None:
    joint_sample = HandInputSample(
        side=profile.side,
        joint_names=profile.canonical_joints,
        positions=profile.home_positions,
        stamp_s=1.0,
    )
    assert retargeter.retarget(joint_sample, profile) is None

    nan_pts = np.zeros((25, 3), dtype=np.float64)
    nan_pts[7, 1] = float("nan")
    nan_frame = HumanHandFrame(side=profile.side, positions=nan_pts, stamp_s=1.0)
    assert retargeter.retarget(nan_frame, profile) is None

    inf_stamp_frame = HumanHandFrame(
        side=profile.side,
        positions=np.zeros((25, 3), dtype=np.float64),
        stamp_s=float("inf"),
    )
    assert retargeter.retarget(inf_stamp_frame, profile) is None

    short_frame = HumanHandFrame(
        side=profile.side,
        positions=np.zeros((5, 3), dtype=np.float64),
        stamp_s=1.0,
        keypoint_names=MANUS_25_KEYPOINT_NAMES[:5],
    )
    assert retargeter.retarget(short_frame, profile) is None
