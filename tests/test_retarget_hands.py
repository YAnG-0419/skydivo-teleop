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
    SHARPA_WAVE_JOINT_LIMITS,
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
    assert profile.joint_limits == SHARPA_WAVE_JOINT_LIMITS

    open_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0), profile
    )
    assert open_q is not None
    assert len(open_q) == len(SHARPA_UNPREFIXED_JOINTS) == 22
    assert all(abs(v) < 1e-5 for v in open_q)

    mid_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.5), profile
    )
    assert mid_q is not None
    assert mid_q[17] == pytest.approx(0.25 * mid_q[18], abs=1e-6)

    fist_q = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=1.0), profile
    )
    assert fist_q is not None
    assert len(fist_q) == 22
    # Thumb MCP_AA is 0.0; pinky_CMC is 0.25 * pinky_MCP_FE clamped to URDF upper limit 0.2618 rad.
    assert fist_q[3] == pytest.approx(0.0, abs=1e-6)
    assert fist_q[17] == pytest.approx(0.2618, abs=1e-6)
    for val, (lo, hi) in zip(fist_q, SHARPA_WAVE_JOINT_LIMITS, strict=True):
        assert lo <= val <= hi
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


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rotation_matrix_zyx(yaw, pitch, roll)


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _wuji_urdf_thumb_dir(side: ArmSide, cmc_flex: float, cmc_abd: float) -> np.ndarray:
    """Exact Wuji Hand 2 URDF FK thumb shaft unit vector in `(e_fwd, e_radial, e_palmar)`."""
    if side == "left":
        r_flex = _rpy_matrix(1.6615, -1.0591, -1.9919) @ _rot_x(-cmc_flex)
        r_abd = _rpy_matrix(-0.20529, 0.70051, -0.025238) @ _rot_y(cmc_abd)
        e_palmar = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        r_flex = _rpy_matrix(-1.6617, -1.059, 1.9921) @ _rot_x(cmc_flex)
        r_abd = _rpy_matrix(0.20529, 0.70051, 0.025238) @ _rot_y(cmc_abd)
        e_palmar = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_wrist = (r_flex @ r_abd) @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_wrist, e_fwd)),
            float(np.dot(v_wrist, e_radial)),
            float(np.dot(v_wrist, e_palmar)),
        ],
        dtype=np.float64,
    )


def _wuji_urdf_finger_dir(
    side: ArmSide,
    finger: str,
    mcp_flex: float,
    mcp_abd: float,
) -> np.ndarray:
    """Exact Wuji Hand 2 URDF FK finger proximal shaft unit vector in `(e_fwd, e_radial, e_palmar)`."""
    rpy_table: dict[tuple[ArmSide, str], tuple[float, float, float]] = {
        ("left", "index"): (0.0397801377022703, -0.136929341252724, -0.100403924639931),
        ("left", "middle"): (
            0.033913594707111,
            0.011157971722942,
            0.000715284906568205,
        ),
        ("left", "ring"): (0.016663, 0.14175, 0.068321),
        ("left", "pinky"): (0.00981701706873381, 0.248975826730062, 0.13602514715951),
        ("right", "index"): (-0.039792, -0.13705, 0.10041),
        ("right", "middle"): (-0.03391, 0.011037, -0.00071534),
        ("right", "ring"): (-0.016655, 0.14163, -0.06832),
        ("right", "pinky"): (-0.029938, 0.24886, -0.13602),
    }
    flex_sign = -1.0 if side == "left" else 1.0
    r_flex = _rpy_matrix(*rpy_table[(side, finger)]) @ _rot_x(flex_sign * mcp_flex)
    r_abd = _rot_y(mcp_abd)
    e_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    e_radial = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_palmar = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0], dtype=np.float64)
    v_wrist = (r_flex @ r_abd) @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_wrist, e_fwd)),
            float(np.dot(v_wrist, e_radial)),
            float(np.dot(v_wrist, e_palmar)),
        ],
        dtype=np.float64,
    )


def _sharpa_urdf_thumb_dir(side: ArmSide, cmc_fe: float, cmc_aa: float) -> np.ndarray:
    """Exact Sharpa Wave URDF FK thumb shaft unit vector in `(e_fwd, e_radial, e_palmar)`."""
    if side == "left":
        r_fe = _rpy_matrix(0.0, 0.0, -math.pi / 2.0) @ _rot_z(cmc_fe)
        r_aa = _rpy_matrix(math.pi / 2.0, -math.pi / 4.0, 0.0) @ _rot_z(cmc_aa)
        e_radial = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        r_fe = _rpy_matrix(math.pi, 0.0, math.pi / 2.0) @ _rot_z(cmc_fe)
        r_aa = _rpy_matrix(-math.pi / 2.0, math.pi / 4.0, 0.0) @ _rot_z(cmc_aa)
        e_radial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_palmar = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_hand = (r_fe @ r_aa) @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_hand, e_fwd)),
            float(np.dot(v_hand, e_radial)),
            float(np.dot(v_hand, e_palmar)),
        ],
        dtype=np.float64,
    )


def _sharpa_urdf_finger_dir(side: ArmSide, mcp_fe: float, mcp_aa: float) -> np.ndarray:
    """Exact Sharpa Wave URDF FK finger PP unit vector in `(e_fwd, e_radial, e_palmar)`."""
    r_fe = _rpy_matrix(0.0, -math.pi / 2.0, -math.pi / 2.0) @ _rot_z(mcp_fe)
    aa_roll = math.pi / 2.0 if side == "left" else -math.pi / 2.0
    r_aa = _rpy_matrix(aa_roll, 0.0, 0.0) @ _rot_z(mcp_aa)
    e_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_radial = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0], dtype=np.float64)
    e_palmar = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_hand = (r_fe @ r_aa) @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return np.array(
        [
            float(np.dot(v_hand, e_fwd)),
            float(np.dot(v_hand, e_radial)),
            float(np.dot(v_hand, e_palmar)),
        ],
        dtype=np.float64,
    )


def _manus_frame_from_thumb_pts(
    side: ArmSide, thumb_pts: list[list[float]]
) -> HumanHandFrame:
    """Embed real Manus thumb keypoints (0..4) into a flat wrist-frame 25-keypoint hand."""
    rad = -1.0 if side == "left" else 1.0
    pts = np.zeros((len(MANUS_25_KEYPOINT_NAMES), 3), dtype=np.float64)
    pts[:5] = np.asarray(thumb_pts, dtype=np.float64)
    finger_specs = (
        (5, 0.024, 0.090, (0.042, 0.026, 0.020)),
        (10, 0.000, 0.095, (0.046, 0.029, 0.021)),
        (15, -0.022, 0.090, (0.043, 0.027, 0.020)),
        (20, -0.042, 0.082, (0.034, 0.020, 0.018)),
    )
    for base, y_rad, z_prox, (l1, l2, l3) in finger_specs:
        y = y_rad * rad
        pts[base] = [0.0, y * 0.6, 0.030]
        pts[base + 1] = [0.0, y, z_prox]
        pts[base + 2] = [0.0, y, z_prox + l1]
        pts[base + 3] = [0.0, y, z_prox + l1 + l2]
        pts[base + 4] = [0.0, y, z_prox + l1 + l2 + l3]
    return HumanHandFrame(
        side=side,
        positions=pts,
        stamp_s=1.0,
        keypoint_names=MANUS_25_KEYPOINT_NAMES,
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_wuji_urdf_fk_abduction_sign_matches_all_five_digits(side: ArmSide) -> None:
    """Verify WujiHandRetargeter abduction signs match Wuji Hand 2 URDF FK."""
    retargeter = WujiHandRetargeter()
    profile = TIANJI_WUJI_PROFILE.hands[side]

    spread_out = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=1.0), profile
    )
    spread_in = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=-1.0), profile
    )
    assert spread_out is not None and spread_in is not None

    # Thumb: spread=+1.0 moves human thumb radially (+e_radial) -> Wuji thumb_cmc_abd < 0
    # so URDF FK moves +e_radial; spread=-1.0 (adducted) -> thumb_cmc_abd > 0 (-e_radial).
    assert spread_out[1] == pytest.approx(-0.25, abs=1e-4)
    assert spread_in[1] == pytest.approx(0.25, abs=1e-4)
    t_neutral = _wuji_urdf_thumb_dir(side, 0.0, 0.0)
    t_out = _wuji_urdf_thumb_dir(side, 0.0, spread_out[1])
    t_in = _wuji_urdf_thumb_dir(side, 0.0, spread_in[1])
    assert t_out[1] > t_neutral[1] + 0.08
    assert t_in[1] < t_neutral[1] - 0.08

    # Four fingers on spread=+1.0: index fans radial (+e_radial), middle=0, ring/pinky fan ulnar (-e_radial).
    # In Wuji Hand 2 URDF, +mcp_abd rotates about +Y, moving every finger ulnar (-e_radial).
    assert spread_out[5] < -0.15  # index_finger_mcp_abd
    assert spread_out[9] == pytest.approx(0.0, abs=1e-5)  # middle_finger_mcp_abd
    assert spread_out[13] > 0.10  # ring_finger_mcp_abd
    assert spread_out[17] > 0.20  # pinky_mcp_abd

    f_idx_0 = _wuji_urdf_finger_dir(side, "index", 0.0, 0.0)
    f_idx_out = _wuji_urdf_finger_dir(side, "index", 0.0, spread_out[5])
    f_ring_0 = _wuji_urdf_finger_dir(side, "ring", 0.0, 0.0)
    f_ring_out = _wuji_urdf_finger_dir(side, "ring", 0.0, spread_out[13])
    f_pinky_0 = _wuji_urdf_finger_dir(side, "pinky", 0.0, 0.0)
    f_pinky_out = _wuji_urdf_finger_dir(side, "pinky", 0.0, spread_out[17])
    assert f_idx_out[1] > f_idx_0[1] + 0.15
    assert f_ring_out[1] < f_ring_0[1] - 0.10
    assert f_pinky_out[1] < f_pinky_0[1] - 0.20

    # Tilt middle finger radially (+e_radial) by 0.20 rad to verify middle_finger_mcp_abd sign too.
    radial_sign = 1.0 if side == "right" else -1.0
    mid_base = make_synthetic_human_hand_frame(side, curl=0.0, spread=0.0)
    mid_pts = np.array(mid_base.positions, copy=True)
    tilt = 0.20
    mid_pts[12] = mid_pts[11] + 0.046 * np.array(
        [math.cos(tilt), radial_sign * math.sin(tilt), 0.0], dtype=np.float64
    )
    q_mid_radial = retargeter.retarget(
        HumanHandFrame(side=side, positions=mid_pts, stamp_s=1.0), profile
    )
    assert q_mid_radial is not None
    assert q_mid_radial[9] == pytest.approx(-tilt, abs=1e-4)
    f_mid_0 = _wuji_urdf_finger_dir(side, "middle", 0.0, 0.0)
    f_mid_radial = _wuji_urdf_finger_dir(side, "middle", 0.0, q_mid_radial[9])
    assert f_mid_radial[1] > f_mid_0[1] + 0.15


@pytest.mark.parametrize("side", ["left", "right"])
def test_sharpa_urdf_fk_abduction_sign_matches_all_five_digits(side: ArmSide) -> None:
    """Verify SharpaSkeletonRetargeter AA signs match `{left,right}_sharpa_wave.urdf` FK."""
    retargeter = SharpaSkeletonRetargeter()
    profile = TIANJI_SHARPA_PROFILE.hands[side]

    spread_out = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=1.0), profile
    )
    spread_in = retargeter.retarget(
        make_synthetic_human_hand_frame(side, curl=0.0, spread=-1.0), profile
    )
    assert spread_out is not None and spread_in is not None

    # Thumb: spread=+1.0 moves human thumb radially (+e_radial) -> Sharpa CMC_AA must be < 0
    # so URDF FK moves +e_radial; spread=-1.0 (adducted) -> Sharpa CMC_AA must be > 0 (-e_radial).
    assert spread_out[1] == pytest.approx(-0.25, abs=1e-4)
    assert spread_in[1] == pytest.approx(0.25, abs=1e-4)
    t_neutral = _sharpa_urdf_thumb_dir(side, 0.0, 0.0)
    t_out = _sharpa_urdf_thumb_dir(side, 0.0, spread_out[1])
    t_in = _sharpa_urdf_thumb_dir(side, 0.0, spread_in[1])
    assert t_out[1] > t_neutral[1] + 0.15  # radial outward (+e_radial)
    assert t_in[1] < t_neutral[1] - 0.15  # ulnar inward (-e_radial)

    # Four fingers on spread=+1.0: index fans radial (+e_radial), middle=0, ring/pinky fan ulnar (-e_radial).
    # In Sharpa URDF, +MCP_AA moves ulnar (-e_radial), so index_MCP_AA < 0 and ring/pinky_MCP_AA > 0.
    assert spread_out[6] < -0.15  # index_MCP_AA
    assert spread_out[10] == pytest.approx(0.0, abs=1e-5)  # middle_MCP_AA
    assert spread_out[14] > 0.10  # ring_MCP_AA
    assert spread_out[19] > 0.20  # pinky_MCP_AA

    f_neutral = _sharpa_urdf_finger_dir(side, 0.0, 0.0)
    f_index_out = _sharpa_urdf_finger_dir(side, 0.0, spread_out[6])
    f_ring_out = _sharpa_urdf_finger_dir(side, 0.0, spread_out[14])
    f_pinky_out = _sharpa_urdf_finger_dir(side, 0.0, spread_out[19])
    assert f_index_out[1] > f_neutral[1] + 0.15  # radial (+e_radial)
    assert f_ring_out[1] < f_neutral[1] - 0.10  # ulnar (-e_radial)
    assert f_pinky_out[1] < f_neutral[1] - 0.20  # ulnar (-e_radial)


def test_sharpa_real_manus_thumb_regression_fixtures() -> None:
    """Regression on real Manus MetaGlove thumb frames from Tianji+Sharpa capture."""
    # Embedded representative frames (point0..point4 in meters) from thumb_readonly.csv.
    left_relaxed = [
        [0.0, 0.0, 0.0],
        [0.003405, -0.025181, 0.015937],
        [0.014558, -0.05474, 0.047112],
        [0.022521, -0.075861, 0.069379],
        [0.029235, -0.093617, 0.088126],
    ]
    left_adducted = [
        [0.0, 0.0, 0.0],
        [0.003405, -0.025181, 0.015937],
        [0.019504, -0.033202, 0.056515],
        [0.031006, -0.038877, 0.085511],
        [0.040704, -0.042525, 0.110096],
    ]
    left_flexed = [
        [0.0, 0.0, 0.0],
        [0.003405, -0.025181, 0.015937],
        [0.024462, -0.043858, 0.050256],
        [0.039607, -0.057005, 0.074814],
        [0.056174, -0.057782, 0.095712],
    ]
    right_relaxed = [
        [0.0, 0.0, 0.0],
        [0.017619, 0.024573, 0.020924],
        [0.018118, 0.056534, 0.054542],
        [0.018476, 0.079364, 0.078558],
        [0.019381, 0.098282, 0.099022],
    ]
    right_adducted = [
        [0.0, 0.0, 0.0],
        [0.017619, 0.024573, 0.020924],
        [0.029017, 0.036181, 0.064366],
        [0.037198, 0.044409, 0.095406],
        [0.044781, 0.05012, 0.121625],
    ]
    right_hyperext = [
        [0.0, 0.0, 0.0],
        [0.017619, 0.024573, 0.020924],
        [0.023176, 0.054179, 0.056202],
        [0.026956, 0.075499, 0.081287],
        [0.022009, 0.098855, 0.095693],
    ]

    retargeter = SharpaSkeletonRetargeter()
    left_prof = TIANJI_SHARPA_PROFILE.hands["left"]
    right_prof = TIANJI_SHARPA_PROFILE.hands["right"]

    q_l_relax = retargeter.retarget(
        _manus_frame_from_thumb_pts("left", left_relaxed), left_prof
    )
    q_l_adduct = retargeter.retarget(
        _manus_frame_from_thumb_pts("left", left_adducted), left_prof
    )
    q_l_flex = retargeter.retarget(
        _manus_frame_from_thumb_pts("left", left_flexed), left_prof
    )
    q_r_relax = retargeter.retarget(
        _manus_frame_from_thumb_pts("right", right_relaxed), right_prof
    )
    q_r_adduct = retargeter.retarget(
        _manus_frame_from_thumb_pts("right", right_adducted), right_prof
    )
    q_r_hyper = retargeter.retarget(
        _manus_frame_from_thumb_pts("right", right_hyperext), right_prof
    )

    assert all(
        q is not None
        for q in (q_l_relax, q_l_adduct, q_l_flex, q_r_relax, q_r_adduct, q_r_hyper)
    )
    assert (
        q_l_relax and q_l_adduct and q_l_flex and q_r_relax and q_r_adduct and q_r_hyper
    )

    # 1. Relaxed/abducted poses do NOT inject +0.3..+0.6 rad false CMC_FE bias.
    assert 0.0 <= q_l_relax[0] <= 0.12
    assert abs(q_l_relax[1]) <= 0.05
    assert abs(q_r_relax[0]) <= 0.05
    assert abs(q_r_relax[1]) <= 0.05

    # 2. Adducted poses yield POSITIVE thumb_CMC_AA (inward) instead of clamping at -0.350 (outward).
    assert q_l_adduct[1] > 0.30
    assert q_r_adduct[1] > 0.30

    # 3. MCP_FE responds smoothly despite Manus degenerate keypoint 2 (collinear p1->p2 and p2->p3):
    #    flexed thumb drives positive MCP_FE (> 0.20 rad), relaxed stays near 0, hyperextended drives negative MCP_FE with IP=0.
    assert abs(q_l_relax[2]) < 0.03
    assert q_l_flex[2] > 0.20
    assert q_l_flex[4] > 0.35
    assert abs(q_r_relax[2]) < 0.03
    assert q_r_hyper[2] < -0.15
    assert q_r_hyper[4] == pytest.approx(0.0, abs=1e-6)


def test_mapping_hands_modular_package_matches_shim_exports() -> None:
    from stator_teleop.mapping import hands, retarget_hands

    assert hands.SharpaSkeletonRetargeter is retarget_hands.SharpaSkeletonRetargeter
    assert hands.WujiHandRetargeter is retarget_hands.WujiHandRetargeter
    assert hands.LinkerG20Retargeter is retarget_hands.LinkerG20Retargeter
    assert (
        hands.extract_human_finger_angles is retarget_hands.extract_human_finger_angles
    )
    assert hands.SHARPA_WAVE_JOINT_LIMITS == SHARPA_WAVE_JOINT_LIMITS
