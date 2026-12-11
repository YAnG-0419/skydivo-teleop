from __future__ import annotations

import math

import numpy as np
import pytest

from stator_teleop.core.config import (
    ArmMappingConfig,
    JointArmMappingConfig,
    OneEuroConfig,
)
from stator_teleop.core.profiles import SHARPA_UNPREFIXED_JOINTS
from stator_teleop.core.types import ArmInputSample, ArmJointSample, Pose
from stator_teleop.mapping import (
    GripHysteresis,
    IncrementalArmMapper,
    JointArmMapper,
    OneEuroPoseFilter,
    openxr_to_torso_pose,
    ordered_sharpa_positions,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    quat_rotate_vec,
    quat_slerp,
)


def _axis_angle_quat(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    vec = np.asarray(axis, dtype=np.float64)
    vec = vec / np.linalg.norm(vec)
    half = 0.5 * angle_rad
    s = math.sin(half)
    return np.array([vec[0] * s, vec[1] * s, vec[2] * s, math.cos(half)])


class TestSE3:
    def test_quat_normalize_valid_and_invalid(self) -> None:
        q = quat_normalize(np.array([0.0, 3.0, 0.0, 4.0]))
        np.testing.assert_allclose(q, [0.0, 0.6, 0.0, 0.8])
        assert math.isclose(float(np.linalg.norm(q)), 1.0)

        with pytest.raises(ValueError):
            quat_normalize(np.zeros(4))
        with pytest.raises(ValueError):
            quat_normalize(np.array([1e-13, 0.0, 0.0, 0.0]))
        with pytest.raises(ValueError):
            quat_normalize(np.array([float("nan"), 0.0, 0.0, 1.0]))
        with pytest.raises(ValueError):
            quat_normalize(np.array([float("inf"), 0.0, 0.0, 1.0]))
        with pytest.raises(ValueError):
            quat_normalize(np.array([0.0, 0.0, 1.0]))

    def test_quat_conjugate_and_multiply(self) -> None:
        q = _axis_angle_quat((1.0, 2.0, -1.0), 0.75)
        identity = quat_multiply(q, quat_conjugate(q))
        np.testing.assert_allclose(identity, [0.0, 0.0, 0.0, 1.0], atol=1e-12)

        qx = _axis_angle_quat((1.0, 0.0, 0.0), math.pi / 2.0)
        qz = _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2.0)
        # Rotate (1, 0, 0) by Rz(90) -> (0, 1, 0), then Rx(90) -> (0, 0, 1).
        q_comp = quat_multiply(qx, qz)
        rotated = quat_rotate_vec(q_comp, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(rotated, [0.0, 0.0, 1.0], atol=1e-12)

        # Verify non-commutativity: Rz(90) * Rx(90) applied to (1, 0, 0) -> (0, 1, 0).
        q_rev = quat_multiply(qz, qx)
        rotated_rev = quat_rotate_vec(q_rev, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(rotated_rev, [0.0, 1.0, 0.0], atol=1e-12)

    def test_quat_rotate_vec_normalizes_input_quat(self) -> None:
        qz_scaled = 2.5 * _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2.0)
        out = quat_rotate_vec(qz_scaled, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(out, [0.0, 1.0, 0.0], atol=1e-12)

    def test_quat_slerp_hemisphere_and_linear_fallback(self) -> None:
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2.0)

        np.testing.assert_allclose(quat_slerp(q0, q1, 0.0), q0, atol=1e-12)
        np.testing.assert_allclose(quat_slerp(q0, q1, 1.0), q1, atol=1e-12)

        mid = quat_slerp(q0, q1, 0.5)
        expected_mid = _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 4.0)
        np.testing.assert_allclose(mid, expected_mid, atol=1e-12)

        # Shortest hemisphere: negated q1 represents the same rotation.
        mid_neg = quat_slerp(q0, -q1, 0.5)
        np.testing.assert_allclose(mid_neg, expected_mid, atol=1e-12)

        # Nearly identical quaternions trigger the linear fallback (dot > 0.9995).
        q_tiny = _axis_angle_quat((0.0, 1.0, 0.0), 0.01)
        assert float(np.dot(q0, q_tiny)) > 0.9995
        half_tiny = quat_slerp(q0, q_tiny, 0.5)
        expected_tiny = _axis_angle_quat((0.0, 1.0, 0.0), 0.005)
        np.testing.assert_allclose(half_tiny, expected_tiny, atol=1e-7)
        assert math.isclose(float(np.linalg.norm(half_tiny)), 1.0, rel_tol=1e-12)

        with pytest.raises(ValueError):
            quat_slerp(q0, q1, float("nan"))

    def test_openxr_to_torso_pose_parity_and_geometry(self) -> None:
        # OpenXR (+X right, +Y up, -Z forward) -> torso (+X fwd, +Y left, +Z up)
        raw = [0.2, 1.3, -0.5, 0.1, -0.2, 0.3, 0.95]
        pose = openxr_to_torso_pose(raw)
        assert pose.frame_id == "torso"
        norm = math.sqrt(0.1**2 + (-0.2) ** 2 + 0.3**2 + 0.95**2)
        assert 0.9 <= norm <= 1.1
        np.testing.assert_allclose(pose.position(), [0.5, -0.2, 1.3])
        np.testing.assert_allclose(
            pose.quaternion_xyzw(),
            [-0.3 / norm, -0.1 / norm, -0.2 / norm, 0.95 / norm],
        )

        # Basis consistency: M * (R_xr * v_xr) == R_torso * (M * v_xr).
        basis_m = np.array(
            [
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        v_xr = np.array([0.4, -0.7, 1.2])
        q_xr = quat_normalize(np.array(raw[3:]))
        lhs = basis_m @ quat_rotate_vec(q_xr, v_xr)
        rhs = quat_rotate_vec(pose.quaternion_xyzw(), basis_m @ v_xr)
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)

        custom = openxr_to_torso_pose(raw, frame_id="head")
        assert custom.frame_id == "head"

    @pytest.mark.parametrize(
        "bad_raw",
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # len 6
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # len 8
            [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # non-finite
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.89],  # norm < 0.9
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.11],  # norm > 1.1
        ],
    )
    def test_openxr_to_torso_pose_rejects_invalid(self, bad_raw: list[float]) -> None:
        with pytest.raises(ValueError):
            openxr_to_torso_pose(bad_raw)


class TestOneEuroPoseFilter:
    def test_passthrough_when_disabled_or_first_or_nonpositive_dt(self) -> None:
        disabled = OneEuroPoseFilter(
            OneEuroConfig(min_cutoff=0.0, beta=0.5, d_cutoff=1.0)
        )
        p0 = Pose("torso", 0.0, 0.0, 0.0)
        p1 = Pose("torso", 1.0, -2.0, 3.0, *_axis_angle_quat((0.0, 0.0, 1.0), 0.7))
        assert disabled.filter(p0, 0.0) == p0
        assert disabled.filter(p1, 0.02) == p1

        filt = OneEuroPoseFilter(OneEuroConfig(min_cutoff=1.0, beta=0.5, d_cutoff=1.0))
        first = filt.filter(p0, 0.02)
        assert first == p0

        # Non-positive dt resets state directly to incoming pose.
        jump = filt.filter(p1, 0.0)
        np.testing.assert_allclose(jump.position(), p1.position())
        np.testing.assert_allclose(jump.quaternion_xyzw(), p1.quaternion_xyzw())

    def test_smoothing_formula_and_reset(self) -> None:
        cfg = OneEuroConfig(min_cutoff=1.0, beta=0.5, d_cutoff=1.0)
        filt = OneEuroPoseFilter(cfg)
        dt = 0.02

        p0 = Pose("torso", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        q1 = _axis_angle_quat((0.0, 0.0, 1.0), 0.6)
        # Pass negated quaternion to confirm antipodal invariance in angular speed + slerp.
        p1 = Pose.from_arrays("torso", np.array([0.2, 0.0, 0.0]), -q1)

        assert filt.filter(p0, dt) == p0
        out = filt.filter(p1, dt)

        def alpha(cutoff: float) -> float:
            return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

        d_alpha = alpha(cfg.d_cutoff)
        expected_vel = d_alpha * (0.2 / dt)
        expected_p_alpha = alpha(cfg.min_cutoff + cfg.beta * expected_vel)
        expected_x = expected_p_alpha * 0.2

        expected_ang_speed = d_alpha * (0.6 / dt)
        expected_q_alpha = alpha(cfg.min_cutoff + cfg.beta * expected_ang_speed)
        expected_q = quat_slerp(np.array([0.0, 0.0, 0.0, 1.0]), q1, expected_q_alpha)

        assert 0.0 < out.x < 0.2
        np.testing.assert_allclose(out.position(), [expected_x, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(out.quaternion_xyzw(), expected_q, atol=1e-12)

        # Reset restores first-sample passthrough.
        filt.reset()
        after_reset = filt.filter(p1, dt)
        np.testing.assert_allclose(after_reset.position(), p1.position(), atol=1e-12)

    def test_invalid_config_raises(self) -> None:
        with pytest.raises(ValueError):
            OneEuroPoseFilter(OneEuroConfig(min_cutoff=1.0, beta=-0.1, d_cutoff=1.0))
        with pytest.raises(ValueError):
            OneEuroPoseFilter(OneEuroConfig(min_cutoff=1.0, beta=0.5, d_cutoff=0.0))


class TestGripHysteresis:
    def test_hysteresis_requires_initial_release_and_respects_deadband(self) -> None:
        grip = GripHysteresis(low=0.35, high=0.65, stale_timeout_s=0.2)
        assert grip.gripped is False
        assert grip.grip_released is False

        # Squeezing before initial release must NOT engage.
        assert grip.update(0.9, 1.00) is False
        assert grip.grip_released is False

        # Release below low threshold arms clutch.
        assert grip.update(0.35, 1.05) is False
        assert grip.grip_released is True

        # Deadband while released stays disengaged.
        assert grip.update(0.50, 1.10) is False
        assert grip.grip_released is True

        # Squeeze at/above high engages.
        assert grip.update(0.65, 1.15) is True
        assert grip.gripped is True

        # Deadband while engaged retains grip.
        assert grip.update(0.40, 1.20) is True

        # Releasing below low disengages and keeps grip_released=True.
        assert grip.update(0.20, 1.25) is False
        assert grip.grip_released is True

    def test_stale_gap_invalid_values_and_mark_stale_reset_both(self) -> None:
        grip = GripHysteresis(low=0.35, high=0.65, stale_timeout_s=0.2)
        assert grip.update(0.0, 1.0) is False
        assert grip.update(0.9, 1.1) is True

        # Exact boundary (gap == 0.2) is NOT stale.
        assert grip.update(0.9, 1.3) is True

        # Gap > 0.2 resets both flags; holding high must NOT re-engage.
        assert grip.update(0.9, 1.55) is False
        assert grip.grip_released is False

        # Releasing after stale gap re-arms, then high engages again.
        assert grip.update(0.1, 1.60) is False
        assert grip.grip_released is True
        assert grip.update(0.8, 1.65) is True

        # Invalid value outside [0, 1] or NaN resets both.
        assert grip.update(1.2, 1.70) is False
        assert grip.grip_released is False
        assert grip.update(0.8, 1.75) is False

        assert grip.update(0.1, 1.80) is False
        assert grip.update(0.8, 1.85) is True
        assert grip.update(float("nan"), 1.90) is False
        assert grip.grip_released is False

        # mark_stale() also forces release before re-engage.
        assert grip.update(0.0, 1.95) is False
        assert grip.update(0.8, 2.00) is True
        grip.mark_stale()
        assert grip.gripped is False
        assert grip.grip_released is False
        assert grip.update(0.8, 2.05) is False


class TestIncrementalArmMapper:
    def test_anchor_capture_scaling_and_non_identity_base_rotation(self) -> None:
        # 90 deg yaw about +Z: operator +X maps to base +Y; operator +Y maps to base -X.
        q_base = tuple(
            float(v) for v in _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2.0)
        )
        cfg = ArmMappingConfig(
            operator_frame="torso",
            position_scale=0.5,
            input_timeout_s=0.2,
            one_euro=OneEuroConfig(min_cutoff=0.0),  # pass-through for exact math check
            base_rotation_xyzw=q_base,
        )
        mapper = IncrementalArmMapper(cfg, base_frame="robot_base")
        assert mapper.state == "clutched"

        op0 = Pose("torso", 1.0, 2.0, 3.0, *_axis_angle_quat((1.0, 0.0, 0.0), 0.2))
        robot0 = Pose(
            "robot_base", 0.3, -0.4, 0.5, *_axis_angle_quat((0.0, 1.0, 0.0), 0.4)
        )
        sample0 = ArmInputSample(side="left", pose=op0, gripped=True, stamp_s=10.0)

        # Clutched returns None.
        assert mapper.step(sample0, robot0, now_s=10.01) is None

        # Aligning without robot_pose waits in aligning.
        mapper.begin_align()
        assert mapper.state == "aligning"
        assert mapper.step(sample0, None, now_s=10.01) is None
        assert mapper.state == "aligning"

        # Aligning with valid robot_pose captures anchor and returns robot_ref.
        anchor_out = mapper.step(sample0, robot0, now_s=10.02)
        assert mapper.state == "engaged"
        assert anchor_out is not None
        assert anchor_out.frame_id == "robot_base"
        np.testing.assert_allclose(anchor_out.position(), robot0.position(), atol=1e-12)
        np.testing.assert_allclose(
            anchor_out.quaternion_xyzw(), robot0.quaternion_xyzw(), atol=1e-12
        )

        # Operator moves +0.4 in X and rotates +90 deg about operator X.
        # Under R_b = Rz(+90 deg):
        #   dp_base = 0.5 * Rz(90) * [0.4, 0, 0] = [0.0, 0.2, 0.0]
        #   dq_op = Rx(+90 deg) => R_b * dq_op * R_b^-1 = Ry(+90 deg)
        dq_op = _axis_angle_quat((1.0, 0.0, 0.0), math.pi / 2.0)
        q_op1 = quat_multiply(dq_op, op0.quaternion_xyzw())
        op1 = Pose.from_arrays(
            "torso", op0.position() + np.array([0.4, 0.0, 0.0]), q_op1
        )
        sample1 = ArmInputSample(side="left", pose=op1, gripped=True, stamp_s=10.04)

        # Robot pose is optional once engaged.
        target = mapper.step(sample1, None, now_s=10.05)
        assert target is not None
        assert target.frame_id == "robot_base"
        np.testing.assert_allclose(target.position(), [0.3, -0.2, 0.5], atol=1e-12)

        expected_dq_base = _axis_angle_quat((0.0, 1.0, 0.0), math.pi / 2.0)
        expected_q = quat_multiply(expected_dq_base, robot0.quaternion_xyzw())
        # Compare up to quaternion sign.
        assert abs(
            float(np.dot(target.quaternion_xyzw(), expected_q))
        ) == pytest.approx(1.0, abs=1e-12)

    def test_timeout_and_invalid_samples_pause_mapper(self) -> None:
        cfg = ArmMappingConfig(
            operator_frame="torso",
            position_scale=1.0,
            input_timeout_s=0.2,
            one_euro=OneEuroConfig(min_cutoff=1.0, beta=0.5, d_cutoff=1.0),
        )
        mapper = IncrementalArmMapper(cfg, base_frame="torso")
        robot0 = Pose("torso", 0.0, 0.0, 0.5)
        op0 = Pose("torso", 0.1, 0.2, 0.3)

        mapper.begin_align()
        s0 = ArmInputSample(side="right", pose=op0, gripped=True, stamp_s=5.0)
        assert mapper.step(s0, robot0, now_s=5.05) is not None
        assert mapper.state == "engaged"

        # Expired sample pauses mapper.
        assert mapper.step(s0, robot0, now_s=5.25) is None
        assert mapper.state == "paused"

        # Wrong frame pauses from aligning.
        mapper.begin_align()
        wrong_frame = ArmInputSample(
            side="right", pose=Pose("world", 0.1, 0.2, 0.3), gripped=True, stamp_s=6.0
        )
        assert mapper.step(wrong_frame, robot0, now_s=6.01) is None
        assert mapper.state == "paused"

        # Future timestamp (now_s < stamp_s) pauses.
        mapper.begin_align()
        future_sample = ArmInputSample(
            side="right", pose=op0, gripped=True, stamp_s=7.0
        )
        assert mapper.step(future_sample, robot0, now_s=6.99) is None
        assert mapper.state == "paused"

        # Invalid pose (NaN) pauses.
        mapper.begin_align()
        nan_sample = ArmInputSample(
            side="right",
            pose=Pose("torso", float("nan"), 0.0, 0.0),
            gripped=True,
            stamp_s=8.0,
        )
        assert mapper.step(nan_sample, robot0, now_s=8.01) is None
        assert mapper.state == "paused"

        # None sample pauses.
        mapper.begin_align()
        assert mapper.step(None, robot0, now_s=9.0) is None
        assert mapper.state == "paused"

    def test_cached_sample_preserves_one_euro_state(self) -> None:
        cfg = ArmMappingConfig(
            operator_frame="torso",
            position_scale=1.0,
            input_timeout_s=0.2,
            one_euro=OneEuroConfig(min_cutoff=1.0, beta=0.0, d_cutoff=1.0),
        )
        mapper = IncrementalArmMapper(cfg, base_frame="torso")
        robot0 = Pose("torso", 0.0, 0.0, 0.0)
        mapper.begin_align()

        s0 = ArmInputSample(
            side="left", pose=Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=1.00
        )
        assert mapper.step(s0, robot0, now_s=1.00) is not None

        s1 = ArmInputSample(
            side="left", pose=Pose("torso", 1.0, 0.0, 0.0), gripped=True, stamp_s=1.02
        )
        t1 = mapper.step(s1, None, now_s=1.02)
        assert t1 is not None
        assert 0.0 < t1.x < 1.0

        # Passing the exact same cached sample on the next control tick keeps the smoothed value.
        t1_cached = mapper.step(s1, None, now_s=1.04)
        assert t1_cached == t1


class TestSharpaMapping:
    def test_canonical_and_shuffled_ordering_no_clamping(self) -> None:
        values = [float(i) * 0.25 - 2.0 for i in range(22)]
        shuffled_names = list(reversed(SHARPA_UNPREFIXED_JOINTS))
        shuffled_vals = list(reversed(values))

        out = ordered_sharpa_positions(shuffled_names, shuffled_vals)
        assert out == tuple(values)
        assert all(isinstance(v, float) for v in out)

    def test_prefixed_names_and_side_matching(self) -> None:
        values = [float(i) * 0.1 for i in range(22)]
        left_names = [f"left_{n}" for n in SHARPA_UNPREFIXED_JOINTS]
        right_names = [f"right_{n}" for n in SHARPA_UNPREFIXED_JOINTS]

        assert ordered_sharpa_positions(left_names, values, side="left") == tuple(
            values
        )
        assert ordered_sharpa_positions(right_names, values, side="right") == tuple(
            values
        )
        assert ordered_sharpa_positions(left_names, values, side=None) == tuple(values)
        assert ordered_sharpa_positions(right_names, values, side=None) == tuple(values)

        # Prefix mismatch against explicit side must fail.
        with pytest.raises(ValueError):
            ordered_sharpa_positions(right_names, values, side="left")

    def test_numbered_joint_names(self) -> None:
        values = [float(i) * 0.05 for i in range(22)]
        numbered = [f"joint_{i}" for i in range(22)]
        rev_names = list(reversed(numbered))
        rev_vals = list(reversed(values))

        assert ordered_sharpa_positions(rev_names, rev_vals) == tuple(values)
        prefixed = [f"left_{n}" for n in rev_names]
        assert ordered_sharpa_positions(prefixed, rev_vals, side="left") == tuple(
            values
        )

    def test_error_cases(self) -> None:
        valid_names = list(SHARPA_UNPREFIXED_JOINTS)
        valid_vals = [0.0] * 22

        with pytest.raises(ValueError):
            ordered_sharpa_positions(valid_names[:-1], valid_vals[:-1])
        with pytest.raises(ValueError):
            ordered_sharpa_positions(valid_names, valid_vals[:-1])
        with pytest.raises(ValueError):
            ordered_sharpa_positions(valid_names, valid_vals, side="middle")  # type: ignore[arg-type]

        bad_nan = list(valid_vals)
        bad_nan[5] = float("nan")
        with pytest.raises(ValueError):
            ordered_sharpa_positions(valid_names, bad_nan)

        bad_inf = list(valid_vals)
        bad_inf[3] = float("inf")
        with pytest.raises(ValueError):
            ordered_sharpa_positions(valid_names, bad_inf)

        dup_names = list(valid_names)
        dup_names[-1] = dup_names[0]
        with pytest.raises(ValueError):
            ordered_sharpa_positions(dup_names, valid_vals)

        unknown_names = list(valid_names)
        unknown_names[0] = "not_a_joint"
        with pytest.raises(ValueError):
            ordered_sharpa_positions(unknown_names, valid_vals)

        partial_prefix = list(valid_names)
        partial_prefix[0] = f"left_{partial_prefix[0]}"
        with pytest.raises(ValueError):
            ordered_sharpa_positions(partial_prefix, valid_vals, side="left")


class TestJointArmMapperRelativeMode:
    def test_relative_engage_anchoring_sensitivity_and_max_delta(self) -> None:
        cfg = JointArmMappingConfig(
            mode="relative",
            joint_sensitivity=(0.5, 1.0, 2.0),
            max_relative_delta_rad=(0.4, 0.3, 0.5),
            one_euro=OneEuroConfig(min_cutoff=0.0),
            start_align_tol_rad=0.01,
        )
        mapper = JointArmMapper(cfg, dof=3)
        assert mapper.state == "clutched"

        # Leader is far from robot pose — relative mode must engage immediately at robot pose.
        leader0 = (2.0, -1.5, 3.0)
        robot0 = (0.1, 0.2, -0.3)
        s0 = ArmJointSample(side="left", positions=leader0, gripped=True, stamp_s=10.0)

        assert mapper.step(s0, robot0, now_s=10.0) is None

        mapper.begin_align()
        assert mapper.step(s0, None, now_s=10.0) is None
        assert mapper.state == "aligning"

        out0 = mapper.step(s0, robot0, now_s=10.01)
        assert mapper.state == "engaged"
        assert out0 == pytest.approx(robot0, abs=1e-12)
        assert mapper.last_align_error_rad == 0.0

        # Move leader: raw_delta = (+0.4, -0.5, +0.4)
        # scaled = (+0.2, -0.5, +0.8)
        # clipped by max_relative_delta = (+0.2, -0.3, +0.5)
        # desired = robot0 + clipped = (0.3, -0.1, 0.2)
        leader1 = (2.4, -2.0, 3.4)
        s1 = ArmJointSample(side="left", positions=leader1, gripped=True, stamp_s=10.05)
        out1 = mapper.step(s1, None, now_s=10.05)
        assert out1 == pytest.approx((0.3, -0.1, 0.2), abs=1e-12)

    def test_relative_escape_only_soft_limit_clamping(self) -> None:
        cfg = JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=0.0),
        )
        # Joint 0 soft limits [-1.0, 1.0]; joint 1 soft limits [-1.0, 1.0]
        mapper = JointArmMapper(cfg, dof=2, joint_limits=((-1.0, 1.0), (-1.0, 1.0)))
        mapper.begin_align()

        # Robot starts outside upper limit on joint 0 (1.20 > 1.0) and below lower limit on joint 1 (-1.15 < -1.0)
        robot0 = (1.20, -1.15)
        s0 = ArmJointSample(
            side="left", positions=(0.0, 0.0), gripped=True, stamp_s=1.0
        )
        out0 = mapper.step(s0, robot0, now_s=1.0)
        assert out0 == pytest.approx((1.20, -1.15), abs=1e-12)

        # Pushing further outward is blocked at current position (no snap inward either)
        s_out = ArmJointSample(
            side="left", positions=(0.10, -0.10), gripped=True, stamp_s=1.05
        )
        out_blocked = mapper.step(s_out, None, now_s=1.05)
        assert out_blocked == pytest.approx((1.20, -1.15), abs=1e-12)

        # Retreating inward moves smoothly without snapping
        s_in = ArmJointSample(
            side="left", positions=(-0.05, 0.05), gripped=True, stamp_s=1.10
        )
        out_retreat = mapper.step(s_in, None, now_s=1.10)
        assert out_retreat == pytest.approx((1.15, -1.10), abs=1e-12)

        # Trying to push back out past the new retreated position is blocked at (1.15, -1.10)
        s_back_out = ArmJointSample(
            side="left", positions=(-0.01, 0.01), gripped=True, stamp_s=1.15
        )
        out_ratchet = mapper.step(s_back_out, None, now_s=1.15)
        assert out_ratchet == pytest.approx((1.15, -1.10), abs=1e-12)

        # Once back inside [-1.0, 1.0], standard clamping applies
        s_inside = ArmJointSample(
            side="left", positions=(-0.50, 0.50), gripped=True, stamp_s=1.20
        )
        out_inside = mapper.step(s_inside, None, now_s=1.20)
        assert out_inside == pytest.approx((0.70, -0.65), abs=1e-12)

        s_exceed = ArmJointSample(
            side="left", positions=(0.50, -0.50), gripped=True, stamp_s=1.25
        )
        out_clamped = mapper.step(s_exceed, None, now_s=1.25)
        assert out_clamped == pytest.approx((1.0, -1.0), abs=1e-12)

    def test_relative_velocity_slew_clamp(self) -> None:
        cfg = JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=0.0),
            max_target_velocity_rad_s=1.0,
        )
        mapper = JointArmMapper(cfg, dof=2)
        mapper.begin_align()

        s0 = ArmJointSample(
            side="left", positions=(0.0, 0.0), gripped=True, stamp_s=2.0
        )
        assert mapper.step(s0, (0.0, 0.0), now_s=2.0) == pytest.approx((0.0, 0.0))

        # Big 1.0 rad step over dt=0.1s -> clamped to max_step = 1.0 * 0.1 = 0.1 rad
        s1 = ArmJointSample(
            side="left", positions=(1.0, -1.0), gripped=True, stamp_s=2.1
        )
        out1 = mapper.step(s1, None, now_s=2.1)
        assert out1 == pytest.approx((0.1, -0.1), abs=1e-12)

        # Next 0.1s tick advances another 0.1 rad toward target
        s2 = ArmJointSample(
            side="left", positions=(1.0, -1.0), gripped=True, stamp_s=2.2
        )
        out2 = mapper.step(s2, None, now_s=2.2)
        assert out2 == pytest.approx((0.2, -0.2), abs=1e-12)

    def test_per_joint_max_target_velocities_elementwise_clamping(self) -> None:
        # 7-DOF Franka-like profile: J1-J4 conservative, wrist J5-J7 fast
        cfg = JointArmMappingConfig(
            mode="relative",
            one_euro=None,
            max_target_velocity_rad_s=0.1,  # ignored when vector is set
            max_target_velocities_rad_s=(0.8, 0.8, 1.0, 1.0, 2.0, 2.0, 3.0),
        )
        mapper = JointArmMapper(cfg, dof=7)
        mapper.begin_align()

        zeros = (0.0,) * 7
        assert mapper.step(
            ArmJointSample("left", zeros, True, 1.0), zeros, now_s=1.0
        ) == pytest.approx(zeros, abs=1e-12)

        # Over dt=0.1s: J1 asks for 0.28 rad (2.8 rad/s -> clamped to 0.08 rad),
        # while J7 asks for 0.28 rad (2.8 rad/s <= 3.0 rad/s -> tracks freely at 0.28 rad).
        # J2 asks for -0.15 rad (-> clamped to -0.08), J5 asks for 0.19 rad (-> free).
        target_step = (0.28, -0.15, 0.05, -0.20, 0.19, -0.25, 0.28)
        out = mapper.step(
            ArmJointSample("left", target_step, True, 1.1), None, now_s=1.1
        )
        assert out == pytest.approx(
            (0.08, -0.08, 0.05, -0.10, 0.19, -0.20, 0.28), abs=1e-12
        )
        assert mapper.slew_clamped is True

        # Entry == 0.0 leaves that joint completely unclamped without setting slew_clamped.
        mixed_cfg = JointArmMappingConfig(
            mode="absolute",
            start_align_tol_rad=0.25,
            one_euro=None,
            max_target_velocities_rad_s=(0.8, 0.0),
        )
        mixed_mapper = JointArmMapper(mixed_cfg, dof=2)
        mixed_mapper.begin_align()
        assert mixed_mapper.step(
            ArmJointSample("left", (0.0, 0.0), True, 2.0), (0.0, 0.0), now_s=2.0
        ) == pytest.approx((0.0, 0.0), abs=1e-12)
        # J1 within 0.8*0.1=0.08 limit, J2 jumps 2.5 rad (unclamped because limit==0.0)
        out_mixed = mixed_mapper.step(
            ArmJointSample("left", (0.05, 2.5), True, 2.1), None, now_s=2.1
        )
        assert out_mixed == pytest.approx((0.05, 2.5), abs=1e-12)
        assert mixed_mapper.slew_clamped is False

        # All-zero vector disables velocity clamping completely (overrides scalar).
        zero_vec_mapper = JointArmMapper(
            JointArmMappingConfig(
                mode="relative",
                one_euro=None,
                max_target_velocity_rad_s=0.1,
                max_target_velocities_rad_s=(0.0, 0.0),
            ),
            dof=2,
        )
        zero_vec_mapper.begin_align()
        zero_vec_mapper.step(
            ArmJointSample("left", (0.0, 0.0), True, 3.0), (0.0, 0.0), now_s=3.0
        )
        out_zero_vec = zero_vec_mapper.step(
            ArmJointSample("left", (1.5, -1.5), True, 3.1), None, now_s=3.1
        )
        assert out_zero_vec == pytest.approx((1.5, -1.5), abs=1e-12)
        assert zero_vec_mapper.slew_clamped is False

    def test_relative_clutch_release_reanchors_without_jump(self) -> None:
        cfg = JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=0.0),
        )
        mapper = JointArmMapper(cfg, dof=2)
        mapper.begin_align()

        # First engage at robot=(0.5, -0.5), leader=(0.0, 0.0)
        s0 = ArmJointSample(
            side="left", positions=(0.0, 0.0), gripped=True, stamp_s=1.0
        )
        assert mapper.step(s0, (0.5, -0.5), now_s=1.0) == pytest.approx((0.5, -0.5))

        s1 = ArmJointSample(
            side="left", positions=(0.2, -0.1), gripped=True, stamp_s=1.05
        )
        assert mapper.step(s1, None, now_s=1.05) == pytest.approx((0.7, -0.6))

        # Clutch release -> operator repositions GELLO far away -> re-engage at new robot pose
        mapper.set_clutched()
        assert mapper.state == "clutched"
        mapper.begin_align()

        s_reposition = ArmJointSample(
            side="left", positions=(2.5, -1.8), gripped=True, stamp_s=2.0
        )
        # Re-anchor at robot=(0.7, -0.6) -> zero jump!
        out_re = mapper.step(s_reposition, (0.7, -0.6), now_s=2.0)
        assert mapper.state == "engaged"
        assert out_re == pytest.approx((0.7, -0.6), abs=1e-12)

        # Subsequent small move tracks from new anchor
        s_after = ArmJointSample(
            side="left", positions=(2.6, -1.9), gripped=True, stamp_s=2.05
        )
        assert mapper.step(s_after, None, now_s=2.05) == pytest.approx(
            (0.8, -0.7), abs=1e-12
        )

        # set_paused() and reset() also clear anchors
        mapper.set_paused()
        mapper.begin_align()
        s_pause_re = ArmJointSample(
            side="left", positions=(-1.0, 1.0), gripped=True, stamp_s=3.0
        )
        assert mapper.step(s_pause_re, (0.8, -0.7), now_s=3.0) == pytest.approx(
            (0.8, -0.7), abs=1e-12
        )

        mapper.reset()
        mapper.begin_align()
        s_reset_re = ArmJointSample(
            side="left", positions=(4.0, -4.0), gripped=True, stamp_s=4.0
        )
        assert mapper.step(s_reset_re, (0.8, -0.7), now_s=4.0) == pytest.approx(
            (0.8, -0.7), abs=1e-12
        )

    def test_relative_config_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            JointArmMapper(
                JointArmMappingConfig(mode="bogus"),  # type: ignore[arg-type]
                dof=3,
            )
        with pytest.raises(ValueError, match="joint_sensitivity"):
            JointArmMapper(
                JointArmMappingConfig(mode="relative", joint_sensitivity=(1.0, 1.0)),
                dof=3,
            )
        with pytest.raises(ValueError, match="max_relative_delta_rad"):
            JointArmMapper(
                JointArmMappingConfig(
                    mode="relative", max_relative_delta_rad=(1.0, -0.1, 1.0)
                ),
                dof=3,
            )
        with pytest.raises(ValueError, match="max_target_velocity_rad_s"):
            JointArmMapper(
                JointArmMappingConfig(mode="relative", max_target_velocity_rad_s=-0.5),
                dof=3,
            )
        with pytest.raises(ValueError, match="max_target_velocities_rad_s"):
            JointArmMapper(
                JointArmMappingConfig(
                    mode="relative", max_target_velocities_rad_s=(0.8, 1.0)
                ),
                dof=3,
            )
        with pytest.raises(ValueError, match="max_target_velocities_rad_s"):
            JointArmMapper(
                JointArmMappingConfig(
                    mode="relative", max_target_velocities_rad_s=(0.8, -0.1, 1.0)
                ),
                dof=3,
            )
        with pytest.raises(ValueError, match="max_target_velocities_rad_s"):
            JointArmMapper(
                JointArmMappingConfig(
                    mode="relative",
                    max_target_velocities_rad_s=(0.8, float("nan"), 1.0),
                ),
                dof=3,
            )
        with pytest.raises(ValueError, match="min_cutoff"):
            JointArmMapper(
                JointArmMappingConfig(
                    mode="relative", one_euro=OneEuroConfig(min_cutoff=float("nan"))
                ),
                dof=2,
            )

    @pytest.mark.parametrize(
        "one_euro_cfg",
        [None, OneEuroConfig(min_cutoff=0.0)],
        ids=["one_euro_none", "min_cutoff_zero"],
    )
    def test_one_euro_disabled_has_zero_step_lag_relative_and_absolute(
        self, one_euro_cfg: OneEuroConfig | None
    ) -> None:
        rel_mapper = JointArmMapper(
            JointArmMappingConfig(mode="relative", one_euro=one_euro_cfg),
            dof=2,
        )
        rel_mapper.begin_align()
        q0 = rel_mapper.step(
            ArmJointSample("left", (1.0, -0.5), True, 1.0),
            robot_joints=(0.2, 0.3),
            now_s=1.0,
        )
        assert q0 == pytest.approx((0.2, 0.3), abs=1e-12)
        assert rel_mapper.state == "engaged"

        q1 = rel_mapper.step(
            ArmJointSample("left", (1.35, -0.75), True, 1.01),
            robot_joints=(0.2, 0.3),
            now_s=1.01,
        )
        assert q1 == pytest.approx((0.55, 0.05), abs=1e-12)

        rel_mapper.reset()
        assert rel_mapper.state == "clutched"

        abs_mapper = JointArmMapper(
            JointArmMappingConfig(
                mode="absolute",
                start_align_tol_rad=0.25,
                one_euro=one_euro_cfg,
            ),
            dof=2,
        )
        abs_mapper.begin_align()
        a0 = abs_mapper.step(
            ArmJointSample("left", (0.0, 0.0), True, 2.0),
            robot_joints=(0.0, 0.0),
            now_s=2.0,
        )
        assert a0 == pytest.approx((0.0, 0.0), abs=1e-12)
        a1 = abs_mapper.step(
            ArmJointSample("left", (0.4, -0.3), True, 2.01),
            robot_joints=(0.0, 0.0),
            now_s=2.01,
        )
        assert a1 == pytest.approx((0.4, -0.3), abs=1e-12)

        # Contrast: default enabled One-Euro (2.0 Hz) visibly lags a 10ms step.
        filtered_mapper = JointArmMapper(
            JointArmMappingConfig(mode="absolute", start_align_tol_rad=0.25),
            dof=2,
        )
        filtered_mapper.begin_align()
        filtered_mapper.step(
            ArmJointSample("left", (0.0, 0.0), True, 2.0),
            robot_joints=(0.0, 0.0),
            now_s=2.0,
        )
        f1 = filtered_mapper.step(
            ArmJointSample("left", (0.4, -0.3), True, 2.01),
            robot_joints=(0.0, 0.0),
            now_s=2.01,
        )
        assert f1 is not None
        assert f1[0] < 0.35
