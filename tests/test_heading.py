from __future__ import annotations

import math

import numpy as np
import pytest

from stator_teleop.core import Pose
from stator_teleop.mapping import (
    PicoHeadingCalibrator,
    quat_multiply,
    quat_rotate_vec,
)


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _quat_from_pitch(pitch_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * pitch_rad
    return (0.0, math.sin(half), 0.0, math.cos(half))


class TestPicoHeadingCalibrator:
    def test_initial_calibration_recalibration_and_reset_lifecycle(self) -> None:
        cal = PicoHeadingCalibrator()
        assert cal.state == "uncalibrated"
        assert cal.ready is False
        assert cal.active_key == "A"
        assert cal.rotation_xyzw is None

        with pytest.raises(RuntimeError, match="not ready"):
            cal.transform_pose(Pose("torso", 1.0, 0.0, 0.0))

        # Idle first frame -> no event
        head_90 = _quat_from_yaw(math.pi / 2.0)
        assert cal.observe(False, False, (0.0, 0.0), head_90) is None
        assert cal.state == "uncalibrated"

        # Pressing B before initial A calibration is rejected
        assert cal.observe(False, True, (0.0, 0.0), head_90) == "first_a_required"
        assert cal.state == "uncalibrated"
        assert cal.observe(False, False, (0.0, 0.0), head_90) is None

        # Pressing A with neutral grips and valid head captures -90 deg yaw
        assert (
            cal.observe(True, False, (0.1, 0.2), head_90) == "captured_release_button"
        )
        assert cal.state == "awaiting_release"
        assert cal.ready is False
        assert cal.rotation_xyzw == pytest.approx(
            (0.0, 0.0, math.sin(-math.pi / 4.0), math.cos(-math.pi / 4.0)),
            abs=1e-9,
        )

        # Staying held on A keeps waiting for release
        assert cal.observe(True, False, (0.0, 0.0), head_90) is None
        assert cal.state == "awaiting_release"

        # Releasing A while grip is held does not yet transition to ready
        assert cal.observe(False, False, (0.5, 0.0), head_90) is None
        assert cal.state == "awaiting_release"

        # Once button and grips are released -> ready, active_key switches to B
        assert cal.observe(False, False, (0.0, 0.0), head_90) == "ready"
        assert cal.state == "ready"
        assert cal.ready is True
        assert cal.active_key == "B"

        # Steady frames while ready emit None (including pressing A)
        assert cal.observe(False, False, (0.0, 0.0), head_90) is None
        assert cal.observe(True, False, (0.0, 0.0), head_90) is None
        assert cal.observe(False, False, (0.0, 0.0), head_90) is None
        assert cal.ready is True

        # Rising edge of B while ready clears yaw and enters recalibration
        head_neg45 = _quat_from_yaw(-math.pi / 4.0)
        assert cal.observe(False, True, (0.0, 0.0), head_neg45) == "recalibrating"
        assert cal.state == "uncalibrated"
        assert cal.ready is False
        assert cal.active_key == "B"
        assert cal.rotation_xyzw is None

        # Release B, then press B again to capture new heading
        assert cal.observe(False, False, (0.0, 0.0), head_neg45) is None
        assert (
            cal.observe(False, True, (0.0, 0.0), head_neg45)
            == "captured_release_button"
        )
        assert cal.state == "awaiting_release"
        assert cal.rotation_xyzw == pytest.approx(
            (0.0, 0.0, math.sin(math.pi / 8.0), math.cos(math.pi / 8.0)),
            abs=1e-9,
        )
        assert cal.observe(False, False, (0.0, 0.0), head_neg45) == "ready"
        assert cal.ready is True

        # reset() returns to initial uncalibrated A state
        cal.reset()
        assert cal.state == "uncalibrated"
        assert cal.ready is False
        assert cal.active_key == "A"
        assert cal.rotation_xyzw is None

    def test_rejects_a_held_at_start_until_released_and_repressed(self) -> None:
        cal = PicoHeadingCalibrator()
        head = _quat_from_yaw(0.3)

        # First frame with A already held -> suppressed
        assert cal.observe(True, False, (0.0, 0.0), head) == "a_held_at_start"
        assert cal.state == "uncalibrated"
        # Continuing to hold A emits nothing
        assert cal.observe(True, False, (0.0, 0.0), head) is None
        # Release A
        assert cal.observe(False, False, (0.0, 0.0), head) is None
        # Press A again -> succeeds
        assert cal.observe(True, False, (0.0, 0.0), head) == "captured_release_button"
        assert cal.observe(False, False, (0.0, 0.0), head) == "ready"
        assert cal.ready is True

    def test_rejects_held_or_invalid_grips_and_invalid_head_orientations(self) -> None:
        cal = PicoHeadingCalibrator(
            grip_neutral_threshold=0.35, min_horizontal_forward=0.25
        )
        head_ok = _quat_from_yaw(0.0)
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None

        # Grip above threshold
        assert cal.observe(True, False, (0.4, 0.0), head_ok) == "grips_held"
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None

        # Negative or non-finite grip
        assert cal.observe(True, False, (-0.1, 0.0), head_ok) == "grips_held"
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None
        assert cal.observe(True, False, (float("nan"), 0.0), head_ok) == "grips_held"
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None

        # None or malformed head orientation
        assert cal.observe(True, False, (0.0, 0.0), None) == "invalid_head"
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None
        assert (
            cal.observe(True, False, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)) == "invalid_head"
        )
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None

        # Head pitched nearly straight up (+85 deg -> cos(85 deg) ~ 0.087 < 0.25)
        head_pitched_up = _quat_from_pitch(math.radians(85.0))
        assert cal.observe(True, False, (0.0, 0.0), head_pitched_up) == "invalid_head"
        assert cal.state == "uncalibrated"

        # Moderate pitch (+45 deg -> cos(45 deg) ~ 0.707 >= 0.25) succeeds
        assert cal.observe(False, False, (0.0, 0.0), head_ok) is None
        head_pitched_yawed = quat_multiply(
            np.array(_quat_from_yaw(math.pi / 2.0)),
            np.array(_quat_from_pitch(math.radians(45.0))),
        )
        assert (
            cal.observe(True, False, (0.35, 0.0), head_pitched_yawed)
            == "captured_release_button"
        )
        assert cal.observe(False, False, (0.0, 0.0), head_pitched_yawed) == "ready"
        assert cal.rotation_xyzw == pytest.approx(
            (0.0, 0.0, math.sin(-math.pi / 4.0), math.cos(-math.pi / 4.0)),
            abs=1e-6,
        )

    @pytest.mark.parametrize("yaw_deg", [0.0, 45.0, 90.0, -90.0, 180.0, -135.0])
    def test_transform_pose_aligns_heading_to_plus_x_preserving_z(
        self, yaw_deg: float
    ) -> None:
        yaw = math.radians(yaw_deg)
        head_q = _quat_from_yaw(yaw)
        cal = PicoHeadingCalibrator()
        assert cal.observe(False, False, (0.0, 0.0), head_q) is None
        assert cal.observe(True, False, (0.0, 0.0), head_q) == "captured_release_button"
        assert cal.observe(False, False, (0.0, 0.0), head_q) == "ready"

        # A controller 0.5m in front of the operator, 0.2m to the left, at z=1.1m,
        # oriented with the operator's heading:
        local_pos = np.array([0.5, 0.2, 1.1], dtype=np.float64)
        world_pos = quat_rotate_vec(np.array(head_q, dtype=np.float64), local_pos)
        pose = Pose(
            frame_id="torso",
            x=float(world_pos[0]),
            y=float(world_pos[1]),
            z=float(world_pos[2]),
            qx=head_q[0],
            qy=head_q[1],
            qz=head_q[2],
            qw=head_q[3],
        )

        aligned = cal.transform_pose(pose)
        assert aligned.frame_id == "torso"
        assert aligned.x == pytest.approx(0.5, abs=1e-9)
        assert aligned.y == pytest.approx(0.2, abs=1e-9)
        assert aligned.z == pytest.approx(1.1, abs=1e-9)
        # Forward vector of aligned orientation points along +X
        aligned_fwd = quat_rotate_vec(
            aligned.quaternion_xyzw(), np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        assert aligned_fwd == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)

    def test_parameter_validation(self) -> None:
        with pytest.raises(ValueError, match="grip_neutral_threshold"):
            PicoHeadingCalibrator(grip_neutral_threshold=-0.1)
        with pytest.raises(ValueError, match="min_horizontal_forward"):
            PicoHeadingCalibrator(min_horizontal_forward=0.0)
        with pytest.raises(ValueError, match="min_horizontal_forward"):
            PicoHeadingCalibrator(min_horizontal_forward=1.5)
