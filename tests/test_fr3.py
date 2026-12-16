import numpy as np
import pytest

from stator_teleop.core.console import CAR_LIMITS, GROUPS
from stator_teleop.mapping.fr3 import fk_jacobian, pose, solve_ik, transform
from stator_teleop.session.poses import BUNDLED, PoseFrames


def test_zero_chain():
    t, _ = fk_jacobian(np.zeros(7))
    expected = np.diag([1.0, -1, -1, 1])
    expected[:3, 3] = [0.088, 0, 0.926]
    np.testing.assert_allclose(t, expected, atol=1e-12)


@pytest.mark.parametrize("pitch", [0.53, np.pi / 2, -np.pi / 2])
def test_pose(pitch):
    t = transform([0.1, 0.2, 0.3], rpy=[0.3, pitch, -2.4])
    p = pose(t)
    for other in (
        transform(p["xyz_m"], quat=p["quat_xyzw"]),
        transform(p["xyz_m"], rpy=p["rpy_rad"]),
    ):
        np.testing.assert_allclose(t, other, atol=1e-12)


def test_jacobian():
    q = np.array([0.2, -0.4, 0.3, -1.6, 0.7, 2.1, -0.9])
    t, j = fk_jacobian(q)
    for i, d in enumerate(np.eye(7) * 1e-6):
        dt = (fk_jacobian(q + d)[0] - fk_jacobian(q - d)[0]) / 2e-6
        w = dt[:3, :3] @ t[:3, :3].T
        np.testing.assert_allclose(
            j[:, i], np.r_[dt[:3, 3], w[2, 1], w[0, 2], w[1, 0]], atol=1e-9, rtol=0
        )


def test_quarter_turn_chain():
    t, _ = fk_jacobian([np.pi / 2, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(
        t, [[0, 1, 0, 0], [1, 0, 0, 0.088], [0, 0, -1, 0.926], [0, 0, 0, 1]], atol=1e-12
    )


def test_bounded_ik():
    names = GROUPS["left_arm"]
    bounds = np.array([CAR_LIMITS[j] for j in names])
    lo, hi = bounds.T
    rng = np.random.default_rng(19)
    for _ in range(60):
        seed = rng.uniform(lo + 0.2, hi - 0.2)
        target, _ = fk_jacobian(seed + rng.uniform(-0.015, 0.015, 7))
        solved, info = solve_ik(target, seed, bounds)
        assert info["reachable"], info
        assert np.all((lo <= solved) & (solved <= hi))
        actual, _ = fk_jacobian(solved)
        assert np.linalg.norm(actual[:3, 3] - target[:3, 3]) < 1e-4
        assert np.linalg.norm(actual[:3, :3] - target[:3, :3]) < 0.00142
    with pytest.raises(ValueError, match="limits"):
        solve_ik(target, hi + 0.1, bounds)
    narrow = np.column_stack([seed - 1e-6, seed + 1e-6])
    solved, info = solve_ik(target, seed, narrow)
    assert not info["reachable"] and np.all(np.abs(solved - seed) < 1.01e-6)


def test_calibration_both_arms(tmp_path):
    frames = PoseFrames("car")
    assert frames.metadata["camera"]["serial"] == "CP4N5630008Z"
    assert PoseFrames("other").metadata is None
    path = tmp_path / "bad.yaml"
    path.write_text(BUNDLED.read_text().replace("xyzw", "wxyz"))
    with pytest.raises(ValueError, match="quaternion_order"):
        PoseFrames("car", path)
    with pytest.raises(ValueError, match="station"):
        PoseFrames("other", BUNDLED)
    q = {j: (lo + hi) / 2 for j, (lo, hi) in CAR_LIMITS.items()}
    state = frames.state(q)["poses_6dof"]
    for side in ("left", "right"):
        cam = state["cam_head"][side]
        base = state["arm_base"][side]
        assert base["frame_id"] == side + "_fr3v2_link0"
        assert cam["eef_frame"] == "fr3_link8"
        t = frames.base_from_camera[side]
        np.testing.assert_allclose(t @ np.linalg.inv(t), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(
            t @ transform(cam["xyz_m"], quat=cam["quat_xyzw"]),
            transform(base["xyz_m"], rpy=base["rpy_rad"]),
            atol=1e-12,
        )
