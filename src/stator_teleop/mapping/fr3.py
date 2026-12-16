"""FR3 link0 from link8. Metres, radians, fixed-axis XYZ RPY, xyzw."""

import numpy as np

from .se3 import quat_normalize, quat_rotate_vec

# URDF translation then fixed Rx (quarter turns), then joint Rz.
_ORIGINS = (
    (0, 0, 0.333, 0),
    (0, 0, 0, -1),
    (0, -0.316, 0, 1),
    (0.0825, 0, 0, 1),
    (-0.0825, 0.384, 0, -1),
    (0, 0, 0, 1),
    (0.088, 0, 0, 1),
)


def transform(xyz, *, rpy=None, quat=None):
    if (rpy is None) == (quat is None):
        raise ValueError("Expected one orientation")
    t = np.eye(4)
    t[:3, 3] = xyz
    if quat is not None:
        t[:3, :3] = np.column_stack([quat_rotate_vec(quat, v) for v in np.eye(3)])
    else:
        a, b, c = np.cos(rpy)
        x, y, z = np.sin(rpy)
        t[:3, :3] = [
            [c * b, c * y * x - z * a, c * y * a + z * x],
            [z * b, z * y * x + c * a, z * y * a - c * x],
            [-y, b * x, b * a],
        ]
    return t


def quaternion(r):
    """Largest diagonal of 4 q q^T gives a stable pivot even near pi."""
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    m = np.eye(4) * (1 - np.trace(r))
    m[:3, :3] += r + r.T
    m[3, :3] = m[:3, 3] = v
    m[3, 3] = 1 + np.trace(r)
    q = quat_normalize(m[np.argmax(m.diagonal())])
    return -q if q[3] < 0 else q


def pose(t):
    r = t[:3, :3]
    cp = np.hypot(r[0, 0], r[1, 0])
    roll, yaw = (
        (np.arctan2(r[2, 1], r[2, 2]), np.arctan2(r[1, 0], r[0, 0]))
        if cp > 1e-10
        else (np.arctan2(-r[1, 2], r[1, 1]), 0)
    )
    return dict(
        xyz_m=t[:3, 3].tolist(),
        rpy_rad=[float(roll), float(np.arctan2(-r[2, 0], cp)), float(yaw)],
        quat_xyzw=quaternion(r).tolist(),
    )


def fk_jacobian(q):
    """Return T_base_from_link8 and geometric J [linear; angular] in base."""
    t = np.eye(4)
    origins, axes = [], []
    for angle, (x, y, z, k) in zip(q, _ORIGINS, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        a = 1 - abs(k)
        t = t @ np.array(
            [[c, -s, 0, x], [a * s, a * c, -k, y], [k * s, k * c, a, z], [0, 0, 0, 1]]
        )
        origins.append(t[:3, 3].copy())
        axes.append(t[:3, 2])
    t[:3, 3] = t[:3, 3] + 0.107 * t[:3, 2]
    # Last joint's origin lies on the same axis as link8.
    return t, np.vstack((np.cross(axes, t[:3, 3] - origins).T, np.array(axes).T))


def solve_ik(target, seed, bounds):
    """Bounded local DLS. Iteration increments are numerical, never servo commands."""
    q = np.array(seed, dtype=float)
    lo, hi = np.asarray(bounds).T
    if not np.all((lo <= q) & (q <= hi)):
        raise ValueError("Measured arm seed outside joint limits")
    damping = 0.01
    for iteration in range(101):
        t, j = fk_jacobian(q)
        dp = target[:3, 3] - t[:3, 3]
        quat = quaternion(target[:3, :3] @ t[:3, :3].T)
        n = np.linalg.norm(quat[:3])
        angle = float(2 * np.arctan2(n, quat[3]))
        distance = float(np.hypot.reduce(dp))
        reached = distance < 1e-4 and angle < 1e-3
        if not np.isfinite(distance):
            raise ValueError("Position error outside numerical range")
        if reached or iteration == 100:
            break
        error = np.r_[
            dp * min(1, 0.08 / max(distance, 1e-12)),
            quat[:3] * (min(angle, 0.25) / max(n, 1e-12)),
        ]
        inverse = np.linalg.solve(j @ j.T + damping**2 * np.eye(6), j).T
        bias = 0.05 * (seed - q)
        # Damped null-space projection (I - J# J) keeps the redundant axis near seed.
        step = bias + inverse @ (error - j @ bias)
        q = np.clip(q + step / max(1, np.max(np.abs(step)) / 0.15), lo, hi)
    return q, dict(
        reachable=reached,
        position_error_m=distance,
        rotation_error_rad=angle,
        max_delta_rad=float(np.max(np.abs(q - seed))),
        reason="" if reached else "IK did not converge within joint limits",
    )
