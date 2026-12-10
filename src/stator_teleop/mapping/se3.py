from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from stator_teleop.core.types import Pose

_NORM_EPS = 1e-12
_SLERP_LINEAR_DOT_THRESHOLD = 0.9995
_OPENXR_NORM_MIN = 0.9
_OPENXR_NORM_MAX = 1.1


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize an xyzw quaternion; raise ValueError if invalid or near-zero."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError("Quaternion must be a finite length-4 xyzw array")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < _NORM_EPS:
        raise ValueError("Quaternion norm is too small to normalize")
    return arr / norm


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return the conjugate [-qx, -qy, -qz, qw] of an xyzw quaternion."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError("Quaternion must be a finite length-4 xyzw array")
    return np.array([-arr[0], -arr[1], -arr[2], arr[3]], dtype=np.float64)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute Hamilton product a ⊗ b for xyzw quaternions."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != (4,) or b_arr.shape != (4,):
        raise ValueError("Quaternions must be length-4 xyzw arrays")
    av, bv = a_arr[:3], b_arr[:3]
    aw, bw = a_arr[3], b_arr[3]
    xyz = aw * bv + bw * av + np.cross(av, bv)
    w = aw * bw - float(np.dot(av, bv))
    return np.array([xyz[0], xyz[1], xyz[2], w], dtype=np.float64)


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector by an xyzw quaternion."""
    q_unit = quat_normalize(q)
    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.shape != (3,) or not np.all(np.isfinite(v_arr)):
        raise ValueError("Vector must be a finite length-3 array")
    pure = np.array([v_arr[0], v_arr[1], v_arr[2], 0.0], dtype=np.float64)
    return quat_multiply(quat_multiply(q_unit, pure), quat_conjugate(q_unit))[:3]


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between xyzw unit quaternions."""
    if not math.isfinite(alpha):
        raise ValueError("SLERP interpolation factor must be finite")
    u0 = quat_normalize(q0)
    u1 = quat_normalize(q1)
    if float(np.dot(u0, u1)) < 0.0:
        u1 = -u1
    dot = float(np.clip(np.dot(u0, u1), 0.0, 1.0))
    w = float(alpha)
    if dot > _SLERP_LINEAR_DOT_THRESHOLD:
        out = (1.0 - w) * u0 + w * u1
        return quat_normalize(out)
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    out = (math.sin((1.0 - w) * theta) * u0 + math.sin(w * theta) * u1) / sin_t
    return quat_normalize(out)


def openxr_to_torso_pose(raw_7: Sequence[float], frame_id: str = "torso") -> Pose:
    """Convert raw OpenXR [x, y, z, qx, qy, qz, qw] to robot torso Pose."""
    if not frame_id:
        raise ValueError("frame_id must be non-empty")
    if len(raw_7) != 7:
        raise ValueError(f"Expected 7-element OpenXR pose, got {len(raw_7)}")
    values = tuple(float(v) for v in raw_7)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("OpenXR pose contains non-finite values")

    x, y, z, qx, qy, qz, qw = values
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not (_OPENXR_NORM_MIN <= norm <= _OPENXR_NORM_MAX):
        raise ValueError(
            f"OpenXR quaternion norm {norm:.6f} outside [{_OPENXR_NORM_MIN}, {_OPENXR_NORM_MAX}]"
        )

    return Pose(
        frame_id=frame_id,
        x=-z,
        y=-x,
        z=y,
        qx=-qz / norm,
        qy=-qx / norm,
        qz=qy / norm,
        qw=qw / norm,
    )
