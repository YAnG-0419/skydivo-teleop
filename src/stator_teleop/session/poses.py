"""Calibration boundary and stateless named-joint pose previews."""

from pathlib import Path

import numpy as np
import yaml

from stator_teleop.core.console import GROUPS, finite, resolve_targets
from stator_teleop.mapping.fr3 import fk_jacobian, pose, solve_ik, transform

SIDES = ("left", "right")
BUNDLED = Path(__file__).with_name("franka_wuji_car_calibration.yaml")


def vector(data, key, size):
    values = data.get(key)
    if (
        not isinstance(values, list)
        or len(values) != size
        or not all(map(finite, values))
    ):
        raise ValueError(f"Expected {size} finite numbers in {key}")
    return values


class PoseFrames:
    def __init__(self, robot_id: str, path: Path | None = None):
        self.base_from_camera = {}
        self.metadata = None
        if path is None and robot_id not in ("car", "offline"):
            return
        data = yaml.safe_load((path or BUNDLED).read_text())
        if not isinstance(data, dict) or (
            robot_id not in ("offline", "observations")
            and data.get("robot_id") != robot_id
        ):
            raise ValueError("Calibration station mismatch")
        for key, value in dict(
            stored_transform="base_to_camera",
            translation_unit="meter",
            quaternion_order="xyzw",
            eef_frame="fr3_link8",
        ).items():
            if data.get(key) != value:
                raise ValueError(f"Expected {key}={value}")
        camera = data.get("camera")
        if (
            not isinstance(camera, dict)
            or camera.get("name") != "cam_head"
            or camera.get("frame_id") != "cam_head_color_optical_frame"
        ):
            raise ValueError("Invalid head camera frame")
        for obj, key in [
            (data, "robot_id"),
            (data, "calibration_id"),
            (data, "calibrated_at_local"),
            (camera, "serial"),
        ]:
            if not isinstance(obj.get(key), str) or not obj[key].strip():
                raise ValueError(f"Missing {key}")
        for side in SIDES:
            try:
                arm = data["arms"][side]["base_to_camera"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Missing {side} base_to_camera") from exc
            if not isinstance(arm, dict):
                raise ValueError("Invalid base_to_camera")
            quat = vector(arm, "quaternion_xyzw", 4)
            if abs(np.linalg.norm(quat) - 1) > 1e-3:
                raise ValueError("Expected unit calibration quaternion")
            self.base_from_camera[side] = transform(
                vector(arm, "translation_xyz_m", 3), quat=quat
            )
        self.metadata = data

    def state(self, q):
        frames = {"arm_base": {}}
        if self.metadata:
            frames["cam_head"] = {}
        for side in SIDES:
            names = GROUPS[side + "_arm"]
            if not all(name in q for name in names):
                continue
            base, _ = fk_jacobian([q[j] for j in names])
            frames["arm_base"][side] = pose(base) | dict(
                frame_id=side + "_fr3v2_link0", eef_frame="fr3_link8"
            )
            if self.metadata:
                cam = np.linalg.inv(self.base_from_camera[side]) @ base
                frames["cam_head"][side] = pose(cam) | dict(
                    frame_id=self.metadata["camera"]["frame_id"], eef_frame="fr3_link8"
                )
        return dict(poses_6dof=frames, calibration=self.metadata)

    def preview(self, payload, q, limits, policy=None):
        frame = payload.get("frame")
        if frame != "arm_base" and not (frame == "cam_head" and self.metadata):
            raise ValueError("Unknown or uncalibrated frame")
        arms = payload.get("arms", {})
        hands = payload.get("hands_rad", {})
        if (
            not isinstance(arms, dict)
            or not arms.keys() <= set(SIDES)
            or not isinstance(hands, dict)
            or not hands.keys() <= set(GROUPS["left_hand"] + GROUPS["right_hand"])
            or not (hands or arms)
        ):
            raise ValueError("Expected left/right arms or named hand joints")
        targets = hands.copy()
        diagnostics = {}
        for side, p in arms.items():
            if not isinstance(p, dict) or set(p) not in (
                {"xyz_m", "rpy_rad"},
                {"xyz_m", "quat_xyzw"},
            ):
                raise ValueError("Expected xyz_m and exactly one of rpy_rad, quat_xyzw")
            xyz = vector(p, "xyz_m", 3)
            goal = (
                transform(xyz, rpy=vector(p, "rpy_rad", 3))
                if "rpy_rad" in p
                else transform(xyz, quat=vector(p, "quat_xyzw", 4))
            )
            if frame == "cam_head":
                goal = self.base_from_camera[side] @ goal
            names = GROUPS[side + "_arm"]
            if not all(j in q and j in limits for j in names):
                raise ValueError(f"Missing {side} feedback or limits")
            solution, info = solve_ik(
                goal, np.array([q[j] for j in names]), [limits[j] for j in names]
            )
            diagnostics[side] = info
            if info["reachable"]:
                targets.update(zip(names, solution.tolist(), strict=True))
        reason = next(
            (d["reason"] for d in diagnostics.values() if not d["reachable"]), ""
        )
        reachable = not reason
        limits_ok = False
        if reachable:
            try:
                # Observation-only streams may contain just one complete group.
                observed_limits = {j: limits[j] for j in q if j in limits}
                resolve_targets(q, targets, observed_limits, None)
                limits_ok = True
                if policy:
                    resolve_targets(q, targets, observed_limits, policy)
            except ValueError as exc:
                reason = str(exc)
        if not limits_ok:
            targets = {}
        return dict(
            reachable=reachable,
            limits_ok=limits_ok,
            max_step_rad=policy.max_step_rad if policy else None,
            policy_ok=not reason,
            reason=reason,
            arms=diagnostics,
            targets_rad=targets,
            deltas_rad={j: v - q[j] for j, v in targets.items()},
        )

    def jog_arm(
        self,
        *,
        side: str,
        frame: str,
        dxyz_m: list[float],
        drpy_rad: list[float],
        q: dict[str, float],
        limits: dict[str, tuple[float, float]],
        max_jump_rad: float = 0.25,
    ) -> tuple[dict[str, float], dict]:
        if side not in SIDES:
            raise ValueError("Expected side 'left' or 'right'")
        if frame != "arm_base" and not (frame == "cam_head" and self.metadata):
            raise ValueError("Unknown or uncalibrated frame")
        if (
            not isinstance(dxyz_m, list)
            or len(dxyz_m) != 3
            or not all(map(finite, dxyz_m))
        ):
            raise ValueError("Expected 3 finite numbers in dxyz_m")
        if (
            not isinstance(drpy_rad, list)
            or len(drpy_rad) != 3
            or not all(map(finite, drpy_rad))
        ):
            raise ValueError("Expected 3 finite numbers in drpy_rad")
        dxyz = np.clip(np.asarray(dxyz_m, dtype=float), -0.025, 0.025)
        drpy = np.clip(np.asarray(drpy_rad, dtype=float), -0.12, 0.12)
        names = GROUPS[side + "_arm"]
        if not all(j in q and j in limits for j in names):
            raise ValueError(f"Missing {side} feedback or limits")
        seed = np.array([q[j] for j in names], dtype=float)
        base, _ = fk_jacobian(seed)
        if frame == "cam_head":
            current = np.linalg.inv(self.base_from_camera[side]) @ base
        else:
            current = base
        delta_rot = transform([0.0, 0.0, 0.0], rpy=drpy.tolist())[:3, :3]
        goal = np.eye(4)
        goal[:3, 3] = current[:3, 3] + dxyz
        goal[:3, :3] = delta_rot @ current[:3, :3]
        if frame == "cam_head":
            goal = self.base_from_camera[side] @ goal
        solution, info = solve_ik(goal, seed, [limits[j] for j in names])
        if not info["reachable"]:
            return {}, info
        if float(np.max(np.abs(solution - seed))) > max_jump_rad:
            info = dict(
                info,
                reachable=False,
                reason=f"IK jump {float(np.max(np.abs(solution - seed))):.4f} > {max_jump_rad} rad",
            )
            return {}, info
        targets = dict(zip(names, solution.tolist(), strict=True))
        return targets, info
