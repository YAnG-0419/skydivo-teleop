from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from .types import ArmControlSpace, ArmSide, HandUnit

SHARPA_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

# Joint limits from Sharpa Wave SE URDF ({left,right}_sharpa_wave.urdf) and SHARPA_WAVE_JOINT_SCHEMA
_SHARPA_FOUR_FINGER_LIMITS: tuple[tuple[float, float], ...] = (
    (-0.17453293, 1.5708),  # MCP_FE
    (-0.3491, 0.3491),  # MCP_AA
    (0.0, 1.7453),  # PIP
    (0.0, 1.3963),  # DIP
)

SHARPA_WAVE_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-0.1745, 1.9199),  # thumb_CMC_FE
    (-0.3491, 0.3491),  # thumb_CMC_AA
    (-0.5236, 1.3963),  # thumb_MCP_FE
    (-0.3491, 0.3491),  # thumb_MCP_AA
    (0.0, 1.7453),  # thumb_IP
    *_SHARPA_FOUR_FINGER_LIMITS,  # index
    *_SHARPA_FOUR_FINGER_LIMITS,  # middle
    *_SHARPA_FOUR_FINGER_LIMITS,  # ring
    (0.0, 0.2618),  # pinky_CMC
    *_SHARPA_FOUR_FINGER_LIMITS,  # pinky
)

WUJI_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)

# Joint limits from Wuji Hand 2 URDF (wuji_description/hand2/hand2_beta2/body/urdf/{left,right}-ros.urdf)
_WUJI_HAND2_FINGER_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.047, 1.570),  # mcp_flex
    (-0.698, 0.698),  # mcp_abd
    (-1.047, 2.094),  # pip
    (-1.047, 1.570),  # dip
)

WUJI_HAND2_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.187, 1.291),  # thumb_cmc_flex
    (-1.484, 0.698),  # thumb_cmc_abd
    (-1.047, 1.570),  # thumb_mcp
    (-1.047, 1.570),  # thumb_ip
    *_WUJI_HAND2_FINGER_LIMITS,  # index
    *_WUJI_HAND2_FINGER_LIMITS,  # middle
    *_WUJI_HAND2_FINGER_LIMITS,  # ring
    *_WUJI_HAND2_FINGER_LIMITS,  # pinky
)

LINKER_G20_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_base",
    "index_finger_base",
    "middle_finger_base",
    "ring_finger_base",
    "pinky_finger_base",
    "thumb_abduction",
    "index_finger_abduction",
    "middle_finger_abduction",
    "ring_finger_abduction",
    "pinky_finger_abduction",
    "thumb_horizontal_abduction",
    "thumb_tip",
    "index_finger_tip",
    "middle_finger_tip",
    "ring_finger_tip",
    "pinky_finger_tip",
)

LINKER_O30I_UNPREFIXED_JOINTS: tuple[str, ...] = (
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

UR6_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

DM_GRIPPER_UNPREFIXED_JOINTS: tuple[str, ...] = ("gripper_joint",)
DM_GRIPPER_JOINT_LIMITS: tuple[tuple[float, float], ...] = ((0.0, 1.6),)


@dataclass(frozen=True, slots=True)
class ArmGroupProfile:
    side: ArmSide
    group: str
    base_frame: str
    tip_frame: str
    control_space: ArmControlSpace = "cartesian"
    joint_names: tuple[str, ...] = ()
    joint_limits: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class HandGroupProfile:
    side: ArmSide
    group: str
    canonical_joints: tuple[str, ...]
    home_positions: tuple[float, ...]
    hand_model: str = "sharpa"
    unit: HandUnit = "rad"
    joint_limits: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class EmbodimentProfile:
    name: str
    arms: Mapping[ArmSide, ArmGroupProfile]
    hands: Mapping[ArmSide, HandGroupProfile]
    operator_frame: str = "torso"

    def all_groups(self) -> tuple[str, ...]:
        return (
            *(a.group for a in self.arms.values()),
            *(h.group for h in self.hands.values()),
        )

    def arm_groups(self) -> tuple[str, ...]:
        return tuple(a.group for a in self.arms.values())

    def hand_groups(self) -> tuple[str, ...]:
        return tuple(h.group for h in self.hands.values())


def _fr3_arm(side: ArmSide) -> ArmGroupProfile:
    return ArmGroupProfile(
        side=side,
        group=f"{side}_arm",
        base_frame="robot_root",
        tip_frame=f"{side}_fr3v2_link8",
        control_space="joint",
        joint_names=tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
    )


def _fr3_arms(
    sides: Sequence[ArmSide] = ("left", "right"),
) -> dict[ArmSide, ArmGroupProfile]:
    return {side: _fr3_arm(side) for side in sides}


def _sharpa_hand(side: ArmSide) -> HandGroupProfile:
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in SHARPA_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * len(SHARPA_UNPREFIXED_JOINTS),
        hand_model="sharpa",
        unit="rad",
        joint_limits=SHARPA_WAVE_JOINT_LIMITS,
    )


def _wuji_hand(side: ArmSide) -> HandGroupProfile:
    short = "l" if side == "left" else "r"
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{short}_{j}" for j in WUJI_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * len(WUJI_UNPREFIXED_JOINTS),
        hand_model="wuji",
        unit="rad",
        joint_limits=WUJI_HAND2_JOINT_LIMITS,
    )


def _ur_arm(side: ArmSide) -> ArmGroupProfile:
    return ArmGroupProfile(
        side=side,
        group=f"{side}_arm",
        base_frame="robot_root",
        tip_frame=f"{side}_tool0",
        control_space="joint",
        joint_names=tuple(f"{side}_{j}" for j in UR6_UNPREFIXED_JOINTS),
    )


def _ur_arms(
    sides: Sequence[ArmSide] = ("left", "right"),
) -> dict[ArmSide, ArmGroupProfile]:
    return {side: _ur_arm(side) for side in sides}


def _linker_g20_hand(side: ArmSide) -> HandGroupProfile:
    dof = len(LINKER_G20_UNPREFIXED_JOINTS)
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in LINKER_G20_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * dof,
        hand_model="linker_g20",
        unit="normalized",
        joint_limits=((0.0, 1.0),) * dof,
    )


def _linker_o30i_hand(side: ArmSide) -> HandGroupProfile:
    dof = len(LINKER_O30I_UNPREFIXED_JOINTS)
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in LINKER_O30I_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * dof,
        hand_model="linker_o30i",
        unit="normalized",
        joint_limits=((0.0, 1.0),) * dof,
    )


def _dm_gripper_hand(side: ArmSide) -> HandGroupProfile:
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in DM_GRIPPER_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * len(DM_GRIPPER_UNPREFIXED_JOINTS),
        hand_model="dm_gripper",
        unit="rad",
        joint_limits=DM_GRIPPER_JOINT_LIMITS,
    )


def _tianji_arms() -> dict[ArmSide, ArmGroupProfile]:
    return {
        "left": ArmGroupProfile(
            side="left",
            group="left_arm",
            base_frame="torso",
            tip_frame="TCP_Link_L",
        ),
        "right": ArmGroupProfile(
            side="right",
            group="right_arm",
            base_frame="torso",
            tip_frame="TCP_Link_R",
        ),
    }


def _tianji_m6s809_arms() -> dict[ArmSide, ArmGroupProfile]:
    return {
        "left": ArmGroupProfile(
            side="left",
            group="left_arm",
            base_frame="torso",
            tip_frame="TCP_Link_L",
            joint_names=tuple(f"left_arm_joint{i}" for i in range(1, 8)),
        ),
        "right": ArmGroupProfile(
            side="right",
            group="right_arm",
            base_frame="torso",
            tip_frame="TCP_Link_R",
            joint_names=tuple(f"right_arm_joint{i}" for i in range(1, 8)),
        ),
    }


def _tron2a_arms() -> dict[ArmSide, ArmGroupProfile]:
    return {
        "left": ArmGroupProfile(
            side="left",
            group="left_arm",
            base_frame="base_Link",
            tip_frame="TCP_Link_L",
            control_space="cartesian",
        ),
        "right": ArmGroupProfile(
            side="right",
            group="right_arm",
            base_frame="base_Link",
            tip_frame="TCP_Link_R",
            control_space="cartesian",
        ),
    }


TIANJI_SHARPA_PROFILE = EmbodimentProfile(
    name="tianji-sharpa",
    operator_frame="torso",
    arms=_tianji_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _sharpa_hand("right"),
    },
)

TIANJI_WUJI_PROFILE = EmbodimentProfile(
    name="tianji-wuji",
    operator_frame="torso",
    arms=_tianji_arms(),
    hands={
        "left": _wuji_hand("left"),
        "right": _wuji_hand("right"),
    },
)

TIANJI_M6S809_DM_PROFILE = EmbodimentProfile(
    name="tianji-m6s809-dm",
    operator_frame="torso",
    arms=_tianji_m6s809_arms(),
    hands={
        "left": _dm_gripper_hand("left"),
        "right": _dm_gripper_hand("right"),
    },
)

# LimX Dynamics TRON2A + dual 20-DOF Wuji Hand 2 (54 active revolute joints).
# The 2-DOF head (head_yaw_Joint, head_pitch_Joint) is held fixed in Phase 1
# (head teleop is deferred), so no ``head`` motion group is exposed here yet.
# Future head teleoperation should add an optional head group/profile extension
# once workcell enables an actuated head controller.
TRON2A_WUJI_PROFILE = EmbodimentProfile(
    name="tron2a-wuji",
    operator_frame="base_Link",
    arms=_tron2a_arms(),
    hands={
        "left": _wuji_hand("left"),
        "right": _wuji_hand("right"),
    },
)

FRANKA_SHARPA_PROFILE = EmbodimentProfile(
    name="franka-sharpa",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _sharpa_hand("right"),
    },
)

FRANKA_WUJI_PROFILE = EmbodimentProfile(
    name="franka-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _wuji_hand("left"),
        "right": _wuji_hand("right"),
    },
)

FRANKA_LSHARPA_RG20_PROFILE = EmbodimentProfile(
    name="franka-lsharpa-rg20",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _linker_g20_hand("right"),
    },
)

FRANKA_LEFT_PROFILE = EmbodimentProfile(
    name="franka-left",
    operator_frame="robot_root",
    arms=_fr3_arms(("left",)),
    hands={},
)

FRANKA_RIGHT_PROFILE = EmbodimentProfile(
    name="franka-right",
    operator_frame="robot_root",
    arms=_fr3_arms(("right",)),
    hands={},
)

FRANKA_LEFT_WUJI_PROFILE = EmbodimentProfile(
    name="franka-left-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(("left",)),
    hands={"left": _wuji_hand("left")},
)

FRANKA_RIGHT_WUJI_PROFILE = EmbodimentProfile(
    name="franka-right-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(("right",)),
    hands={"right": _wuji_hand("right")},
)

UR6_JOINT_PROFILE = EmbodimentProfile(
    name="ur6-joint",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={},
)

UR5E_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={
        "left": _linker_o30i_hand("left"),
        "right": _linker_o30i_hand("right"),
    },
)

UR7E_O30I_PROFILE = EmbodimentProfile(
    name="ur7e-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={
        "left": _linker_o30i_hand("left"),
        "right": _linker_o30i_hand("right"),
    },
)

UR5E_LEFT_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-left-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(("left",)),
    hands={"left": _linker_o30i_hand("left")},
)

UR5E_RIGHT_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-right-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(("right",)),
    hands={"right": _linker_o30i_hand("right")},
)

PROFILES: dict[str, EmbodimentProfile] = {
    TIANJI_SHARPA_PROFILE.name: TIANJI_SHARPA_PROFILE,
    TIANJI_WUJI_PROFILE.name: TIANJI_WUJI_PROFILE,
    TIANJI_M6S809_DM_PROFILE.name: TIANJI_M6S809_DM_PROFILE,
    TRON2A_WUJI_PROFILE.name: TRON2A_WUJI_PROFILE,
    FRANKA_SHARPA_PROFILE.name: FRANKA_SHARPA_PROFILE,
    FRANKA_WUJI_PROFILE.name: FRANKA_WUJI_PROFILE,
    FRANKA_LSHARPA_RG20_PROFILE.name: FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_LEFT_PROFILE.name: FRANKA_LEFT_PROFILE,
    FRANKA_RIGHT_PROFILE.name: FRANKA_RIGHT_PROFILE,
    FRANKA_LEFT_WUJI_PROFILE.name: FRANKA_LEFT_WUJI_PROFILE,
    FRANKA_RIGHT_WUJI_PROFILE.name: FRANKA_RIGHT_WUJI_PROFILE,
    UR6_JOINT_PROFILE.name: UR6_JOINT_PROFILE,
    UR5E_O30I_PROFILE.name: UR5E_O30I_PROFILE,
    UR7E_O30I_PROFILE.name: UR7E_O30I_PROFILE,
    UR5E_LEFT_O30I_PROFILE.name: UR5E_LEFT_O30I_PROFILE,
    UR5E_RIGHT_O30I_PROFILE.name: UR5E_RIGHT_O30I_PROFILE,
}

# Thin teleop-specific defaults when Describe() advertises both servo_pose and
# servo_joint for an arm family (e.g. GELLO joint-space teleop on FR3/UR).
_JOINT_PREFERRED_ROBOT_PREFIXES: tuple[str, ...] = ("franka", "fr3", "ur")

_KNOWN_HAND_JOINT_SETS: tuple[tuple[str, frozenset[str]], ...] = (
    ("sharpa", frozenset(SHARPA_UNPREFIXED_JOINTS)),
    ("wuji", frozenset(WUJI_UNPREFIXED_JOINTS)),
    ("linker_g20", frozenset(LINKER_G20_UNPREFIXED_JOINTS)),
    ("linker_o30i", frozenset(LINKER_O30I_UNPREFIXED_JOINTS)),
)


def _strip_side_prefix(joint_name: str) -> str:
    for prefix in ("left_", "right_", "l_", "r_"):
        if joint_name.startswith(prefix):
            return joint_name[len(prefix) :]
    return joint_name


def _classify_group(
    group_name: str,
) -> tuple[str | None, ArmSide | None]:
    """Classify a MotionGroupSpec name into ('arm'|'hand', 'left'|'right'|None)."""
    tokens = [
        tok for tok in group_name.strip().lower().replace("-", "_").split("_") if tok
    ]
    if not tokens:
        return None, None

    role: str | None = None
    if "arm" in tokens:
        role = "arm"
    elif "hand" in tokens or "gripper" in tokens:
        role = "hand"
    else:
        return None, None

    side: ArmSide | None = None
    if "left" in tokens or tokens[0] == "l" or tokens[-1] == "l":
        side = "left"
    elif "right" in tokens or tokens[0] == "r" or tokens[-1] == "r":
        side = "right"
    return role, side


def _extract_joint_limits(joints: Sequence[Any]) -> tuple[tuple[float, float], ...]:
    if not joints:
        return ()
    limits: list[tuple[float, float]] = []
    for joint in joints:
        lower = getattr(joint, "lower", None)
        upper = getattr(joint, "upper", None)
        if lower is None or upper is None:
            return ()
        lo = float(lower)
        hi = float(upper)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
            return ()
        limits.append((lo, hi))
    return tuple(limits)


def _infer_hand_model(
    group_name: str,
    joint_names: Sequence[str],
    *,
    robot_type: str = "",
) -> str:
    unprefixed = frozenset(_strip_side_prefix(name) for name in joint_names)
    for model_name, known_set in _KNOWN_HAND_JOINT_SETS:
        if unprefixed == known_set:
            return model_name

    rt_tokens = set(robot_type.lower().replace("-", "_").split("_"))
    lower_group = group_name.lower()
    if (
        len(joint_names) == 1
        or "gripper" in lower_group
        or any("gripper" in j.lower() for j in joint_names)
    ):
        if "dm" in rt_tokens or "dm_gripper" in lower_group:
            return "dm_gripper"
        return "gripper"
    return "generic"


def _infer_arm_control_space(
    group: Any,
    *,
    robot_type: str,
    joint_names: tuple[str, ...],
    override: ArmControlSpace | None,
) -> ArmControlSpace:
    if override is not None:
        return override

    caps = {str(c).strip().lower() for c in (getattr(group, "capabilities", ()) or ())}
    modes = {
        str(m).strip().lower() for m in (getattr(group, "allowed_modes", ()) or ())
    }
    spaces = {
        str(s).strip().lower() for s in (getattr(group, "supported_spaces", ()) or ())
    }

    supports_pose = (
        "servo_pose" in caps
        or "servo_pose" in modes
        or (not caps and "cartesian" in spaces)
    )
    supports_joint = (
        "servo_joint" in caps
        or "servo_joint" in modes
        or (not caps and "joint" in spaces)
    )

    if supports_pose and not supports_joint:
        return "cartesian"
    if supports_joint and not supports_pose:
        return "joint" if joint_names else "cartesian"
    if supports_pose and supports_joint:
        rt_lower = robot_type.strip().lower().replace("_", "-")
        if joint_names and rt_lower.startswith(_JOINT_PREFERRED_ROBOT_PREFIXES):
            return "joint"
        return "cartesian"
    return (
        "joint"
        if joint_names and not getattr(group, "tip_frame", None)
        else "cartesian"
    )


def _home_positions_for_hand(
    dof: int, limits: tuple[tuple[float, float], ...]
) -> tuple[float, ...]:
    if not limits or len(limits) != dof:
        return (0.0,) * dof
    return tuple(min(max(0.0, lo), hi) for lo, hi in limits)


def profile_from_embodiment_spec(
    spec: Any,
    *,
    name: str | None = None,
    control_space_override: ArmControlSpace
    | Mapping[ArmSide, ArmControlSpace]
    | None = None,
    operator_frame_override: str | None = None,
) -> EmbodimentProfile:
    """Dynamically synthesize an EmbodimentProfile from a Describe() EmbodimentSpec.

    Derives arm and hand groups, joint names, frames, units, limits, and control
    spaces directly from ``spec.model.groups`` so new station embodiments work
    without editing a hardcoded profile registry in ``stator-teleop``.
    """
    station = getattr(spec, "station", None)
    raw_robot_type = str(
        getattr(station, "robot_type", "") or getattr(spec, "robot_type", "") or ""
    ).strip()
    raw_robot_id = str(
        getattr(station, "robot_id", "") or getattr(spec, "robot_id", "") or ""
    ).strip()
    profile_name = (
        name.strip()
        if isinstance(name, str) and name.strip()
        else (
            raw_robot_type.replace("_", "-")
            if raw_robot_type
            else (raw_robot_id or "dynamic")
        )
    )

    model = getattr(spec, "model", None)
    raw_groups = getattr(model, "groups", None)
    if raw_groups is None:
        raw_groups = getattr(spec, "groups", ())
    groups = tuple(raw_groups or ())

    arm_entries: list[tuple[ArmSide | None, Any]] = []
    hand_entries: list[tuple[ArmSide | None, Any]] = []
    for grp in groups:
        grp_name = str(getattr(grp, "name", "") or "").strip()
        if not grp_name:
            continue
        role, side = _classify_group(grp_name)
        if role == "arm":
            arm_entries.append((side, grp))
        elif role == "hand":
            hand_entries.append((side, grp))

    arm_fallback_sides: tuple[ArmSide, ArmSide] = ("left", "right")
    ordered_arms = [entry for entry in arm_entries if entry[0] is not None] + [
        entry for entry in arm_entries if entry[0] is None
    ]
    arms: dict[ArmSide, ArmGroupProfile] = {}
    for side, grp in ordered_arms:
        if side is not None:
            resolved_side: ArmSide = side
        else:
            free_side = next((s for s in arm_fallback_sides if s not in arms), None)
            if free_side is None:
                continue
            resolved_side = free_side

        grp_name = str(grp.name)
        joints = tuple(getattr(grp, "joints", ()) or ())
        joint_names = tuple(str(j.name) for j in joints)
        joint_limits = _extract_joint_limits(joints)
        side_override: ArmControlSpace | None
        if isinstance(control_space_override, Mapping):
            side_override = control_space_override.get(resolved_side)
        else:
            side_override = control_space_override
        control_space = _infer_arm_control_space(
            grp,
            robot_type=raw_robot_type,
            joint_names=joint_names,
            override=side_override,
        )
        base_frame = str(getattr(grp, "base_frame", None) or "robot_root")
        tip_frame = str(getattr(grp, "tip_frame", None) or f"{grp_name}_tip")
        arms[resolved_side] = ArmGroupProfile(
            side=resolved_side,
            group=grp_name,
            base_frame=base_frame,
            tip_frame=tip_frame,
            control_space=control_space,
            joint_names=joint_names,
            joint_limits=joint_limits,
        )

    if len(arms) == 1:
        sole_arm_side = next(iter(arms))
        hand_fallback_sides: tuple[ArmSide, ArmSide] = (
            sole_arm_side,
            "right" if sole_arm_side == "left" else "left",
        )
    else:
        hand_fallback_sides = ("left", "right")

    ordered_hands = [entry for entry in hand_entries if entry[0] is not None] + [
        entry for entry in hand_entries if entry[0] is None
    ]
    hands: dict[ArmSide, HandGroupProfile] = {}
    for side, grp in ordered_hands:
        if side is not None:
            resolved_side_h: ArmSide = side
        else:
            free_side_h = next((s for s in hand_fallback_sides if s not in hands), None)
            if free_side_h is None:
                continue
            resolved_side_h = free_side_h

        grp_name = str(grp.name)
        joints = tuple(getattr(grp, "joints", ()) or ())
        canonical_joints = tuple(str(j.name) for j in joints)
        raw_unit = str(getattr(joints[0], "unit", "rad")).lower() if joints else "rad"
        unit: HandUnit = "normalized" if raw_unit == "normalized" else "rad"
        hand_model = _infer_hand_model(
            grp_name, canonical_joints, robot_type=raw_robot_type
        )
        joint_limits = _extract_joint_limits(joints)
        if not joint_limits:
            if hand_model == "sharpa" and len(canonical_joints) == len(
                SHARPA_WAVE_JOINT_LIMITS
            ):
                joint_limits = SHARPA_WAVE_JOINT_LIMITS
            elif hand_model == "wuji" and len(canonical_joints) == len(
                WUJI_HAND2_JOINT_LIMITS
            ):
                joint_limits = WUJI_HAND2_JOINT_LIMITS
            elif unit == "normalized" and canonical_joints:
                joint_limits = ((0.0, 1.0),) * len(canonical_joints)
            elif hand_model == "dm_gripper" and len(canonical_joints) == len(
                DM_GRIPPER_JOINT_LIMITS
            ):
                joint_limits = DM_GRIPPER_JOINT_LIMITS
        home_positions = _home_positions_for_hand(len(canonical_joints), joint_limits)
        hands[resolved_side_h] = HandGroupProfile(
            side=resolved_side_h,
            group=grp_name,
            canonical_joints=canonical_joints,
            home_positions=home_positions,
            hand_model=hand_model,
            unit=unit,
            joint_limits=joint_limits,
        )

    if not arms and not hands:
        raise ValueError(
            f"EmbodimentSpec {profile_name!r} has no arm or hand motion groups in model.groups"
        )

    if operator_frame_override:
        operator_frame = operator_frame_override
    elif arms:
        operator_frame = next(iter(arms.values())).base_frame
    else:
        operator_frame = "robot_root"

    return EmbodimentProfile(
        name=profile_name,
        arms=arms,
        hands=hands,
        operator_frame=operator_frame,
    )


def register_profile(profile: EmbodimentProfile) -> None:
    if not profile.name:
        raise ValueError("EmbodimentProfile.name must be non-empty")
    PROFILES[profile.name] = profile


def get_profile(name: str) -> EmbodimentProfile:
    if name in PROFILES:
        return PROFILES[name]
    normalized = name.replace("_", "-")
    if normalized in PROFILES:
        return PROFILES[normalized]
    supported = ", ".join(sorted(PROFILES))
    raise KeyError(f"Unknown embodiment profile {name!r}; supported: {supported}")
